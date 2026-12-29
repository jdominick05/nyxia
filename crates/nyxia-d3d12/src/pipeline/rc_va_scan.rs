//! Standalone SPIR-V provenance scanner for `#1058` ShadowArena root-constant VA pairs and
//! `#1060` indirect-VA root-descriptor task buffers.
//!
//! Intentionally lives outside `crates/nyxia-d3d12/build.rs`'s `TRANSLATOR_FILES` so persistent
//! v6 `ShaderCache` bucket fingerprints stay bit-for-bit identical.
//!
//! For compute pipelines whose `ComputeSpirvMeta::mutating_va_translated` is `true`, this scanner:
//! 1. Proves which exact root-constant `(param_idx, dword_offset)` pairs `(lo, hi)` assemble a
//!    64-bit guest VA reaching a verified VA-table translation helper call
//!    `F_va(guest_va, access_bytes, is_write)` with `is_write` NOT provably `OpConstantFalse`
//!    (`#1058`).
//! 2. Proves which root-descriptor structured task buffers (`base + idx * stride + field_off`)
//!    supply 64-bit guest destination VAs reaching a mutating `F_va(..., is_write != false)` call
//!    (`#1060`).
//!
//! Read-only calls (`is_write == false`) and unrelated adjacent 32-bit scalar/float root constants
//! are never returned, so `ShadowArena` mode shadows strictly the UMA slabs targeted by proven
//! mutating VA writes while leaving CPU-written read-only input slabs unshadowed and live.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::cmdlist::va_table::{VA_ENTRY_FLAG_WRITE_PROTECTED, VA_TABLE_SHADER_BINDING_DWORDS};
use crate::root_sig::RootParamMeta;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_HEADER_WORDS: usize = 5;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;
const STORAGE_CLASS_PSB: u32 = 5349;

const MIN_INDIRECT_VA_STRIDE_BYTES: u64 = 8;
const MAX_INDIRECT_VA_STRIDE_BYTES: u64 = 4096;

const OP_ENTRY_POINT: u32 = 15;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT_TRUE: u32 = 41;
const OP_CONSTANT_FALSE: u32 = 42;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_CONSTANT_NULL: u32 = 46;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_PARAMETER: u32 = 55;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_COPY_MEMORY: u32 = 63;
const OP_COPY_MEMORY_SIZED: u32 = 64;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_VECTOR_SHUFFLE: u32 = 79;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COPY_OBJECT: u32 = 83;
const OP_U_CONVERT: u32 = 113;
const OP_S_CONVERT: u32 = 114;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_BITCAST: u32 = 124;
const OP_I_ADD: u32 = 128;
const OP_I_SUB: u32 = 130;
const OP_I_MUL: u32 = 132;
const OP_I_ADD_CARRY: u32 = 149;
const OP_I_SUB_BORROW: u32 = 150;
const OP_U_MUL_EXTENDED: u32 = 151;
const OP_S_MUL_EXTENDED: u32 = 152;
const OP_SELECT: u32 = 169;
const OP_I_EQUAL: u32 = 170;
const OP_U_GREATER_THAN_EQUAL: u32 = 175;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_OR: u32 = 197;
const OP_BITWISE_AND: u32 = 199;
const OP_BIT_FIELD_S_EXTRACT: u32 = 202;
const OP_BIT_FIELD_U_EXTRACT: u32 = 203;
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
const OP_ATOMIC_FLAG_TEST_AND_SET: u32 = 318;
const OP_ATOMIC_FLAG_CLEAR: u32 = 319;
const OP_ATOMIC_F_MIN_EXT: u32 = 5614;
const OP_ATOMIC_F_MAX_EXT: u32 = 5615;
const OP_ATOMIC_F_ADD_EXT: u32 = 6035;

/// Defensive traversal step budget so pathological SSA/PHI graphs stay bounded in microseconds.
const MAX_WALK_STEPS: usize = 16_384;

/// Proven root-constant `(param_idx, dword_offset)` pair carrying the low and high 32-bit halves
/// of a 64-bit guest VA reaching a mutating `F_va(..., is_write != false)` call (`#1058`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct RootConstVaPair {
    pub lo_param: u32,
    pub lo_dword: u32,
    pub hi_param: u32,
    pub hi_dword: u32,
}

/// Proven single-dword root-constant `(param_idx, dword_offset)` storing a shifted 40-bit guest
/// VA (`va >> shift_bits`, with `shift_bits` in `1..=24`) unpacked via `u64(pc) << shift_bits` or
/// `uvec2(pc << shift_bits, pc >> (32 - shift_bits))` reaching a mutating
/// `F_va(..., is_write != false)` call (`#1135`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct RootConstShiftedVa {
    pub param: u32,
    pub dword: u32,
    pub shift_bits: u8,
}

/// Proven root-descriptor structured task buffer (`Cbv` / `Srv` / `Uav`) whose 64-bit guest VA
/// field at `base + idx * stride_bytes + va_field_offset` reaches a mutating
/// `F_va(..., is_write != false)` call (`#1060`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct IndirectVaRootDesc {
    pub desc_param: u32,
    pub stride_bytes: u32,
    pub va_field_offset: u32,
}

/// Combined result of scanning a mutating VA-translated compute SPIR-V module (`#1058`, `#1060`,
/// `#1135`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct MutatingVaScanResult {
    pub root_const_va_pairs: Vec<RootConstVaPair>,
    pub root_const_shifted_vas: Vec<RootConstShiftedVa>,
    pub indirect_va_descs: Vec<IndirectVaRootDesc>,
}

#[derive(Clone, Copy)]
struct InstRef {
    opcode: u32,
    start: usize,
    len: usize,
}

impl InstRef {
    #[inline]
    fn ops<'a>(&self, words: &'a [u32]) -> &'a [u32] {
        &words[self.start + 1..self.start + self.len]
    }
}

struct FuncInfo {
    id: u32,
    return_type: u32,
    /// `(type_id, param_id)` pairs from `OpFunctionParameter`.
    params: Vec<(u32, u32)>,
    /// `param_id -> param_index` for O(1) interprocedural lookup.
    param_index: HashMap<u32, usize>,
    insts: Vec<InstRef>,
    /// `result_id -> defining instruction` for SSA defs inside this function.
    defs: HashMap<u32, InstRef>,
}

struct ScanModule<'a> {
    words: &'a [u32],
    main_entry_id: u32,
    bool_types: HashSet<u32>,
    int32_types: HashMap<u32, u32>,
    int64_types: HashMap<u32, u32>,
    vec_types: HashMap<u32, (u32, u32)>,
    struct_members: HashMap<u32, Vec<u32>>,
    psb_ptr_types: HashSet<u32>,
    pc_vars: HashSet<u32>,
    const_u32: HashMap<u32, u32>,
    const_u64: HashMap<u32, u64>,
    const_uvec2: HashMap<u32, (u32, u32)>,
    const_true_ids: HashSet<u32>,
    const_false_ids: HashSet<u32>,
    funcs: HashMap<u32, FuncInfo>,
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

fn spirv_literal_string_eq(words: &[u32], expected: &str) -> Option<bool> {
    let expected = expected.as_bytes();
    let mut pos = 0usize;
    let mut matched = true;
    for &word in words {
        for byte in word.to_le_bytes() {
            if byte == 0 {
                return Some(matched && pos == expected.len());
            }
            if pos >= expected.len() || expected[pos] != byte {
                matched = false;
            }
            pos += 1;
        }
    }
    None
}

fn parse_module(words: &[u32]) -> Option<ScanModule<'_>> {
    if words.len() < SPIRV_HEADER_WORDS || words[0] != SPIRV_MAGIC {
        return None;
    }

    let mut in_functions = false;
    let mut main_entry_id: Option<u32> = None;
    let mut bool_types: HashSet<u32> = HashSet::new();
    let mut int32_types: HashMap<u32, u32> = HashMap::new();
    let mut int64_types: HashMap<u32, u32> = HashMap::new();
    let mut vec_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut struct_members: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut ptr_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut psb_ptr_types: HashSet<u32> = HashSet::new();
    let mut pc_vars: HashSet<u32> = HashSet::new();
    let mut const_u32: HashMap<u32, u32> = HashMap::new();
    let mut const_u64: HashMap<u32, u64> = HashMap::new();
    let mut const_uvec2: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut const_true_ids: HashSet<u32> = HashSet::new();
    let mut const_false_ids: HashSet<u32> = HashSet::new();
    let mut funcs: HashMap<u32, FuncInfo> = HashMap::new();
    let mut cur_func: Option<FuncInfo> = None;

    let mut at = SPIRV_HEADER_WORDS;
    while at < words.len() {
        let header = words[at];
        let wc = (header >> 16) as usize;
        let opcode = header & 0xFFFF;
        let end = at.checked_add(wc)?;
        if wc == 0 || end > words.len() {
            return None;
        }
        let ops = &words[at + 1..end];

        if opcode == OP_FUNCTION {
            if cur_func.is_some() || ops.len() < 4 {
                return None;
            }
            in_functions = true;
            cur_func = Some(FuncInfo {
                id: ops[1],
                return_type: ops[0],
                params: Vec::new(),
                param_index: HashMap::new(),
                insts: Vec::new(),
                defs: HashMap::new(),
            });
        } else if opcode == OP_FUNCTION_END {
            let f = cur_func.take()?;
            funcs.insert(f.id, f);
        } else if let Some(ref mut f) = cur_func {
            if opcode == OP_FUNCTION_PARAMETER {
                if ops.len() < 2 {
                    return None;
                }
                let idx = f.params.len();
                f.params.push((ops[0], ops[1]));
                f.param_index.insert(ops[1], idx);
            } else {
                let inst = InstRef {
                    opcode,
                    start: at,
                    len: wc,
                };
                if matches!(
                    opcode,
                    OP_LOAD
                        | OP_ACCESS_CHAIN
                        | OP_IN_BOUNDS_ACCESS_CHAIN
                        | OP_VECTOR_SHUFFLE
                        | OP_COMPOSITE_CONSTRUCT
                        | OP_COMPOSITE_EXTRACT
                        | OP_COPY_OBJECT
                        | OP_U_CONVERT
                        | OP_S_CONVERT
                        | OP_CONVERT_U_TO_PTR
                        | OP_BITCAST
                        | OP_I_ADD
                        | OP_I_SUB
                        | OP_I_MUL
                        | OP_I_ADD_CARRY
                        | OP_I_SUB_BORROW
                        | OP_U_MUL_EXTENDED
                        | OP_S_MUL_EXTENDED
                        | OP_SELECT
                        | OP_I_EQUAL
                        | OP_U_GREATER_THAN_EQUAL
                        | OP_SHIFT_RIGHT_LOGICAL
                        | OP_SHIFT_LEFT_LOGICAL
                        | OP_BITWISE_OR
                        | OP_BITWISE_AND
                        | OP_BIT_FIELD_S_EXTRACT
                        | OP_BIT_FIELD_U_EXTRACT
                        | OP_PHI
                        | OP_FUNCTION_CALL
                ) && ops.len() >= 2
                {
                    f.defs.insert(ops[1], inst);
                }
                f.insts.push(inst);
            }
        } else if !in_functions {
            match opcode {
                OP_ENTRY_POINT => {
                    if ops.len() < 3 {
                        return None;
                    }
                    if ops[0] == EXEC_MODEL_GL_COMPUTE
                        && spirv_literal_string_eq(&ops[2..], "main")?
                    {
                        main_entry_id = Some(ops[1]);
                    }
                }
                OP_TYPE_BOOL if ops.len() == 1 => {
                    bool_types.insert(ops[0]);
                }
                OP_TYPE_INT if ops.len() == 3 && (ops[2] == 0 || ops[2] == 1) => {
                    if ops[1] == 32 {
                        int32_types.insert(ops[0], ops[2]);
                    } else if ops[1] == 64 {
                        int64_types.insert(ops[0], ops[2]);
                    }
                }
                OP_TYPE_VECTOR if ops.len() == 3 => {
                    vec_types.insert(ops[0], (ops[1], ops[2]));
                }
                OP_TYPE_STRUCT if !ops.is_empty() => {
                    struct_members.insert(ops[0], ops[1..].to_vec());
                }
                OP_TYPE_POINTER if ops.len() == 3 => {
                    ptr_types.insert(ops[0], (ops[1], ops[2]));
                    if ops[1] == STORAGE_CLASS_PSB {
                        psb_ptr_types.insert(ops[0]);
                    }
                }
                OP_CONSTANT => {
                    if ops.len() == 3 && int32_types.contains_key(&ops[0]) {
                        const_u32.insert(ops[1], ops[2]);
                    } else if ops.len() == 4 && int64_types.contains_key(&ops[0]) {
                        let v = u64::from(ops[2]) | (u64::from(ops[3]) << 32);
                        const_u64.insert(ops[1], v);
                    }
                }
                OP_CONSTANT_COMPOSITE if ops.len() == 4 => {
                    if let (Some(&c0), Some(&c1)) = (const_u32.get(&ops[2]), const_u32.get(&ops[3]))
                    {
                        const_uvec2.insert(ops[1], (c0, c1));
                    }
                }
                OP_CONSTANT_NULL if ops.len() == 2 => {
                    if int32_types.contains_key(&ops[0]) {
                        const_u32.insert(ops[1], 0);
                    } else if int64_types.contains_key(&ops[0]) {
                        const_u64.insert(ops[1], 0);
                    } else if vec_types
                        .get(&ops[0])
                        .is_some_and(|&(elem, count)| count == 2 && int32_types.contains_key(&elem))
                    {
                        const_uvec2.insert(ops[1], (0, 0));
                    }
                }
                OP_CONSTANT_FALSE if ops.len() >= 2 => {
                    const_false_ids.insert(ops[1]);
                }
                OP_CONSTANT_TRUE if ops.len() >= 2 => {
                    const_true_ids.insert(ops[1]);
                }
                OP_VARIABLE if ops.len() >= 3 && ops[2] == STORAGE_CLASS_PUSH_CONSTANT => {
                    if let Some(&(sc, _)) = ptr_types.get(&ops[0])
                        && sc == STORAGE_CLASS_PUSH_CONSTANT
                    {
                        pc_vars.insert(ops[1]);
                    }
                }
                _ => {}
            }
        }
        at = end;
    }

    if cur_func.is_some() {
        return None;
    }

    Some(ScanModule {
        words,
        main_entry_id: main_entry_id?,
        bool_types,
        int32_types,
        int64_types,
        vec_types,
        struct_members,
        psb_ptr_types,
        pc_vars,
        const_u32,
        const_u64,
        const_uvec2,
        const_true_ids,
        const_false_ids,
        funcs,
    })
}

impl<'a> ScanModule<'a> {
    #[inline]
    fn is_u32(&self, ty: u32) -> bool {
        self.int32_types.get(&ty) == Some(&0)
    }

    #[inline]
    fn is_i32_or_u32(&self, ty: u32) -> bool {
        self.int32_types.contains_key(&ty)
    }

    #[inline]
    fn is_u64(&self, ty: u32) -> bool {
        self.int64_types.get(&ty) == Some(&0)
    }

    #[inline]
    fn is_uvec2(&self, ty: u32) -> bool {
        self.vec_types
            .get(&ty)
            .is_some_and(|&(elem, count)| count == 2 && self.is_u32(elem))
    }

    #[inline]
    fn const_int_u64(&self, id: u32) -> Option<u64> {
        if let Some(&v) = self.const_u64.get(&id) {
            Some(v)
        } else {
            self.const_u32.get(&id).copied().map(u64::from)
        }
    }

    /// Identify a VA-translate helper function `(guest_va, access_bytes, is_write) ->
    /// { bda, valid }` structurally without inspecting `OpName`:
    /// - Non-entry reachable function with signature `(uvec2 | u64, u32, bool)`, or that plus the
    ///   trailing `u32` call-site index of a sampling helper, and a 2-field return struct
    ///   `{ uvec2 | u64, bool }`.
    /// - Read-only leaf (no `OpStore`, `OpCopyMemory*`, `OpFunctionCall`, or atomics).
    /// - Reads `PushConstant` members strictly inside `[guest_member_end .. guest_member_end + 8)`
    ///   (never guest root parameters `< guest_member_end`).
    /// - References `is_write` (param 2) or checks `VA_ENTRY_FLAG_WRITE_PROTECTED` (`16`).
    fn is_va_translate_helper(&self, f: &FuncInfo, guest_member_end: usize) -> bool {
        let takes_site = f.params.len() == 4 && self.is_u32(f.params[3].0);
        if f.id == self.main_entry_id || (f.params.len() != 3 && !takes_site) {
            return false;
        }
        let (p0_ty, _) = f.params[0];
        let (p1_ty, _) = f.params[1];
        let (p2_ty, p_is_write) = f.params[2];
        if !(self.is_uvec2(p0_ty) || self.is_u64(p0_ty))
            || !self.is_u32(p1_ty)
            || !self.bool_types.contains(&p2_ty)
        {
            return false;
        }
        let Some(ret_fields) = self.struct_members.get(&f.return_type) else {
            return false;
        };
        if ret_fields.len() != 2
            || !(self.is_uvec2(ret_fields[0]) || self.is_u64(ret_fields[0]))
            || !self.bool_types.contains(&ret_fields[1])
        {
            return false;
        }

        let va_end = guest_member_end.saturating_add(VA_TABLE_SHADER_BINDING_DWORDS as usize);
        let telem_end =
            va_end.saturating_add(crate::rt_control::BVH_TELEMETRY_BINDING_DWORDS as usize);
        let wp_mask = VA_ENTRY_FLAG_WRITE_PROTECTED as u32;
        let mut saw_va_pc_access = false;
        let mut saw_write_or_wp = false;

        for inst in &f.insts {
            let ops = inst.ops(self.words);
            match inst.opcode {
                OP_STORE | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED => {
                    return false;
                }
                OP_FUNCTION_CALL => {
                    // Allow `#1067` `F_va` telemetry atomic helper calls `(u64, u32, bool) -> u32`
                    // with constant addend `1`, and `#1140` bounded miss-sample helper calls
                    // `(u64, u32, u32, u32, bool) -> u32`, when `NYXIA_RT_BVH_TELEMETRY=1` is active.
                    let is_telem_atomic_call = ops.len() == 6
                        && self.is_u32(ops[0])
                        && self.const_u32.get(&ops[4]) == Some(&1)
                        && self.funcs.get(&ops[2]).is_some_and(|callee| {
                            callee.params.len() == 3
                                && self.is_u64(callee.params[0].0)
                                && self.is_u32(callee.params[1].0)
                                && self.bool_types.contains(&callee.params[2].0)
                                && self.is_u32(callee.return_type)
                        });
                    // The miss record helper `(uvec2, u32, bool, bool) -> u32`.
                    let is_miss_call = ops.len() == 7
                        && self.is_u32(ops[0])
                        && self.funcs.get(&ops[2]).is_some_and(|callee| {
                            callee.params.len() == 4
                                && self.is_uvec2(callee.params[0].0)
                                && self.is_u32(callee.params[1].0)
                                && self.bool_types.contains(&callee.params[2].0)
                                && self.bool_types.contains(&callee.params[3].0)
                                && self.is_u32(callee.return_type)
                        });
                    let is_telem_sample_call = ops.len() == 8
                        && self.is_u32(ops[0])
                        && self.funcs.get(&ops[2]).is_some_and(|callee| {
                            callee.params.len() == 5
                                && self.is_u64(callee.params[0].0)
                                && self.is_u32(callee.params[1].0)
                                && self.is_u32(callee.params[2].0)
                                && self.is_u32(callee.params[3].0)
                                && self.bool_types.contains(&callee.params[4].0)
                                && self.is_u32(callee.return_type)
                        });
                    if !is_telem_atomic_call && !is_telem_sample_call && !is_miss_call {
                        return false;
                    }
                }
                op if is_atomic_op(op) => return false,
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN
                    if ops.len() >= 4 && self.pc_vars.contains(&ops[2]) =>
                {
                    let Some(&member_idx) = self.const_u32.get(&ops[3]) else {
                        return false;
                    };
                    let idx = member_idx as usize;
                    if idx >= guest_member_end && idx < va_end {
                        saw_va_pc_access = true;
                    } else if idx < va_end || idx >= telem_end {
                        return false;
                    }
                }
                OP_BITWISE_AND
                    if ops.len() == 4
                        && (self.const_u32.get(&ops[2]) == Some(&wp_mask)
                            || self.const_u32.get(&ops[3]) == Some(&wp_mask)) =>
                {
                    saw_write_or_wp = true;
                }
                _ => {}
            }
            if !saw_write_or_wp && ops.contains(&p_is_write) {
                saw_write_or_wp = true;
            }
        }

        saw_va_pc_access && saw_write_or_wp
    }
}

struct RootMemberMaps {
    member_to_const: HashMap<usize, (u32, u32)>,
    member_to_desc: HashMap<usize, u32>,
    guest_member_end: usize,
}

/// Build mappings from `PushConstant` `RootBlock` struct member index to:
/// - `(param_idx, dword_offset)` for `RootParamMeta::Constants`,
/// - `param_idx` for root descriptors (`RootParamMeta::Cbv | Srv | Uav`),
///
/// together with the total guest member count.
///
/// Mirrors `spirv_meta::va_table_guard::count_guest_root_block_members` and
/// `spirv_meta::psb_analysis::collect_root_desc_uvec4_members` exactly.
fn build_root_member_maps(root_params: &[RootParamMeta]) -> RootMemberMaps {
    let mut member_to_const: HashMap<usize, (u32, u32)> = HashMap::new();
    let mut member_to_desc: HashMap<usize, u32> = HashMap::new();
    let mut cursor = 0usize;
    for (param_idx, param) in root_params.iter().enumerate() {
        match param {
            RootParamMeta::Constants { dword_count, .. } => {
                if let Ok(param_idx_u32) = u32::try_from(param_idx) {
                    for dw in 0..*dword_count {
                        member_to_const.insert(cursor, (param_idx_u32, dw));
                        cursor = cursor.saturating_add(1);
                    }
                } else {
                    cursor = cursor.saturating_add(*dword_count as usize);
                }
            }
            RootParamMeta::Cbv { .. } | RootParamMeta::Srv { .. } | RootParamMeta::Uav { .. } => {
                if let Ok(param_idx_u32) = u32::try_from(param_idx) {
                    member_to_desc.insert(cursor, param_idx_u32);
                }
                cursor = cursor.saturating_add(1);
            }
            RootParamMeta::ResourceHeap | RootParamMeta::SamplerHeap => {
                cursor = cursor.saturating_add(1);
            }
            RootParamMeta::Table { ranges, .. } => {
                let host_ranges = crate::root_sig::coalesce_host_table_ranges(ranges);
                cursor = cursor.saturating_add(host_ranges.len());
            }
        }
    }
    RootMemberMaps {
        member_to_const,
        member_to_desc,
        guest_member_end: cursor,
    }
}

/// Linear affine byte offset expression: `var * scale + const_off` (or pure constant when `term`
/// is `None`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LinearOffset {
    term: Option<(u32, u64)>,
    const_off: u64,
}

/// Proven PSB address rooted at a guest root descriptor:
/// `root_desc(desc_param) + idx * stride + const_offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RootDescAddr {
    desc_param: u32,
    idx_stride: Option<(u32, u64)>,
    const_offset: u64,
}

fn combine_addr_offset(base: RootDescAddr, off: LinearOffset) -> Option<RootDescAddr> {
    let const_offset = base.const_offset.checked_add(off.const_off)?;
    let idx_stride = match (base.idx_stride, off.term) {
        (None, x) | (x, None) => x,
        (Some((v1, s1)), Some((v2, s2))) if v1 == v2 => Some((v1, s1.checked_add(s2)?)),
        (Some(_), Some(_)) => return None,
    };
    Some(RootDescAddr {
        desc_param: base.desc_param,
        idx_stride,
        const_offset,
    })
}

struct BackwardWalker<'a> {
    module: &'a ScanModule<'a>,
    member_to_const: &'a HashMap<usize, (u32, u32)>,
    member_to_desc: &'a HashMap<usize, u32>,
    callers_of: &'a HashMap<u32, Vec<(u32, Vec<u32>)>>,
    visited_va64: HashSet<(u32, u32)>,
    visited_pair32: HashSet<(u32, u32, u32)>,
    visited_shifted32: HashSet<(u32, u32, u8)>,
    visited_shifted64: HashSet<(u32, u32, u8)>,
    steps: usize,
    out: Vec<RootConstVaPair>,
    shifted_out: Vec<RootConstShiftedVa>,
    indirect_out: Vec<IndirectVaRootDesc>,
}

impl<'a> BackwardWalker<'a> {
    fn unwrap_copy_bitcast(&self, fn_id: u32, mut id: u32) -> u32 {
        let Some(f) = self.module.funcs.get(&fn_id) else {
            return id;
        };
        for _ in 0..16 {
            let Some(def) = f.defs.get(&id) else {
                break;
            };
            let ops = def.ops(self.module.words);
            if matches!(def.opcode, OP_COPY_OBJECT | OP_BITCAST) && ops.len() == 3 {
                id = ops[2];
            } else {
                break;
            }
        }
        id
    }

    /// Resolve a 32-bit SSA value that comes directly from a `PushConstant` struct member load
    /// (allowing `OpCopyObject`/`OpBitcast` wrappers). Never crosses non-PC `OpLoad`s.
    fn trace_pc_u32_member(&self, fn_id: u32, id: u32) -> Option<usize> {
        let f = self.module.funcs.get(&fn_id)?;
        let unwrapped = self.unwrap_copy_bitcast(fn_id, id);
        let def = f.defs.get(&unwrapped)?;
        let ops = def.ops(self.module.words);
        match def.opcode {
            OP_LOAD if ops.len() >= 3 => {
                let ptr_id = self.unwrap_copy_bitcast(fn_id, ops[2]);
                let ac = f.defs.get(&ptr_id)?;
                let ac_ops = ac.ops(self.module.words);
                if matches!(ac.opcode, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                    && ac_ops.len() == 4
                    && self.module.pc_vars.contains(&ac_ops[2])
                {
                    let &member_idx = self.module.const_u32.get(&ac_ops[3])?;
                    return Some(member_idx as usize);
                }
                None
            }
            OP_COMPOSITE_EXTRACT if ops.len() == 4 => {
                let base_id = self.unwrap_copy_bitcast(fn_id, ops[2]);
                let load_def = f.defs.get(&base_id)?;
                let load_ops = load_def.ops(self.module.words);
                if load_def.opcode == OP_LOAD
                    && load_ops.len() >= 3
                    && self.module.pc_vars.contains(&load_ops[2])
                {
                    return Some(ops[3] as usize);
                }
                None
            }
            _ => None,
        }
    }

    /// Resolve a 32-bit SSA value to a single `PushConstant` struct member index through trivial
    /// constant-operand scalar ALU wrappers (e.g. `PC[hi] & 0xFFFF`, `PC[lo] + 16`, or bitfield
    /// extract). Used solely for little-endian adjacency disambiguation so a root-constant 32-bit
    /// byte offset added to `base_lo` is not falsely paired with `base_hi`.
    fn trace_pc_u32_member_through_const_alu(&self, fn_id: u32, mut id: u32) -> Option<usize> {
        let f = self.module.funcs.get(&fn_id)?;
        for _ in 0..8 {
            if let Some(m) = self.trace_pc_u32_member(fn_id, id) {
                return Some(m);
            }
            let unwrapped = self.unwrap_copy_bitcast(fn_id, id);
            let def = f.defs.get(&unwrapped)?;
            let ops = def.ops(self.module.words);
            match def.opcode {
                OP_BIT_FIELD_U_EXTRACT | OP_BIT_FIELD_S_EXTRACT if ops.len() == 5 => {
                    id = ops[2];
                }
                OP_I_SUB if ops.len() == 4 && self.module.const_u32.contains_key(&ops[3]) => {
                    id = ops[2];
                }
                OP_I_ADD | OP_BITWISE_OR | OP_BITWISE_AND if ops.len() == 4 => {
                    let a_const = self.module.const_u32.contains_key(&ops[2]);
                    let b_const = self.module.const_u32.contains_key(&ops[3]);
                    if b_const && !a_const {
                        id = ops[2];
                    } else if a_const && !b_const {
                        id = ops[3];
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        None
    }

    /// Walk a binary low-32-bit ALU operation `(a_lo op b_lo)` paired with `hi`, skipping constant
    /// operands and preferring exact little-endian adjacency (`lo_member + 1 == hi_member`) when
    /// both operands resolve to `PushConstant` members so a root-constant byte offset is not
    /// spuriously paired with `hi`.
    fn walk_binary_lo_with_hi(&mut self, fn_id: u32, a_lo: u32, b_lo: u32, hi: u32) {
        let a_const = self.module.const_u32.contains_key(&a_lo);
        let b_const = self.module.const_u32.contains_key(&b_lo);
        if a_const && b_const {
            return;
        }
        if a_const {
            self.walk_pair32(fn_id, b_lo, hi);
            return;
        }
        if b_const {
            self.walk_pair32(fn_id, a_lo, hi);
            return;
        }
        if let (Some(am), Some(bm), Some(hm)) = (
            self.trace_pc_u32_member_through_const_alu(fn_id, a_lo),
            self.trace_pc_u32_member_through_const_alu(fn_id, b_lo),
            self.trace_pc_u32_member_through_const_alu(fn_id, hi),
        ) {
            let a_adj = am.checked_add(1) == Some(hm);
            let b_adj = bm.checked_add(1) == Some(hm);
            if a_adj && !b_adj {
                self.walk_pair32(fn_id, a_lo, hi);
                return;
            } else if b_adj && !a_adj {
                self.walk_pair32(fn_id, b_lo, hi);
                return;
            }
        }
        self.walk_pair32(fn_id, a_lo, hi);
        self.walk_pair32(fn_id, b_lo, hi);
    }

    /// Symmetric helper for a binary high-32-bit ALU operation `(a_hi op b_hi)` paired with `lo`
    /// (for example `gfx10-spv` masking a 48-bit VA high dword via `hi & 0xFFFF` before `pack_u64`).
    fn walk_binary_hi_with_lo(&mut self, fn_id: u32, lo: u32, a_hi: u32, b_hi: u32) {
        let a_const = self.module.const_u32.contains_key(&a_hi);
        let b_const = self.module.const_u32.contains_key(&b_hi);
        if a_const && b_const {
            return;
        }
        if a_const {
            self.walk_pair32(fn_id, lo, b_hi);
            return;
        }
        if b_const {
            self.walk_pair32(fn_id, lo, a_hi);
            return;
        }
        if let (Some(lm), Some(am), Some(bm)) = (
            self.trace_pc_u32_member_through_const_alu(fn_id, lo),
            self.trace_pc_u32_member_through_const_alu(fn_id, a_hi),
            self.trace_pc_u32_member_through_const_alu(fn_id, b_hi),
        ) {
            let a_adj = lm.checked_add(1) == Some(am);
            let b_adj = lm.checked_add(1) == Some(bm);
            if a_adj && !b_adj {
                self.walk_pair32(fn_id, lo, a_hi);
                return;
            } else if b_adj && !a_adj {
                self.walk_pair32(fn_id, lo, b_hi);
                return;
            }
        }
        self.walk_pair32(fn_id, lo, a_hi);
        self.walk_pair32(fn_id, lo, b_hi);
    }

    /// Match `OpUConvert(u64, inner_32)` (allowing `OpCopyObject`/`OpBitcast` wrappers).
    fn unwrap_uconvert_from_32(&self, fn_id: u32, id: u32) -> Option<u32> {
        let f = self.module.funcs.get(&fn_id)?;
        let unwrapped = self.unwrap_copy_bitcast(fn_id, id);
        let def = f.defs.get(&unwrapped)?;
        let ops = def.ops(self.module.words);
        if def.opcode == OP_U_CONVERT && ops.len() == 3 {
            // Confirm `ops[0]` is a 64-bit int and `ops[2]` is not itself a 64-bit value.
            if self.module.int64_types.contains_key(&ops[0]) {
                return Some(ops[2]);
            }
        }
        None
    }

    /// Match `OpShiftLeftLogical(u64, OpUConvert(u64, inner_32), 32)` (allowing wrappers).
    fn unwrap_shl32_from_32(&self, fn_id: u32, id: u32) -> Option<u32> {
        let f = self.module.funcs.get(&fn_id)?;
        let unwrapped = self.unwrap_copy_bitcast(fn_id, id);
        let def = f.defs.get(&unwrapped)?;
        let ops = def.ops(self.module.words);
        if def.opcode == OP_SHIFT_LEFT_LOGICAL
            && ops.len() == 4
            && self.module.const_int_u64(ops[3]) == Some(32)
        {
            return self.unwrap_uconvert_from_32(fn_id, ops[2]);
        }
        None
    }

    /// Match `FSSM emit_addr_to_uvec2` split:
    /// `lo = OpUConvert(u32, x)` and `hi = OpUConvert(u32, OpShiftRightLogical(u64, x, 32))`.
    fn match_u64_split(&self, fn_id: u32, lo_id: u32, hi_id: u32) -> Option<u32> {
        let f = self.module.funcs.get(&fn_id)?;
        let lo_def = f.defs.get(&lo_id)?;
        let lo_ops = lo_def.ops(self.module.words);
        if lo_def.opcode != OP_U_CONVERT
            || lo_ops.len() != 3
            || !self.module.is_i32_or_u32(lo_ops[0])
        {
            return None;
        }
        let hi_def = f.defs.get(&hi_id)?;
        let hi_ops = hi_def.ops(self.module.words);
        if hi_def.opcode != OP_U_CONVERT
            || hi_ops.len() != 3
            || !self.module.is_i32_or_u32(hi_ops[0])
        {
            return None;
        }
        let hi_src = self.unwrap_copy_bitcast(fn_id, hi_ops[2]);
        let shr_def = f.defs.get(&hi_src)?;
        let shr_ops = shr_def.ops(self.module.words);
        if shr_def.opcode != OP_SHIFT_RIGHT_LOGICAL
            || shr_ops.len() != 4
            || self.module.const_int_u64(shr_ops[3]) != Some(32)
        {
            return None;
        }
        let base_lo = self.unwrap_copy_bitcast(fn_id, lo_ops[2]);
        let base_hi = self.unwrap_copy_bitcast(fn_id, shr_ops[2]);
        (base_lo == base_hi).then_some(base_lo)
    }

    /// Check if `is_write_id` in `fn_id` is provably `OpConstantFalse` (including across
    /// `OpCopyObject` and function parameters when every reachable caller passes false).
    fn is_definitely_false(&self, fn_id: u32, id: u32, depth: usize) -> bool {
        if depth > 8 {
            return false;
        }
        let unwrapped = self.unwrap_copy_bitcast(fn_id, id);
        if self.module.const_false_ids.contains(&unwrapped) {
            return true;
        }
        let Some(f) = self.module.funcs.get(&fn_id) else {
            return false;
        };
        if let Some(&param_idx) = f.param_index.get(&unwrapped)
            && let Some(callers) = self.callers_of.get(&fn_id)
            && !callers.is_empty()
        {
            return callers.iter().all(|(caller_fn, args)| {
                args.get(param_idx)
                    .is_some_and(|&arg| self.is_definitely_false(*caller_fn, arg, depth + 1))
            });
        }
        false
    }

    /// Decompose a 32-bit or 64-bit byte-offset expression into a linear affine form
    /// `var * scale + const_off`, handling `OpIMul`, `OpUMulExtended`/`OpSMulExtended`,
    /// `OpShiftLeftLogical`, `OpIAdd`/`OpIAddCarry`, `OpISub`/`OpISubBorrow`, and disjoint-bit
    /// constant `OpBitwiseOr`. Any non-decomposable SSA value (such as `group_id * 64 + local_id`
    /// or `GlobalInvocationId.x`) becomes an opaque base variable `1 * id + 0`.
    fn eval_linear_offset(&self, fn_id: u32, raw_id: u32, depth: usize) -> Option<LinearOffset> {
        let opaque = |id: u32| LinearOffset {
            term: Some((id, 1)),
            const_off: 0,
        };
        if depth > 16 {
            return Some(opaque(raw_id));
        }
        let f = self.module.funcs.get(&fn_id)?;
        let mut id = raw_id;
        for _ in 0..16 {
            if let Some(c) = self.module.const_int_u64(id) {
                return Some(LinearOffset {
                    term: None,
                    const_off: c,
                });
            }
            let Some(&def) = f.defs.get(&id) else {
                return Some(opaque(id));
            };
            let ops = def.ops(self.module.words);
            if matches!(
                def.opcode,
                OP_COPY_OBJECT | OP_BITCAST | OP_U_CONVERT | OP_S_CONVERT
            ) && ops.len() == 3
            {
                id = ops[2];
                continue;
            }
            break;
        }
        if let Some(c) = self.module.const_int_u64(id) {
            return Some(LinearOffset {
                term: None,
                const_off: c,
            });
        }
        let Some(&def) = f.defs.get(&id) else {
            return Some(opaque(id));
        };
        let ops = def.ops(self.module.words);

        let eval_mul = |a_id: u32, b_id: u32| -> Option<LinearOffset> {
            let la = self.eval_linear_offset(fn_id, a_id, depth + 1)?;
            let lb = self.eval_linear_offset(fn_id, b_id, depth + 1)?;
            match (la.term, lb.term) {
                (None, None) => Some(LinearOffset {
                    term: None,
                    const_off: la.const_off.checked_mul(lb.const_off)?,
                }),
                (Some((v, s)), None) => {
                    if lb.const_off == 0 {
                        Some(LinearOffset {
                            term: None,
                            const_off: 0,
                        })
                    } else {
                        Some(LinearOffset {
                            term: Some((v, s.checked_mul(lb.const_off)?)),
                            const_off: la.const_off.checked_mul(lb.const_off)?,
                        })
                    }
                }
                (None, Some((v, s))) => {
                    if la.const_off == 0 {
                        Some(LinearOffset {
                            term: None,
                            const_off: 0,
                        })
                    } else {
                        Some(LinearOffset {
                            term: Some((v, s.checked_mul(la.const_off)?)),
                            const_off: lb.const_off.checked_mul(la.const_off)?,
                        })
                    }
                }
                (Some(_), Some(_)) => Some(opaque(id)),
            }
        };

        let eval_add = |a_id: u32, b_id: u32| -> Option<LinearOffset> {
            let la = self.eval_linear_offset(fn_id, a_id, depth + 1)?;
            let lb = self.eval_linear_offset(fn_id, b_id, depth + 1)?;
            let term = match (la.term, lb.term) {
                (None, x) | (x, None) => x,
                (Some((v1, s1)), Some((v2, s2))) if v1 == v2 => Some((v1, s1.checked_add(s2)?)),
                (Some(_), Some(_)) => return Some(opaque(id)),
            };
            Some(LinearOffset {
                term,
                const_off: la.const_off.checked_add(lb.const_off)?,
            })
        };

        let eval_sub = |a_id: u32, b_id: u32| -> Option<LinearOffset> {
            let la = self.eval_linear_offset(fn_id, a_id, depth + 1)?;
            let lb = self.eval_linear_offset(fn_id, b_id, depth + 1)?;
            match (la.term, lb.term) {
                (t, None) => match la.const_off.checked_sub(lb.const_off) {
                    Some(const_off) => Some(LinearOffset { term: t, const_off }),
                    None => Some(opaque(id)),
                },
                (Some((v1, s1)), Some((v2, s2))) if v1 == v2 && s1 >= s2 => {
                    match la.const_off.checked_sub(lb.const_off) {
                        Some(const_off) => Some(LinearOffset {
                            term: (s1 > s2).then_some((v1, s1 - s2)),
                            const_off,
                        }),
                        None => Some(opaque(id)),
                    }
                }
                _ => Some(opaque(id)),
            }
        };

        match def.opcode {
            OP_I_MUL if ops.len() == 4 => eval_mul(ops[2], ops[3]),
            OP_I_ADD if ops.len() == 4 => eval_add(ops[2], ops[3]),
            OP_I_SUB if ops.len() == 4 => eval_sub(ops[2], ops[3]),
            OP_COMPOSITE_EXTRACT if ops.len() == 4 && ops[3] == 0 => {
                let agg_id = self.unwrap_copy_bitcast(fn_id, ops[2]);
                let Some(&agg_def) = f.defs.get(&agg_id) else {
                    return Some(opaque(id));
                };
                let agg_ops = agg_def.ops(self.module.words);
                match agg_def.opcode {
                    OP_U_MUL_EXTENDED | OP_S_MUL_EXTENDED if agg_ops.len() == 4 => {
                        eval_mul(agg_ops[2], agg_ops[3])
                    }
                    OP_I_ADD_CARRY if agg_ops.len() == 4 => eval_add(agg_ops[2], agg_ops[3]),
                    OP_I_SUB_BORROW if agg_ops.len() == 4 => eval_sub(agg_ops[2], agg_ops[3]),
                    _ => Some(opaque(id)),
                }
            }
            OP_SHIFT_LEFT_LOGICAL if ops.len() == 4 => {
                let Some(shift) = self.module.const_int_u64(ops[3]) else {
                    return Some(opaque(id));
                };
                if shift >= 32 {
                    return None;
                }
                let factor = 1u64 << shift;
                let la = self.eval_linear_offset(fn_id, ops[2], depth + 1)?;
                let term = match la.term {
                    Some((v, s)) => Some((v, s.checked_mul(factor)?)),
                    None => None,
                };
                Some(LinearOffset {
                    term,
                    const_off: la.const_off.checked_mul(factor)?,
                })
            }
            OP_BITWISE_OR if ops.len() == 4 => {
                let la = self.eval_linear_offset(fn_id, ops[2], depth + 1)?;
                let lb = self.eval_linear_offset(fn_id, ops[3], depth + 1)?;
                match (la.term, lb.term) {
                    (None, None) => Some(LinearOffset {
                        term: None,
                        const_off: la.const_off | lb.const_off,
                    }),
                    (Some((v, scale)), None) => {
                        let c = lb.const_off;
                        let low_bit = scale & scale.wrapping_neg();
                        if low_bit > 0 && c < low_bit && (la.const_off & c) == 0 {
                            Some(LinearOffset {
                                term: Some((v, scale)),
                                const_off: la.const_off | c,
                            })
                        } else {
                            Some(opaque(id))
                        }
                    }
                    (None, Some((v, scale))) => {
                        let c = la.const_off;
                        let low_bit = scale & scale.wrapping_neg();
                        if low_bit > 0 && c < low_bit && (lb.const_off & c) == 0 {
                            Some(LinearOffset {
                                term: Some((v, scale)),
                                const_off: lb.const_off | c,
                            })
                        } else {
                            Some(opaque(id))
                        }
                    }
                    (Some(_), Some(_)) => Some(opaque(id)),
                }
            }
            _ => Some(opaque(id)),
        }
    }

    /// Resolve a `uvec4` (or `u64`/`uvec2`) `PushConstant` `RootBlock` load to its member index.
    fn trace_pc_member_load(&self, fn_id: u32, id: u32) -> Option<usize> {
        let f = self.module.funcs.get(&fn_id)?;
        let unwrapped = self.unwrap_copy_bitcast(fn_id, id);
        let def = f.defs.get(&unwrapped)?;
        let ops = def.ops(self.module.words);
        match def.opcode {
            OP_LOAD if ops.len() >= 3 => {
                let ptr_id = self.unwrap_copy_bitcast(fn_id, ops[2]);
                let ac = f.defs.get(&ptr_id)?;
                let ac_ops = ac.ops(self.module.words);
                if matches!(ac.opcode, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                    && ac_ops.len() == 4
                    && self.module.pc_vars.contains(&ac_ops[2])
                {
                    let &member_idx = self.module.const_u32.get(&ac_ops[3])?;
                    return Some(member_idx as usize);
                }
                None
            }
            OP_COMPOSITE_EXTRACT if ops.len() == 4 => {
                let base_id = self.unwrap_copy_bitcast(fn_id, ops[2]);
                let load_def = f.defs.get(&base_id)?;
                let load_ops = load_def.ops(self.module.words);
                if load_def.opcode == OP_LOAD
                    && load_ops.len() >= 3
                    && self.module.pc_vars.contains(&load_ops[2])
                {
                    return Some(ops[3] as usize);
                }
                None
            }
            _ => None,
        }
    }

    /// Resolve a 32-bit SSA value that comes from lane `0` or `1` of a `RootDescriptor` `uvec4`
    /// `PushConstant` member (allowing `& 0xFFFF` / bitfield masks on lane 1, as emitted by
    /// `extract_vsharp_base_and_size` and `gfx10-spv`).
    fn trace_root_desc_lane(
        &self,
        fn_id: u32,
        mut id: u32,
        allow_mask: bool,
    ) -> Option<(u32, u32)> {
        let f = self.module.funcs.get(&fn_id)?;
        for _ in 0..6 {
            id = self.unwrap_copy_bitcast(fn_id, id);
            let def = f.defs.get(&id)?;
            let ops = def.ops(self.module.words);
            match def.opcode {
                OP_COMPOSITE_EXTRACT if ops.len() == 4 && (ops[3] == 0 || ops[3] == 1) => {
                    if let Some(member_idx) = self.trace_pc_member_load(fn_id, ops[2])
                        && let Some(&desc_param) = self.member_to_desc.get(&member_idx)
                    {
                        return Some((desc_param, ops[3]));
                    }
                    return None;
                }
                OP_LOAD if ops.len() >= 3 => {
                    let ptr_id = self.unwrap_copy_bitcast(fn_id, ops[2]);
                    let ac = f.defs.get(&ptr_id)?;
                    let ac_ops = ac.ops(self.module.words);
                    if matches!(ac.opcode, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                        && ac_ops.len() == 5
                        && self.module.pc_vars.contains(&ac_ops[2])
                        && let Some(&member_idx) = self.module.const_u32.get(&ac_ops[3])
                        && let Some(&lane) = self.module.const_u32.get(&ac_ops[4])
                        && (lane == 0 || lane == 1)
                        && let Some(&desc_param) = self.member_to_desc.get(&(member_idx as usize))
                    {
                        return Some((desc_param, lane));
                    }
                    return None;
                }
                OP_BITWISE_AND if allow_mask && ops.len() == 4 => {
                    let a_const = self.module.const_u32.contains_key(&ops[2]);
                    let b_const = self.module.const_u32.contains_key(&ops[3]);
                    if b_const && !a_const {
                        id = ops[2];
                    } else if a_const && !b_const {
                        id = ops[3];
                    } else {
                        return None;
                    }
                }
                OP_BIT_FIELD_U_EXTRACT | OP_BIT_FIELD_S_EXTRACT if allow_mask && ops.len() == 5 => {
                    id = ops[2];
                }
                _ => return None,
            }
        }
        None
    }

    /// Trace a `(lo, hi)` 32-bit address pair back to `root_desc(desc_param) + idx * stride + off`.
    fn trace_root_desc_pair32(
        &self,
        fn_id: u32,
        raw_lo: u32,
        raw_hi: u32,
        depth: usize,
    ) -> Option<RootDescAddr> {
        if depth > 16 {
            return None;
        }
        let f = self.module.funcs.get(&fn_id)?;
        let lo = self.unwrap_copy_bitcast(fn_id, raw_lo);
        let hi = self.unwrap_copy_bitcast(fn_id, raw_hi);

        // 1. Direct root-descriptor `uvec4` lanes (0, 1).
        if let (Some((p_lo, 0)), Some((p_hi, 1))) = (
            self.trace_root_desc_lane(fn_id, lo, false),
            self.trace_root_desc_lane(fn_id, hi, true),
        ) && p_lo == p_hi
        {
            return Some(RootDescAddr {
                desc_param: p_lo,
                idx_stride: None,
                const_offset: 0,
            });
        }

        // 2. Single-caller interprocedural `(param_lo, param_hi)`.
        if let (Some(&p_lo), Some(&p_hi)) = (f.param_index.get(&lo), f.param_index.get(&hi)) {
            let callers = self.callers_of.get(&fn_id)?;
            if callers.len() == 1 {
                let (caller_fn, args) = &callers[0];
                return self.trace_root_desc_pair32(
                    *caller_fn,
                    *args.get(p_lo)?,
                    *args.get(p_hi)?,
                    depth + 1,
                );
            }
            return None;
        }

        // 3. `u64` split into `(UConvert(u32, x), UConvert(u32, x >> 32))`.
        if let Some(u64_id) = self.match_u64_split(fn_id, lo, hi) {
            return self.trace_root_desc_addr(fn_id, u64_id, depth + 1);
        }

        let lo_def = f.defs.get(&lo).copied();
        let hi_def = f.defs.get(&hi).copied();

        // 4. `OpCompositeExtract(v, 0)` + `OpCompositeExtract(v, 1)` on the same `uvec2`.
        if let (Some(ld), Some(hd)) = (lo_def, hi_def)
            && ld.opcode == OP_COMPOSITE_EXTRACT
            && hd.opcode == OP_COMPOSITE_EXTRACT
        {
            let lops = ld.ops(self.module.words);
            let hops = hd.ops(self.module.words);
            if lops.len() == 4 && hops.len() == 4 && lops[3] == 0 && hops[3] == 1 {
                let lv = self.unwrap_copy_bitcast(fn_id, lops[2]);
                let hv = self.unwrap_copy_bitcast(fn_id, hops[2]);
                if lv == hv {
                    return self.trace_root_desc_addr(fn_id, lv, depth + 1);
                }
            }
        }

        // 5. 64-bit emulated addition via `OpIAddCarry` + carry into `hi` (`add_u64_offset_raw`).
        if let (Some(ld), Some(hd)) = (lo_def, hi_def)
            && ld.opcode == OP_COMPOSITE_EXTRACT
            && hd.opcode == OP_I_ADD
        {
            let lops = ld.ops(self.module.words);
            let hops = hd.ops(self.module.words);
            if lops.len() == 4
                && lops[3] == 0
                && hops.len() == 4
                && let Some(&addc_def) = f.defs.get(&lops[2])
                && addc_def.opcode == OP_I_ADD_CARRY
            {
                let addc_ops = addc_def.ops(self.module.words);
                let carry_struct = lops[2];
                let is_carry = |cid: u32| -> bool {
                    let cid = self.unwrap_copy_bitcast(fn_id, cid);
                    f.defs.get(&cid).is_some_and(|d| {
                        let dops = d.ops(self.module.words);
                        d.opcode == OP_COMPOSITE_EXTRACT
                            && dops.len() == 4
                            && dops[2] == carry_struct
                            && dops[3] == 1
                    })
                };
                if addc_ops.len() == 4 {
                    let other_hi = if is_carry(hops[3]) {
                        Some(self.unwrap_copy_bitcast(fn_id, hops[2]))
                    } else if is_carry(hops[2]) {
                        Some(self.unwrap_copy_bitcast(fn_id, hops[3]))
                    } else {
                        None
                    };
                    if let Some(other_hi) = other_hi {
                        let a_lo = addc_ops[2];
                        let b_lo = addc_ops[3];
                        // 64-bit + 64-bit form where the offset's high dword is zero.
                        let base_hi = if let Some(&hi_sum) = f.defs.get(&other_hi)
                            && hi_sum.opcode == OP_I_ADD
                        {
                            let hs_ops = hi_sum.ops(self.module.words);
                            if hs_ops.len() == 4 {
                                if self.module.const_u32.get(&hs_ops[3]) == Some(&0) {
                                    Some(hs_ops[2])
                                } else if self.module.const_u32.get(&hs_ops[2]) == Some(&0) {
                                    Some(hs_ops[3])
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            Some(other_hi)
                        };
                        if let Some(base_hi) = base_hi {
                            if let Some(base) =
                                self.trace_root_desc_pair32(fn_id, a_lo, base_hi, depth + 1)
                                && let Some(off) = self.eval_linear_offset(fn_id, b_lo, 0)
                                && let Some(combined) = combine_addr_offset(base, off)
                            {
                                return Some(combined);
                            }
                            if let Some(base) =
                                self.trace_root_desc_pair32(fn_id, b_lo, base_hi, depth + 1)
                                && let Some(off) = self.eval_linear_offset(fn_id, a_lo, 0)
                                && let Some(combined) = combine_addr_offset(base, off)
                            {
                                return Some(combined);
                            }
                        }
                    }
                }
            }
        }

        // 6. Low-32-bit `OpIAdd(base_lo, off)` with invariant `hi`.
        if let Some(ld) = lo_def
            && ld.opcode == OP_I_ADD
        {
            let lops = ld.ops(self.module.words);
            if lops.len() == 4 {
                if let Some(base) = self.trace_root_desc_pair32(fn_id, lops[2], hi, depth + 1)
                    && let Some(off) = self.eval_linear_offset(fn_id, lops[3], 0)
                    && let Some(combined) = combine_addr_offset(base, off)
                {
                    return Some(combined);
                }
                if let Some(base) = self.trace_root_desc_pair32(fn_id, lops[3], hi, depth + 1)
                    && let Some(off) = self.eval_linear_offset(fn_id, lops[2], 0)
                    && let Some(combined) = combine_addr_offset(base, off)
                {
                    return Some(combined);
                }
            }
        }

        None
    }

    /// Trace a 64-bit (`uvec2` or `u64`) address value back to
    /// `root_desc(desc_param) + idx * stride + const_offset`.
    fn trace_root_desc_addr(&self, fn_id: u32, raw_id: u32, depth: usize) -> Option<RootDescAddr> {
        if depth > 16 {
            return None;
        }
        let f = self.module.funcs.get(&fn_id)?;
        let id = self.unwrap_copy_bitcast(fn_id, raw_id);

        if let Some(&param_idx) = f.param_index.get(&id) {
            let callers = self.callers_of.get(&fn_id)?;
            if callers.len() == 1 {
                let (caller_fn, args) = &callers[0];
                return self.trace_root_desc_addr(*caller_fn, *args.get(param_idx)?, depth + 1);
            }
            return None;
        }

        let def = f.defs.get(&id)?;
        let ops = def.ops(self.module.words);
        match def.opcode {
            OP_COMPOSITE_CONSTRUCT if ops.len() == 4 => {
                self.trace_root_desc_pair32(fn_id, ops[2], ops[3], depth + 1)
            }
            OP_VECTOR_SHUFFLE if ops.len() == 6 => {
                if ops[4] == 0 && ops[5] == 1 {
                    if let Some(member_idx) = self.trace_pc_member_load(fn_id, ops[2])
                        && let Some(&desc_param) = self.member_to_desc.get(&member_idx)
                    {
                        return Some(RootDescAddr {
                            desc_param,
                            idx_stride: None,
                            const_offset: 0,
                        });
                    }
                    self.trace_root_desc_addr(fn_id, ops[2], depth + 1)
                } else if ops[4] == 2 && ops[5] == 3 {
                    if let Some(member_idx) = self.trace_pc_member_load(fn_id, ops[3])
                        && let Some(&desc_param) = self.member_to_desc.get(&member_idx)
                    {
                        return Some(RootDescAddr {
                            desc_param,
                            idx_stride: None,
                            const_offset: 0,
                        });
                    }
                    self.trace_root_desc_addr(fn_id, ops[3], depth + 1)
                } else {
                    None
                }
            }
            OP_LOAD if ops.len() >= 3 => {
                let member_idx = self.trace_pc_member_load(fn_id, id)?;
                let &desc_param = self.member_to_desc.get(&member_idx)?;
                Some(RootDescAddr {
                    desc_param,
                    idx_stride: None,
                    const_offset: 0,
                })
            }
            OP_BITWISE_OR | OP_I_ADD if ops.len() == 4 => {
                let a = ops[2];
                let b = ops[3];
                if let (Some(lo_32), Some(hi_32)) = (
                    self.unwrap_uconvert_from_32(fn_id, a),
                    self.unwrap_shl32_from_32(fn_id, b),
                ) {
                    return self.trace_root_desc_pair32(fn_id, lo_32, hi_32, depth + 1);
                }
                if let (Some(lo_32), Some(hi_32)) = (
                    self.unwrap_uconvert_from_32(fn_id, b),
                    self.unwrap_shl32_from_32(fn_id, a),
                ) {
                    return self.trace_root_desc_pair32(fn_id, lo_32, hi_32, depth + 1);
                }
                if def.opcode == OP_I_ADD {
                    if let Some(base) = self.trace_root_desc_addr(fn_id, a, depth + 1)
                        && let Some(off) = self.eval_linear_offset(fn_id, b, 0)
                        && let Some(combined) = combine_addr_offset(base, off)
                    {
                        return Some(combined);
                    }
                    if let Some(base) = self.trace_root_desc_addr(fn_id, b, depth + 1)
                        && let Some(off) = self.eval_linear_offset(fn_id, a, 0)
                        && let Some(combined) = combine_addr_offset(base, off)
                    {
                        return Some(combined);
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Trace a `PhysicalStorageBuffer` pointer operand back to its rooted `RootDescAddr`.
    fn trace_psb_ptr_root_desc_addr(&self, fn_id: u32, mut ptr_id: u32) -> Option<RootDescAddr> {
        let f = self.module.funcs.get(&fn_id)?;
        for _ in 0..16 {
            let def = f.defs.get(&ptr_id)?;
            let ops = def.ops(self.module.words);
            if !self.module.psb_ptr_types.contains(&ops[0]) {
                return None;
            }
            match def.opcode {
                OP_COPY_OBJECT if ops.len() == 3 => {
                    ptr_id = ops[2];
                }
                OP_BITCAST if ops.len() == 3 => {
                    let src_is_psb = f.defs.get(&ops[2]).is_some_and(|sd| {
                        let sops = sd.ops(self.module.words);
                        !sops.is_empty() && self.module.psb_ptr_types.contains(&sops[0])
                    });
                    if src_is_psb {
                        ptr_id = ops[2];
                    } else {
                        return self.trace_root_desc_addr(fn_id, ops[2], 0);
                    }
                }
                OP_CONVERT_U_TO_PTR if ops.len() == 3 => {
                    return self.trace_root_desc_addr(fn_id, ops[2], 0);
                }
                _ => return None,
            }
        }
        None
    }

    /// Resolve a `PhysicalStorageBuffer` `OpLoad` result to its rooted `RootDescAddr`.
    fn trace_psb_load_root_desc_addr(&self, fn_id: u32, val_id: u32) -> Option<RootDescAddr> {
        let f = self.module.funcs.get(&fn_id)?;
        let unwrapped = self.unwrap_copy_bitcast(fn_id, val_id);
        let def = f.defs.get(&unwrapped)?;
        let ops = def.ops(self.module.words);
        if def.opcode == OP_LOAD && ops.len() >= 3 {
            self.trace_psb_ptr_root_desc_addr(fn_id, ops[2])
        } else {
            None
        }
    }

    fn record_indirect_va_if_valid(&mut self, addr: RootDescAddr) {
        if let Some((_, stride)) = addr.idx_stride
            && (MIN_INDIRECT_VA_STRIDE_BYTES..=MAX_INDIRECT_VA_STRIDE_BYTES).contains(&stride)
            && stride.is_multiple_of(4)
            && addr
                .const_offset
                .checked_add(8)
                .is_some_and(|end| end <= stride)
        {
            self.indirect_out.push(IndirectVaRootDesc {
                desc_param: addr.desc_param,
                stride_bytes: stride as u32,
                va_field_offset: addr.const_offset as u32,
            });
        }
    }

    /// Evaluate a bounded constant 32-bit integer SSA expression (handling emulated 64-bit shift
    /// constant derivations such as `OpCompositeExtract(OpConstantComposite(shift, 0), 0)`,
    /// `OpBitwiseAnd`, `OpISub`, `OpSelect`, etc.).
    fn eval_const_u32(&self, fn_id: u32, id: u32, depth: usize) -> Option<u32> {
        if depth >= 16 {
            return None;
        }
        if let Some(&v) = self.module.const_u32.get(&id) {
            return Some(v);
        }
        let f = self.module.funcs.get(&fn_id)?;
        let def = f.defs.get(&id)?;
        let ops = def.ops(self.module.words);
        match def.opcode {
            OP_COPY_OBJECT | OP_BITCAST if ops.len() == 3 && self.module.is_i32_or_u32(ops[0]) => {
                self.eval_const_u32(fn_id, ops[2], depth + 1)
            }
            OP_COMPOSITE_EXTRACT if ops.len() == 4 && (ops[3] == 0 || ops[3] == 1) => {
                let comp = self.unwrap_copy_bitcast(fn_id, ops[2]);
                if let Some(&(c0, c1)) = self.module.const_uvec2.get(&comp) {
                    return Some(if ops[3] == 0 { c0 } else { c1 });
                }
                let cd = f.defs.get(&comp)?;
                let cops = cd.ops(self.module.words);
                if cd.opcode == OP_COMPOSITE_CONSTRUCT && cops.len() == 4 {
                    let elem = if ops[3] == 0 { cops[2] } else { cops[3] };
                    self.eval_const_u32(fn_id, elem, depth + 1)
                } else {
                    None
                }
            }
            OP_BITWISE_AND if ops.len() == 4 => Some(
                self.eval_const_u32(fn_id, ops[2], depth + 1)?
                    & self.eval_const_u32(fn_id, ops[3], depth + 1)?,
            ),
            OP_BITWISE_OR if ops.len() == 4 => Some(
                self.eval_const_u32(fn_id, ops[2], depth + 1)?
                    | self.eval_const_u32(fn_id, ops[3], depth + 1)?,
            ),
            OP_I_ADD if ops.len() == 4 => Some(
                self.eval_const_u32(fn_id, ops[2], depth + 1)?
                    .wrapping_add(self.eval_const_u32(fn_id, ops[3], depth + 1)?),
            ),
            OP_I_SUB if ops.len() == 4 => Some(
                self.eval_const_u32(fn_id, ops[2], depth + 1)?
                    .wrapping_sub(self.eval_const_u32(fn_id, ops[3], depth + 1)?),
            ),
            OP_SHIFT_LEFT_LOGICAL if ops.len() == 4 => {
                let a = self.eval_const_u32(fn_id, ops[2], depth + 1)?;
                let b = self.eval_const_u32(fn_id, ops[3], depth + 1)?;
                (b < 32).then(|| a.wrapping_shl(b))
            }
            OP_SHIFT_RIGHT_LOGICAL if ops.len() == 4 => {
                let a = self.eval_const_u32(fn_id, ops[2], depth + 1)?;
                let b = self.eval_const_u32(fn_id, ops[3], depth + 1)?;
                (b < 32).then(|| a.wrapping_shr(b))
            }
            OP_SELECT if ops.len() == 5 => {
                let cond = self.eval_const_bool(fn_id, ops[2], depth + 1)?;
                let chosen = if cond { ops[3] } else { ops[4] };
                self.eval_const_u32(fn_id, chosen, depth + 1)
            }
            _ => None,
        }
    }

    /// Evaluate a bounded constant boolean SSA expression (`OpIEqual`, `OpUGreaterThanEqual`).
    fn eval_const_bool(&self, fn_id: u32, id: u32, depth: usize) -> Option<bool> {
        if depth >= 16 {
            return None;
        }
        if self.module.const_true_ids.contains(&id) {
            return Some(true);
        }
        if self.module.const_false_ids.contains(&id) {
            return Some(false);
        }
        let f = self.module.funcs.get(&fn_id)?;
        let def = f.defs.get(&id)?;
        let ops = def.ops(self.module.words);
        match def.opcode {
            OP_COPY_OBJECT if ops.len() == 3 => self.eval_const_bool(fn_id, ops[2], depth + 1),
            OP_I_EQUAL if ops.len() == 4 => Some(
                self.eval_const_u32(fn_id, ops[2], depth + 1)?
                    == self.eval_const_u32(fn_id, ops[3], depth + 1)?,
            ),
            OP_U_GREATER_THAN_EQUAL if ops.len() == 4 => Some(
                self.eval_const_u32(fn_id, ops[2], depth + 1)?
                    >= self.eval_const_u32(fn_id, ops[3], depth + 1)?,
            ),
            _ => None,
        }
    }

    /// Unwrap constant-folded `OpSelect`, zero-operand `OpBitwiseOr`, `OpCompositeExtract` of
    /// `OpCompositeConstruct`, and `OpCopyObject`/`OpBitcast` wrappers produced by emulated
    /// `v2uint` 64-bit shift lowering.
    fn unwrap_emulated_u32(&self, fn_id: u32, mut id: u32) -> u32 {
        let Some(f) = self.module.funcs.get(&fn_id) else {
            return id;
        };
        for _ in 0..16 {
            let Some(def) = f.defs.get(&id) else {
                break;
            };
            let ops = def.ops(self.module.words);
            match def.opcode {
                OP_COPY_OBJECT | OP_BITCAST
                    if ops.len() == 3 && self.module.is_i32_or_u32(ops[0]) =>
                {
                    id = ops[2];
                }
                OP_COMPOSITE_EXTRACT if ops.len() == 4 && (ops[3] == 0 || ops[3] == 1) => {
                    let comp = self.unwrap_copy_bitcast(fn_id, ops[2]);
                    if let Some(cd) = f.defs.get(&comp)
                        && cd.opcode == OP_COMPOSITE_CONSTRUCT
                    {
                        let cops = cd.ops(self.module.words);
                        if cops.len() == 4 {
                            id = if ops[3] == 0 { cops[2] } else { cops[3] };
                            continue;
                        }
                    }
                    break;
                }
                OP_SELECT if ops.len() == 5 => {
                    if let Some(cond) = self.eval_const_bool(fn_id, ops[2], 0) {
                        id = if cond { ops[3] } else { ops[4] };
                    } else {
                        break;
                    }
                }
                OP_BITWISE_OR if ops.len() == 4 => {
                    if self.eval_const_u32(fn_id, ops[2], 0) == Some(0) {
                        id = ops[3];
                    } else if self.eval_const_u32(fn_id, ops[3], 0) == Some(0) {
                        id = ops[2];
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        id
    }

    fn walk_shifted_u32(&mut self, fn_id: u32, raw_id: u32, shift_bits: u8) {
        let id = self.unwrap_copy_bitcast(fn_id, raw_id);
        if self.steps >= MAX_WALK_STEPS || !self.visited_shifted32.insert((fn_id, id, shift_bits)) {
            return;
        }
        self.steps += 1;

        if let Some(member_idx) = self.trace_pc_u32_member(fn_id, id) {
            if let Some(&(param, dword)) = self.member_to_const.get(&member_idx) {
                self.shifted_out.push(RootConstShiftedVa {
                    param,
                    dword,
                    shift_bits,
                });
            }
            return;
        }

        let Some(f) = self.module.funcs.get(&fn_id) else {
            return;
        };

        if let Some(&param_idx) = f.param_index.get(&id) {
            if let Some(callers) = self.callers_of.get(&fn_id) {
                for (caller_fn, args) in callers {
                    if let Some(&arg) = args.get(param_idx) {
                        self.walk_shifted_u32(*caller_fn, arg, shift_bits);
                    }
                }
            }
            return;
        }

        let Some(&def) = f.defs.get(&id) else {
            return;
        };
        let ops = def.ops(self.module.words);
        match def.opcode {
            OP_COPY_OBJECT | OP_BITCAST if ops.len() == 3 => {
                self.walk_shifted_u32(fn_id, ops[2], shift_bits);
            }
            OP_SELECT if ops.len() == 5 => {
                self.walk_shifted_u32(fn_id, ops[3], shift_bits);
                self.walk_shifted_u32(fn_id, ops[4], shift_bits);
            }
            OP_PHI if ops.len() >= 4 => {
                let mut i = 2;
                while i + 1 < ops.len() {
                    self.walk_shifted_u32(fn_id, ops[i], shift_bits);
                    i += 2;
                }
            }
            _ => {}
        }
    }

    fn walk_shifted_u64_src(&mut self, fn_id: u32, raw_id: u32, shift_bits: u8) {
        let id = self.unwrap_copy_bitcast(fn_id, raw_id);
        if self.steps >= MAX_WALK_STEPS || !self.visited_shifted64.insert((fn_id, id, shift_bits)) {
            return;
        }
        self.steps += 1;

        let Some(f) = self.module.funcs.get(&fn_id) else {
            return;
        };

        if let Some(&param_idx) = f.param_index.get(&id) {
            if let Some(callers) = self.callers_of.get(&fn_id) {
                for (caller_fn, args) in callers {
                    if let Some(&arg) = args.get(param_idx) {
                        self.walk_shifted_u64_src(*caller_fn, arg, shift_bits);
                    }
                }
            }
            return;
        }

        let Some(&def) = f.defs.get(&id) else {
            return;
        };
        let ops = def.ops(self.module.words);
        match def.opcode {
            OP_COPY_OBJECT | OP_BITCAST if ops.len() == 3 => {
                self.walk_shifted_u64_src(fn_id, ops[2], shift_bits);
            }
            OP_U_CONVERT if ops.len() == 3 && self.module.int64_types.contains_key(&ops[0]) => {
                self.walk_shifted_u32(fn_id, ops[2], shift_bits);
            }
            OP_SELECT if ops.len() == 5 => {
                self.walk_shifted_u64_src(fn_id, ops[3], shift_bits);
                self.walk_shifted_u64_src(fn_id, ops[4], shift_bits);
            }
            OP_PHI if ops.len() >= 4 => {
                let mut i = 2;
                while i + 1 < ops.len() {
                    self.walk_shifted_u64_src(fn_id, ops[i], shift_bits);
                    i += 2;
                }
            }
            _ => {}
        }
    }

    fn walk_va64(&mut self, fn_id: u32, id: u32) {
        if self.steps >= MAX_WALK_STEPS || !self.visited_va64.insert((fn_id, id)) {
            return;
        }
        self.steps += 1;

        let Some(f) = self.module.funcs.get(&fn_id) else {
            return;
        };

        if let Some(&param_idx) = f.param_index.get(&id) {
            if let Some(callers) = self.callers_of.get(&fn_id) {
                for (caller_fn, args) in callers {
                    if let Some(&arg) = args.get(param_idx) {
                        self.walk_va64(*caller_fn, arg);
                    }
                }
            }
            return;
        }

        let Some(&def) = f.defs.get(&id) else {
            return;
        };
        let ops = def.ops(self.module.words);
        match def.opcode {
            OP_COPY_OBJECT | OP_BITCAST if ops.len() == 3 => {
                self.walk_va64(fn_id, ops[2]);
            }
            OP_SELECT if ops.len() == 5 => {
                self.walk_va64(fn_id, ops[3]);
                self.walk_va64(fn_id, ops[4]);
            }
            OP_PHI if ops.len() >= 4 => {
                let mut i = 2;
                while i + 1 < ops.len() {
                    self.walk_va64(fn_id, ops[i]);
                    i += 2;
                }
            }
            OP_COMPOSITE_CONSTRUCT if ops.len() == 4 => {
                self.walk_pair32(fn_id, ops[2], ops[3]);
            }
            OP_VECTOR_SHUFFLE if ops.len() == 6 => {
                if ops[4] == 0 && ops[5] == 1 {
                    self.walk_va64(fn_id, ops[2]);
                } else if ops[4] == 2 && ops[5] == 3 {
                    self.walk_va64(fn_id, ops[3]);
                }
            }
            OP_BITWISE_OR | OP_I_ADD if ops.len() == 4 => {
                let a = ops[2];
                let b = ops[3];
                if let (Some(lo_32), Some(hi_32)) = (
                    self.unwrap_uconvert_from_32(fn_id, a),
                    self.unwrap_shl32_from_32(fn_id, b),
                ) {
                    self.walk_pair32(fn_id, lo_32, hi_32);
                } else if let (Some(lo_32), Some(hi_32)) = (
                    self.unwrap_uconvert_from_32(fn_id, b),
                    self.unwrap_shl32_from_32(fn_id, a),
                ) {
                    self.walk_pair32(fn_id, lo_32, hi_32);
                } else {
                    self.walk_va64(fn_id, a);
                    self.walk_va64(fn_id, b);
                }
            }
            OP_I_SUB if ops.len() == 4 => {
                self.walk_va64(fn_id, ops[2]);
            }
            OP_SHIFT_LEFT_LOGICAL if ops.len() == 4 => {
                if let Some(shift) = self.module.const_int_u64(ops[3])
                    && (1..=24).contains(&shift)
                {
                    self.walk_shifted_u64_src(fn_id, ops[2], shift as u8);
                }
            }
            OP_BITWISE_AND if ops.len() == 4 => {
                self.walk_va64(fn_id, ops[2]);
                self.walk_va64(fn_id, ops[3]);
            }
            OP_LOAD if ops.len() >= 3 => {
                // Single 64-bit (`u64` or `uvec2`) PSB load from a root-descriptor task buffer (`#1060`).
                if (self.module.int64_types.contains_key(&ops[0]) || self.module.is_uvec2(ops[0]))
                    && let Some(addr) = self.trace_psb_ptr_root_desc_addr(fn_id, ops[2])
                {
                    self.record_indirect_va_if_valid(addr);
                }
            }
            // Stop cleanly on all other ops.
            _ => {}
        }
    }

    fn walk_pair32(&mut self, fn_id: u32, raw_lo: u32, raw_hi: u32) {
        let lo = self.unwrap_copy_bitcast(fn_id, raw_lo);
        let hi = self.unwrap_copy_bitcast(fn_id, raw_hi);
        if self.steps >= MAX_WALK_STEPS || !self.visited_pair32.insert((fn_id, lo, hi)) {
            return;
        }
        self.steps += 1;

        let Some(f) = self.module.funcs.get(&fn_id) else {
            return;
        };

        // 1. Direct `PushConstant` `u32` member pair `(lo_member, hi_member)`.
        if let (Some(lo_m), Some(hi_m)) = (
            self.trace_pc_u32_member(fn_id, lo),
            self.trace_pc_u32_member(fn_id, hi),
        ) {
            if let (Some(&(lo_param, lo_dword)), Some(&(hi_param, hi_dword))) = (
                self.member_to_const.get(&lo_m),
                self.member_to_const.get(&hi_m),
            ) {
                self.out.push(RootConstVaPair {
                    lo_param,
                    lo_dword,
                    hi_param,
                    hi_dword,
                });
            }
            return;
        }

        // 1b. Indirect-VA pair loaded from a root-descriptor structured task buffer (`#1060`):
        //     `lo = OpLoad(psb_ptr(base + idx * stride + field_off))`,
        //     `hi = OpLoad(psb_ptr(base + idx * stride + field_off + 4))`.
        if let (Some(lo_addr), Some(hi_addr)) = (
            self.trace_psb_load_root_desc_addr(fn_id, lo),
            self.trace_psb_load_root_desc_addr(fn_id, hi),
        ) {
            if lo_addr.desc_param == hi_addr.desc_param
                && lo_addr.idx_stride == hi_addr.idx_stride
                && lo_addr
                    .const_offset
                    .checked_add(4)
                    .is_some_and(|exp_hi| exp_hi == hi_addr.const_offset)
            {
                self.record_indirect_va_if_valid(lo_addr);
            }
            return;
        }

        // 1c. Single-dword shifted 40-bit root-constant VA unpacked as
        //     `lo = pc_u32 << s`, `hi = pc_u32 >> (32 - s)` with matching `s` in `1..=24` (`#1135`),
        //     including DXIL emulated `v2uint` 64-bit shift wrappers (`OpSelect`/`OpBitwiseOr`
        //     around `OpCompositeExtract(OpCompositeConstruct(pc_u32, 0), 0)`).
        let sh_lo = self.unwrap_emulated_u32(fn_id, lo);
        let sh_hi = self.unwrap_emulated_u32(fn_id, hi);
        if let (Some(ld), Some(hd)) = (f.defs.get(&sh_lo).copied(), f.defs.get(&sh_hi).copied())
            && ld.opcode == OP_SHIFT_LEFT_LOGICAL
            && hd.opcode == OP_SHIFT_RIGHT_LOGICAL
        {
            let lops = ld.ops(self.module.words);
            let hops = hd.ops(self.module.words);
            if lops.len() == 4
                && hops.len() == 4
                && self.module.is_i32_or_u32(lops[0])
                && self.module.is_i32_or_u32(hops[0])
                && let Some(shift) = self.eval_const_u32(fn_id, lops[3], 0)
                && (1..=24).contains(&shift)
                && self.eval_const_u32(fn_id, hops[3], 0) == Some(32 - shift)
            {
                let shift_bits = shift as u8;
                let base_lo = self.unwrap_emulated_u32(fn_id, lops[2]);
                let base_hi = self.unwrap_emulated_u32(fn_id, hops[2]);
                if base_lo == base_hi {
                    self.walk_shifted_u32(fn_id, base_lo, shift_bits);
                    return;
                }
                if let (Some(m_lo), Some(m_hi)) = (
                    self.trace_pc_u32_member(fn_id, base_lo),
                    self.trace_pc_u32_member(fn_id, base_hi),
                ) {
                    if m_lo == m_hi
                        && let Some(&(param, dword)) = self.member_to_const.get(&m_lo)
                    {
                        self.shifted_out.push(RootConstShiftedVa {
                            param,
                            dword,
                            shift_bits,
                        });
                    }
                    return;
                }
            }
        }

        // 2. Interprocedural pair of function parameters `(param_lo, param_hi)`.
        if let (Some(&p_lo), Some(&p_hi)) = (f.param_index.get(&lo), f.param_index.get(&hi)) {
            if let Some(callers) = self.callers_of.get(&fn_id) {
                for (caller_fn, args) in callers {
                    if let (Some(&arg_lo), Some(&arg_hi)) = (args.get(p_lo), args.get(p_hi)) {
                        self.walk_pair32(*caller_fn, arg_lo, arg_hi);
                    }
                }
            }
            return;
        }

        // 3. `u64` split into `(UConvert(u32, x), UConvert(u32, x >> 32))` (FSSM `emit_addr_to_uvec2`).
        if let Some(u64_id) = self.match_u64_split(fn_id, lo, hi) {
            self.walk_va64(fn_id, u64_id);
            return;
        }

        let lo_def = f.defs.get(&lo).copied();
        let hi_def = f.defs.get(&hi).copied();

        // 4. `OpCompositeExtract(v, 0)` + `OpCompositeExtract(v, 1)` from the same `uvec2` `v`.
        if let (Some(ld), Some(hd)) = (lo_def, hi_def)
            && ld.opcode == OP_COMPOSITE_EXTRACT
            && hd.opcode == OP_COMPOSITE_EXTRACT
        {
            let lops = ld.ops(self.module.words);
            let hops = hd.ops(self.module.words);
            if lops.len() == 4 && hops.len() == 4 && lops[3] == 0 && hops[3] == 1 {
                let lv = self.unwrap_copy_bitcast(fn_id, lops[2]);
                let hv = self.unwrap_copy_bitcast(fn_id, hops[2]);
                if lv == hv {
                    self.walk_va64(fn_id, lv);
                    return;
                }
            }
        }

        // 5. 64-bit emulated addition via `OpIAddCarry` + carry add into `hi`.
        if let (Some(ld), Some(hd)) = (lo_def, hi_def)
            && ld.opcode == OP_COMPOSITE_EXTRACT
            && hd.opcode == OP_I_ADD
        {
            let lops = ld.ops(self.module.words);
            let hops = hd.ops(self.module.words);
            if lops.len() == 4
                && lops[3] == 0
                && hops.len() == 4
                && let Some(&addc_def) = f.defs.get(&lops[2])
                && addc_def.opcode == OP_I_ADD_CARRY
            {
                let addc_ops = addc_def.ops(self.module.words);
                let carry_struct = lops[2];
                let is_carry = |cid: u32| -> bool {
                    let cid = self.unwrap_copy_bitcast(fn_id, cid);
                    f.defs.get(&cid).is_some_and(|d| {
                        let dops = d.ops(self.module.words);
                        d.opcode == OP_COMPOSITE_EXTRACT
                            && dops.len() == 4
                            && dops[2] == carry_struct
                            && dops[3] == 1
                    })
                };
                if addc_ops.len() == 4 {
                    let other_hi = if is_carry(hops[3]) {
                        Some(self.unwrap_copy_bitcast(fn_id, hops[2]))
                    } else if is_carry(hops[2]) {
                        Some(self.unwrap_copy_bitcast(fn_id, hops[3]))
                    } else {
                        None
                    };
                    if let Some(other_hi) = other_hi {
                        let a_lo = addc_ops[2];
                        let b_lo = addc_ops[3];
                        if let Some(&hi_sum) = f.defs.get(&other_hi)
                            && hi_sum.opcode == OP_I_ADD
                        {
                            let hs_ops = hi_sum.ops(self.module.words);
                            if hs_ops.len() == 4 {
                                let before = self.out.len()
                                    + self.shifted_out.len()
                                    + self.indirect_out.len();
                                self.walk_pair32(fn_id, a_lo, hs_ops[2]);
                                self.walk_pair32(fn_id, b_lo, hs_ops[3]);
                                if self.out.len() + self.shifted_out.len() + self.indirect_out.len()
                                    == before
                                {
                                    // Fallback when one of the two adds had commuted operand order.
                                    self.walk_pair32(fn_id, a_lo, hs_ops[3]);
                                    self.walk_pair32(fn_id, b_lo, hs_ops[2]);
                                }
                                return;
                            }
                        }
                        // 64-bit + 32-bit carry form (`hi_add = base_hi + carry`).
                        self.walk_binary_lo_with_hi(fn_id, a_lo, b_lo, other_hi);
                        return;
                    }
                }
            }
        }

        // 6. 64-bit emulated subtraction via `OpISubBorrow` + borrow sub from `hi`.
        if let (Some(ld), Some(hd)) = (lo_def, hi_def)
            && ld.opcode == OP_COMPOSITE_EXTRACT
            && hd.opcode == OP_I_SUB
        {
            let lops = ld.ops(self.module.words);
            let hops = hd.ops(self.module.words);
            if lops.len() == 4
                && lops[3] == 0
                && hops.len() == 4
                && let Some(&subb_def) = f.defs.get(&lops[2])
                && subb_def.opcode == OP_I_SUB_BORROW
            {
                let subb_ops = subb_def.ops(self.module.words);
                let borrow_struct = lops[2];
                let borrow_id = self.unwrap_copy_bitcast(fn_id, hops[3]);
                let is_borrow = f.defs.get(&borrow_id).is_some_and(|d| {
                    let dops = d.ops(self.module.words);
                    d.opcode == OP_COMPOSITE_EXTRACT
                        && dops.len() == 4
                        && dops[2] == borrow_struct
                        && dops[3] == 1
                });
                if subb_ops.len() == 4 && is_borrow {
                    let a_lo = subb_ops[2];
                    let other_hi = self.unwrap_copy_bitcast(fn_id, hops[2]);
                    if let Some(&hi_sub) = f.defs.get(&other_hi)
                        && hi_sub.opcode == OP_I_SUB
                    {
                        let hs_ops = hi_sub.ops(self.module.words);
                        if hs_ops.len() == 4 {
                            self.walk_pair32(fn_id, a_lo, hs_ops[2]);
                            return;
                        }
                    }
                    self.walk_pair32(fn_id, a_lo, other_hi);
                    return;
                }
            }
        }

        // 7. Component-wise `OpSelect` / `OpPhi` on `(lo, hi)`.
        if let (Some(ld), Some(hd)) = (lo_def, hi_def) {
            if ld.opcode == OP_SELECT && hd.opcode == OP_SELECT {
                let lops = ld.ops(self.module.words);
                let hops = hd.ops(self.module.words);
                if lops.len() == 5 && hops.len() == 5 && lops[2] == hops[2] {
                    self.walk_pair32(fn_id, lops[3], hops[3]);
                    self.walk_pair32(fn_id, lops[4], hops[4]);
                    return;
                }
            }
            if ld.opcode == OP_PHI && hd.opcode == OP_PHI {
                let lops = ld.ops(self.module.words);
                let hops = hd.ops(self.module.words);
                if lops.len() >= 4 && hops.len() >= 4 {
                    let mut hi_by_block: HashMap<u32, u32> = HashMap::new();
                    let mut j = 2;
                    while j + 1 < hops.len() {
                        hi_by_block.insert(hops[j + 1], hops[j]);
                        j += 2;
                    }
                    let mut matched_any = false;
                    let mut i = 2;
                    while i + 1 < lops.len() {
                        if let Some(&hi_val) = hi_by_block.get(&lops[i + 1]) {
                            self.walk_pair32(fn_id, lops[i], hi_val);
                            matched_any = true;
                        }
                        i += 2;
                    }
                    if matched_any {
                        return;
                    }
                }
            }
        }

        // 8. Low-32-bit-only offset/mask/bitfield/select/phi while `hi` stays invariant.
        if let Some(ld) = lo_def {
            let lops = ld.ops(self.module.words);
            match ld.opcode {
                OP_I_ADD | OP_BITWISE_OR | OP_BITWISE_AND if lops.len() == 4 => {
                    self.walk_binary_lo_with_hi(fn_id, lops[2], lops[3], hi);
                    return;
                }
                OP_I_SUB if lops.len() == 4 => {
                    self.walk_pair32(fn_id, lops[2], hi);
                    return;
                }
                OP_BIT_FIELD_U_EXTRACT | OP_BIT_FIELD_S_EXTRACT if lops.len() == 5 => {
                    self.walk_pair32(fn_id, lops[2], hi);
                    return;
                }
                OP_SELECT if lops.len() == 5 => {
                    self.walk_pair32(fn_id, lops[3], hi);
                    self.walk_pair32(fn_id, lops[4], hi);
                    return;
                }
                OP_PHI if lops.len() >= 4 => {
                    let mut i = 2;
                    while i + 1 < lops.len() {
                        self.walk_pair32(fn_id, lops[i], hi);
                        i += 2;
                    }
                    return;
                }
                _ => {}
            }
        }

        // 9. High-32-bit-only mask/ALU/bitfield/select/phi while `lo` stays invariant
        //    (e.g. `gfx10-spv` masking a 48-bit VA high dword via `hi & 0xFFFF` before `pack_u64`).
        if let Some(hd) = hi_def {
            let hops = hd.ops(self.module.words);
            match hd.opcode {
                OP_I_ADD | OP_BITWISE_OR | OP_BITWISE_AND if hops.len() == 4 => {
                    self.walk_binary_hi_with_lo(fn_id, lo, hops[2], hops[3]);
                }
                OP_I_SUB if hops.len() == 4 => {
                    self.walk_pair32(fn_id, lo, hops[2]);
                }
                OP_BIT_FIELD_U_EXTRACT | OP_BIT_FIELD_S_EXTRACT if hops.len() == 5 => {
                    self.walk_pair32(fn_id, lo, hops[2]);
                }
                OP_SELECT if hops.len() == 5 => {
                    self.walk_pair32(fn_id, lo, hops[3]);
                    self.walk_pair32(fn_id, lo, hops[4]);
                }
                OP_PHI if hops.len() >= 4 => {
                    let mut i = 2;
                    while i + 1 < hops.len() {
                        self.walk_pair32(fn_id, lo, hops[i]);
                        i += 2;
                    }
                }
                _ => {}
            }
        }
    }
}

/// Scan compiled compute SPIR-V `words` against guest `root_params` and return both:
/// - the sorted, deduplicated root-constant `(param_idx, dword_offset)` pairs `(lo, hi)` (`#1058`),
/// - the sorted, deduplicated indirect-VA root-descriptor task buffers (`#1060`),
///
/// whose assembled 64-bit guest VA reaches a verified `F_va(..., is_write != false)` call.
#[must_use]
pub(crate) fn scan_mutating_va_sources(
    words: &[u32],
    root_params: &[RootParamMeta],
) -> MutatingVaScanResult {
    let RootMemberMaps {
        member_to_const,
        member_to_desc,
        guest_member_end,
    } = build_root_member_maps(root_params);
    if member_to_const.is_empty() && member_to_desc.is_empty() {
        return MutatingVaScanResult::default();
    }

    let Some(module) = parse_module(words) else {
        return MutatingVaScanResult::default();
    };
    if module.pc_vars.is_empty() {
        return MutatingVaScanResult::default();
    }

    // 1. BFS from `"main"` (`GLCompute`) to find all reachable functions and reverse call edges.
    let mut reachable: HashSet<u32> = HashSet::new();
    let mut queue: VecDeque<u32> = VecDeque::new();
    let mut callers_of: HashMap<u32, Vec<(u32, Vec<u32>)>> = HashMap::new();

    if module.funcs.contains_key(&module.main_entry_id) {
        reachable.insert(module.main_entry_id);
        queue.push_back(module.main_entry_id);
    }
    while let Some(fn_id) = queue.pop_front() {
        let Some(f) = module.funcs.get(&fn_id) else {
            continue;
        };
        for inst in &f.insts {
            if inst.opcode == OP_FUNCTION_CALL {
                let ops = inst.ops(words);
                if ops.len() >= 3 {
                    let callee_id = ops[2];
                    let args = ops[3..].to_vec();
                    callers_of.entry(callee_id).or_default().push((fn_id, args));
                    if module.funcs.contains_key(&callee_id) && reachable.insert(callee_id) {
                        queue.push_back(callee_id);
                    }
                }
            }
        }
    }

    // 2. Locate verified 3-parameter VA-translate helper functions reachable from `"main"`.
    let va_helpers: HashSet<u32> = reachable
        .iter()
        .copied()
        .filter(|fid| {
            module
                .funcs
                .get(fid)
                .is_some_and(|f| module.is_va_translate_helper(f, guest_member_end))
        })
        .collect();
    if va_helpers.is_empty() {
        return MutatingVaScanResult::default();
    }

    // 3. Walk backward from every reachable mutating call `F_va(va_arg, _size, is_write)`.
    let mut walker = BackwardWalker {
        module: &module,
        member_to_const: &member_to_const,
        member_to_desc: &member_to_desc,
        callers_of: &callers_of,
        visited_va64: HashSet::new(),
        visited_pair32: HashSet::new(),
        visited_shifted32: HashSet::new(),
        visited_shifted64: HashSet::new(),
        steps: 0,
        out: Vec::new(),
        shifted_out: Vec::new(),
        indirect_out: Vec::new(),
    };

    let mut reachable_sorted: Vec<u32> = reachable.into_iter().collect();
    reachable_sorted.sort_unstable();
    for fn_id in reachable_sorted {
        if va_helpers.contains(&fn_id) {
            continue;
        }
        let Some(f) = module.funcs.get(&fn_id) else {
            continue;
        };
        for inst in &f.insts {
            if inst.opcode == OP_FUNCTION_CALL {
                let ops = inst.ops(words);
                if matches!(ops.len(), 6 | 7) && va_helpers.contains(&ops[2]) {
                    let va_arg = ops[3];
                    let is_write_arg = ops[5];
                    if walker.is_definitely_false(fn_id, is_write_arg, 0) {
                        continue;
                    }
                    walker.walk_va64(fn_id, va_arg);
                }
            }
        }
    }

    let mut root_const_va_pairs = walker.out;
    root_const_va_pairs.sort_unstable();
    root_const_va_pairs.dedup();
    let mut root_const_shifted_vas = walker.shifted_out;
    root_const_shifted_vas.sort_unstable();
    root_const_shifted_vas.dedup();
    let mut indirect_va_descs = walker.indirect_out;
    indirect_va_descs.sort_unstable();
    indirect_va_descs.dedup();
    MutatingVaScanResult {
        root_const_va_pairs,
        root_const_shifted_vas,
        indirect_va_descs,
    }
}

/// Scan compiled compute SPIR-V `words` against guest `root_params` and return the sorted,
/// deduplicated list of root-constant `(param_idx, dword_offset)` pairs `(lo, hi)` whose
/// assembled 64-bit guest VA reaches a verified `F_va(..., is_write != false)` call (`#1058`).
#[cfg(test)]
#[must_use]
pub(crate) fn scan_mutating_root_const_va_pairs(
    words: &[u32],
    root_params: &[RootParamMeta],
) -> Vec<RootConstVaPair> {
    scan_mutating_va_sources(words, root_params).root_const_va_pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::descriptor::DescriptorKind;
    use gantry_host_api::pipeline::TableRange;

    const OP_CAPABILITY: u32 = 17;
    const OP_MEMORY_MODEL: u32 = 14;
    const OP_TYPE_VOID: u32 = 19;
    const OP_TYPE_FUNCTION: u32 = 33;
    const OP_LABEL: u32 = 248;
    const OP_RETURN: u32 = 253;
    const OP_RETURN_VALUE: u32 = 254;

    struct SpvAsm {
        next_id: u32,
        words: Vec<u32>,
    }

    impl SpvAsm {
        fn new() -> Self {
            Self {
                next_id: 1,
                words: vec![SPIRV_MAGIC, 0x0001_0500, 0, 0, 0],
            }
        }

        fn id(&mut self) -> u32 {
            let id = self.next_id;
            self.next_id += 1;
            id
        }

        fn emit(&mut self, op: u32, operands: &[u32]) {
            let wc = (operands.len() + 1) as u32;
            self.words.push((wc << 16) | (op & 0xFFFF));
            self.words.extend_from_slice(operands);
        }

        fn emit_entry_main(&mut self, main_fn: u32) {
            // "main\0" packed in 2 little-endian u32 words: 0x6E69_616D, 0x0000_0000
            self.emit(
                OP_ENTRY_POINT,
                &[EXEC_MODEL_GL_COMPUTE, main_fn, 0x6E69_616D, 0],
            );
        }

        fn finish(mut self) -> Vec<u32> {
            self.words[3] = self.next_id;
            self.words
        }
    }

    /// Emit a minimal structurally valid 3-param VA helper `(uvec2, u32, bool) -> { uvec2, bool }`
    /// anchored at `pc_var[va_base_const]` and referencing `p_is_write` + `VA_ENTRY_FLAG_WRITE_PROTECTED`.
    #[allow(clippy::too_many_arguments)]
    fn emit_va_helper_uvec2(
        a: &mut SpvAsm,
        ty_u32: u32,
        ty_bool: u32,
        ty_uvec2: u32,
        ty_va_ret: u32,
        ty_va_fn: u32,
        ptr_pc_u32: u32,
        pc_var: u32,
        c_va_base: u32,
        c_wp_flag: u32,
    ) -> u32 {
        let fn_id = a.id();
        let p_va = a.id();
        let p_size = a.id();
        let p_write = a.id();
        let lbl = a.id();
        let ac = a.id();
        let loaded = a.id();
        let _wp = a.id();
        let ret = a.id();

        a.emit(OP_FUNCTION, &[ty_va_ret, fn_id, 2, ty_va_fn]);
        a.emit(OP_FUNCTION_PARAMETER, &[ty_uvec2, p_va]);
        a.emit(OP_FUNCTION_PARAMETER, &[ty_u32, p_size]);
        a.emit(OP_FUNCTION_PARAMETER, &[ty_bool, p_write]);
        a.emit(OP_LABEL, &[lbl]);
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac, pc_var, c_va_base]);
        a.emit(OP_LOAD, &[ty_u32, loaded, ac]);
        a.emit(OP_BITWISE_AND, &[ty_u32, _wp, loaded, c_wp_flag]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_va_ret, ret, p_va, p_write]);
        a.emit(OP_RETURN_VALUE, &[ret]);
        a.emit(OP_FUNCTION_END, &[]);
        fn_id
    }

    #[test]
    fn dxil_uvec2_add_carry_extracts_only_mutating_and_excludes_read_only() {
        // Root layout: param 0 = Constants(6 dwords):
        //   [0, 1] = mutating target VA (with OpIAddCarry dynamic offset)
        //   [2, 3] = read-only input VA (F_va(..., false)) -> MUST BE EXCLUDED!
        //   [4, 5] = unused adjacent scalar constants -> MUST BE EXCLUDED!
        let root_params = vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 6,
        }];

        let mut a = SpvAsm::new();
        let main_fn = a.id();
        a.emit(OP_CAPABILITY, &[1]);
        a.emit(OP_MEMORY_MODEL, &[0, 1]);
        a.emit_entry_main(main_fn);

        let ty_void = a.id();
        let ty_bool = a.id();
        let ty_u32 = a.id();
        let ty_uvec2 = a.id();
        let ty_carry = a.id();
        let ty_va_ret = a.id();
        let ty_va_fn = a.id();
        let ty_main_fn = a.id();
        let ty_pc_struct = a.id();
        let ptr_pc_struct = a.id();
        let ptr_pc_u32 = a.id();
        let pc_var = a.id();

        a.emit(OP_TYPE_VOID, &[ty_void]);
        a.emit(OP_TYPE_BOOL, &[ty_bool]);
        a.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
        a.emit(OP_TYPE_VECTOR, &[ty_uvec2, ty_u32, 2]);
        a.emit(OP_TYPE_STRUCT, &[ty_carry, ty_u32, ty_u32]);
        a.emit(OP_TYPE_STRUCT, &[ty_va_ret, ty_uvec2, ty_bool]);
        a.emit(
            OP_TYPE_FUNCTION,
            &[ty_va_fn, ty_va_ret, ty_uvec2, ty_u32, ty_bool],
        );
        a.emit(OP_TYPE_FUNCTION, &[ty_main_fn, ty_void]);
        let mut pc_members = vec![ty_pc_struct];
        pc_members.extend(std::iter::repeat_n(ty_u32, 6 + 8));
        a.emit(OP_TYPE_STRUCT, &pc_members);
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_struct, STORAGE_CLASS_PUSH_CONSTANT, ty_pc_struct],
        );
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_u32, STORAGE_CLASS_PUSH_CONSTANT, ty_u32],
        );
        a.emit(
            OP_VARIABLE,
            &[ptr_pc_struct, pc_var, STORAGE_CLASS_PUSH_CONSTANT],
        );

        let c_false = a.id();
        let c_true = a.id();
        let c0 = a.id();
        let c1 = a.id();
        let c2 = a.id();
        let c3 = a.id();
        let c4 = a.id();
        let c6 = a.id();
        let c16 = a.id();
        let c64 = a.id();
        a.emit(OP_CONSTANT_FALSE, &[ty_bool, c_false]);
        a.emit(OP_CONSTANT_TRUE, &[ty_bool, c_true]);
        a.emit(OP_CONSTANT, &[ty_u32, c0, 0]);
        a.emit(OP_CONSTANT, &[ty_u32, c1, 1]);
        a.emit(OP_CONSTANT, &[ty_u32, c2, 2]);
        a.emit(OP_CONSTANT, &[ty_u32, c3, 3]);
        a.emit(OP_CONSTANT, &[ty_u32, c4, 4]);
        a.emit(OP_CONSTANT, &[ty_u32, c6, 6]);
        a.emit(
            OP_CONSTANT,
            &[ty_u32, c16, VA_ENTRY_FLAG_WRITE_PROTECTED as u32],
        );
        a.emit(OP_CONSTANT, &[ty_u32, c64, 64]);

        let va_fn = emit_va_helper_uvec2(
            &mut a, ty_u32, ty_bool, ty_uvec2, ty_va_ret, ty_va_fn, ptr_pc_u32, pc_var, c6, c16,
        );

        // main():
        // - wr_base = uvec2(PC[0], PC[1]) + 64 via OpIAddCarry -> F_va(wr_va, 4, true)
        // - rd_base = uvec2(PC[2], PC[3]) -> F_va(rd_base, 4, false)
        let lbl = a.id();
        let ac0 = a.id();
        let ac1 = a.id();
        let wr_lo = a.id();
        let wr_hi = a.id();
        let wr_base = a.id();
        let ex_lo = a.id();
        let ex_hi = a.id();
        let sum = a.id();
        let new_lo = a.id();
        let carry = a.id();
        let new_hi = a.id();
        let wr_va = a.id();
        let wr_call = a.id();

        let ac2 = a.id();
        let ac3 = a.id();
        let rd_lo = a.id();
        let rd_hi = a.id();
        let rd_va = a.id();
        let rd_call = a.id();

        a.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_main_fn]);
        a.emit(OP_LABEL, &[lbl]);
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac0, pc_var, c0]);
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac1, pc_var, c1]);
        a.emit(OP_LOAD, &[ty_u32, wr_lo, ac0]);
        a.emit(OP_LOAD, &[ty_u32, wr_hi, ac1]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, wr_base, wr_lo, wr_hi]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, ex_lo, wr_base, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, ex_hi, wr_base, 1]);
        a.emit(OP_I_ADD_CARRY, &[ty_carry, sum, ex_lo, c64]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, new_lo, sum, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, carry, sum, 1]);
        a.emit(OP_I_ADD, &[ty_u32, new_hi, ex_hi, carry]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, wr_va, new_lo, new_hi]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, wr_call, va_fn, wr_va, c4, c_true],
        );

        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac2, pc_var, c2]);
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac3, pc_var, c3]);
        a.emit(OP_LOAD, &[ty_u32, rd_lo, ac2]);
        a.emit(OP_LOAD, &[ty_u32, rd_hi, ac3]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, rd_va, rd_lo, rd_hi]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, rd_call, va_fn, rd_va, c4, c_false],
        );

        a.emit(OP_RETURN, &[]);
        a.emit(OP_FUNCTION_END, &[]);

        let words = a.finish();
        let pairs = scan_mutating_root_const_va_pairs(&words, &root_params);
        assert_eq!(
            pairs,
            vec![RootConstVaPair {
                lo_param: 0,
                lo_dword: 0,
                hi_param: 0,
                hi_dword: 1,
            }]
        );
    }

    #[test]
    fn fssm_u64_both_operand_orders_and_interprocedural_cloned_helper() {
        // Param 0 = Constants(6 dwords):
        //   [0, 1] -> lo | (hi << 32) passed into cloned `guarded_store_va(addr: u64)` -> F_va(..., true)
        //   [2, 3] -> (hi << 32) | lo + 128 split directly in main -> F_va(..., true)
        //   [4, 5] -> lo | (hi << 32) passed to read-only F_va(..., false) -> EXCLUDED!
        let root_params = vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 6,
        }];

        let mut a = SpvAsm::new();
        let main_fn = a.id();
        let store_helper_fn = a.id();
        a.emit(OP_CAPABILITY, &[1]);
        a.emit(OP_MEMORY_MODEL, &[0, 1]);
        a.emit_entry_main(main_fn);

        let ty_void = a.id();
        let ty_bool = a.id();
        let ty_u32 = a.id();
        let ty_u64 = a.id();
        let ty_uvec2 = a.id();
        let ty_va_ret = a.id();
        let ty_va_fn = a.id();
        let ty_store_fn = a.id();
        let ty_main_fn = a.id();
        let ty_pc_struct = a.id();
        let ptr_pc_struct = a.id();
        let ptr_pc_u32 = a.id();
        let pc_var = a.id();

        a.emit(OP_TYPE_VOID, &[ty_void]);
        a.emit(OP_TYPE_BOOL, &[ty_bool]);
        a.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
        a.emit(OP_TYPE_INT, &[ty_u64, 64, 0]);
        a.emit(OP_TYPE_VECTOR, &[ty_uvec2, ty_u32, 2]);
        a.emit(OP_TYPE_STRUCT, &[ty_va_ret, ty_uvec2, ty_bool]);
        a.emit(
            OP_TYPE_FUNCTION,
            &[ty_va_fn, ty_va_ret, ty_uvec2, ty_u32, ty_bool],
        );
        a.emit(OP_TYPE_FUNCTION, &[ty_store_fn, ty_void, ty_u64]);
        a.emit(OP_TYPE_FUNCTION, &[ty_main_fn, ty_void]);
        let mut pc_members = vec![ty_pc_struct];
        pc_members.extend(std::iter::repeat_n(ty_u32, 6 + 8));
        a.emit(OP_TYPE_STRUCT, &pc_members);
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_struct, STORAGE_CLASS_PUSH_CONSTANT, ty_pc_struct],
        );
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_u32, STORAGE_CLASS_PUSH_CONSTANT, ty_u32],
        );
        a.emit(
            OP_VARIABLE,
            &[ptr_pc_struct, pc_var, STORAGE_CLASS_PUSH_CONSTANT],
        );

        let c_false = a.id();
        let c_true = a.id();
        let c0 = a.id();
        let c1 = a.id();
        let c2 = a.id();
        let c3 = a.id();
        let c4 = a.id();
        let c5 = a.id();
        let c6 = a.id();
        let c16 = a.id();
        let c32_u64 = a.id();
        let c128_u64 = a.id();
        a.emit(OP_CONSTANT_FALSE, &[ty_bool, c_false]);
        a.emit(OP_CONSTANT_TRUE, &[ty_bool, c_true]);
        a.emit(OP_CONSTANT, &[ty_u32, c0, 0]);
        a.emit(OP_CONSTANT, &[ty_u32, c1, 1]);
        a.emit(OP_CONSTANT, &[ty_u32, c2, 2]);
        a.emit(OP_CONSTANT, &[ty_u32, c3, 3]);
        a.emit(OP_CONSTANT, &[ty_u32, c4, 4]);
        a.emit(OP_CONSTANT, &[ty_u32, c5, 5]);
        a.emit(OP_CONSTANT, &[ty_u32, c6, 6]);
        a.emit(
            OP_CONSTANT,
            &[ty_u32, c16, VA_ENTRY_FLAG_WRITE_PROTECTED as u32],
        );
        a.emit(OP_CONSTANT, &[ty_u64, c32_u64, 32, 0]);
        a.emit(OP_CONSTANT, &[ty_u64, c128_u64, 128, 0]);

        let va_fn = emit_va_helper_uvec2(
            &mut a, ty_u32, ty_bool, ty_uvec2, ty_va_ret, ty_va_fn, ptr_pc_u32, pc_var, c6, c16,
        );

        // Cloned helper `guarded_store_va(addr: u64)` splits `addr` via `emit_addr_to_uvec2` -> F_va(..., true).
        {
            let p_addr = a.id();
            let lbl = a.id();
            let lo = a.id();
            let hi64 = a.id();
            let hi = a.id();
            let v2 = a.id();
            let call_res = a.id();
            a.emit(OP_FUNCTION, &[ty_void, store_helper_fn, 0, ty_store_fn]);
            a.emit(OP_FUNCTION_PARAMETER, &[ty_u64, p_addr]);
            a.emit(OP_LABEL, &[lbl]);
            a.emit(OP_U_CONVERT, &[ty_u32, lo, p_addr]);
            a.emit(OP_SHIFT_RIGHT_LOGICAL, &[ty_u64, hi64, p_addr, c32_u64]);
            a.emit(OP_U_CONVERT, &[ty_u32, hi, hi64]);
            a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, v2, lo, hi]);
            a.emit(
                OP_FUNCTION_CALL,
                &[ty_va_ret, call_res, va_fn, v2, c4, c_true],
            );
            a.emit(OP_RETURN, &[]);
            a.emit(OP_FUNCTION_END, &[]);
        }

        // main():
        let lbl = a.id();
        a.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_main_fn]);
        a.emit(OP_LABEL, &[lbl]);

        // Pair A: PC[0], PC[1] -> lo | (hi << 32) -> store_helper_fn(va_a)
        let ac0 = a.id();
        let ac1 = a.id();
        let l0 = a.id();
        let l1 = a.id();
        let u0 = a.id();
        let u1 = a.id();
        let sh1 = a.id();
        let va_a = a.id();
        let call_a = a.id();
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac0, pc_var, c0]);
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac1, pc_var, c1]);
        a.emit(OP_LOAD, &[ty_u32, l0, ac0]);
        a.emit(OP_LOAD, &[ty_u32, l1, ac1]);
        a.emit(OP_U_CONVERT, &[ty_u64, u0, l0]);
        a.emit(OP_U_CONVERT, &[ty_u64, u1, l1]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, sh1, u1, c32_u64]);
        a.emit(OP_BITWISE_OR, &[ty_u64, va_a, u0, sh1]);
        a.emit(OP_FUNCTION_CALL, &[ty_void, call_a, store_helper_fn, va_a]);

        // Pair B: PC[2], PC[3] -> ((hi << 32) | lo) + 128 -> split -> F_va(..., true)
        let ac2 = a.id();
        let ac3 = a.id();
        let l2 = a.id();
        let l3 = a.id();
        let u2 = a.id();
        let u3 = a.id();
        let sh3 = a.id();
        let va_b = a.id();
        let va_b_off = a.id();
        let b_lo = a.id();
        let b_hi64 = a.id();
        let b_hi = a.id();
        let b_v2 = a.id();
        let call_b = a.id();
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac2, pc_var, c2]);
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac3, pc_var, c3]);
        a.emit(OP_LOAD, &[ty_u32, l2, ac2]);
        a.emit(OP_LOAD, &[ty_u32, l3, ac3]);
        a.emit(OP_U_CONVERT, &[ty_u64, u2, l2]);
        a.emit(OP_U_CONVERT, &[ty_u64, u3, l3]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, sh3, u3, c32_u64]);
        a.emit(OP_BITWISE_OR, &[ty_u64, va_b, sh3, u2]); // reversed operand order!
        a.emit(OP_I_ADD, &[ty_u64, va_b_off, va_b, c128_u64]);
        a.emit(OP_U_CONVERT, &[ty_u32, b_lo, va_b_off]);
        a.emit(OP_SHIFT_RIGHT_LOGICAL, &[ty_u64, b_hi64, va_b_off, c32_u64]);
        a.emit(OP_U_CONVERT, &[ty_u32, b_hi, b_hi64]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, b_v2, b_lo, b_hi]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call_b, va_fn, b_v2, c4, c_true],
        );

        // Pair C (read-only): PC[4], PC[5] -> lo | (hi << 32) -> split -> F_va(..., false)
        let ac4 = a.id();
        let ac5 = a.id();
        let l4 = a.id();
        let l5 = a.id();
        let u4 = a.id();
        let u5 = a.id();
        let sh5 = a.id();
        let va_c = a.id();
        let c_lo = a.id();
        let c_hi64 = a.id();
        let c_hi = a.id();
        let c_v2 = a.id();
        let call_c = a.id();
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac4, pc_var, c4]);
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac5, pc_var, c5]);
        a.emit(OP_LOAD, &[ty_u32, l4, ac4]);
        a.emit(OP_LOAD, &[ty_u32, l5, ac5]);
        a.emit(OP_U_CONVERT, &[ty_u64, u4, l4]);
        a.emit(OP_U_CONVERT, &[ty_u64, u5, l5]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, sh5, u5, c32_u64]);
        a.emit(OP_BITWISE_OR, &[ty_u64, va_c, u4, sh5]);
        a.emit(OP_U_CONVERT, &[ty_u32, c_lo, va_c]);
        a.emit(OP_SHIFT_RIGHT_LOGICAL, &[ty_u64, c_hi64, va_c, c32_u64]);
        a.emit(OP_U_CONVERT, &[ty_u32, c_hi, c_hi64]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, c_v2, c_lo, c_hi]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call_c, va_fn, c_v2, c4, c_false],
        );

        a.emit(OP_RETURN, &[]);
        a.emit(OP_FUNCTION_END, &[]);

        let words = a.finish();
        let pairs = scan_mutating_root_const_va_pairs(&words, &root_params);
        assert_eq!(
            pairs,
            vec![
                RootConstVaPair {
                    lo_param: 0,
                    lo_dword: 0,
                    hi_param: 0,
                    hi_dword: 1,
                },
                RootConstVaPair {
                    lo_param: 0,
                    lo_dword: 2,
                    hi_param: 0,
                    hi_dword: 3,
                },
            ]
        );
    }

    #[test]
    fn indirect_non_pc_load_returns_empty() {
        // Root constant PC[0..2] holds a read-only pointer table VA; main loads the write VA
        // indirectly from a PhysicalStorageBuffer (non-PC OpLoad) and passes that to F_va(..., true).
        // The scanner MUST stop cleanly on the non-PC load and return empty.
        let root_params = vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        }];

        let mut a = SpvAsm::new();
        let main_fn = a.id();
        a.emit(OP_CAPABILITY, &[1]);
        a.emit(OP_MEMORY_MODEL, &[0, 1]);
        a.emit_entry_main(main_fn);

        let ty_void = a.id();
        let ty_bool = a.id();
        let ty_u32 = a.id();
        let ty_uvec2 = a.id();
        let ty_va_ret = a.id();
        let ty_va_fn = a.id();
        let ty_main_fn = a.id();
        let ty_pc_struct = a.id();
        let ptr_pc_struct = a.id();
        let ptr_pc_u32 = a.id();
        let ptr_psb_uvec2 = a.id();
        let pc_var = a.id();

        a.emit(OP_TYPE_VOID, &[ty_void]);
        a.emit(OP_TYPE_BOOL, &[ty_bool]);
        a.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
        a.emit(OP_TYPE_VECTOR, &[ty_uvec2, ty_u32, 2]);
        a.emit(OP_TYPE_STRUCT, &[ty_va_ret, ty_uvec2, ty_bool]);
        a.emit(
            OP_TYPE_FUNCTION,
            &[ty_va_fn, ty_va_ret, ty_uvec2, ty_u32, ty_bool],
        );
        a.emit(OP_TYPE_FUNCTION, &[ty_main_fn, ty_void]);
        let mut pc_members = vec![ty_pc_struct];
        pc_members.extend(std::iter::repeat_n(ty_u32, 2 + 8));
        a.emit(OP_TYPE_STRUCT, &pc_members);
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_struct, STORAGE_CLASS_PUSH_CONSTANT, ty_pc_struct],
        );
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_u32, STORAGE_CLASS_PUSH_CONSTANT, ty_u32],
        );
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_psb_uvec2, STORAGE_CLASS_PSB, ty_uvec2],
        );
        a.emit(
            OP_VARIABLE,
            &[ptr_pc_struct, pc_var, STORAGE_CLASS_PUSH_CONSTANT],
        );

        let c_false = a.id();
        let c_true = a.id();
        let c0 = a.id();
        let c1 = a.id();
        let c2 = a.id();
        let c8 = a.id();
        let c16 = a.id();
        a.emit(OP_CONSTANT_FALSE, &[ty_bool, c_false]);
        a.emit(OP_CONSTANT_TRUE, &[ty_bool, c_true]);
        a.emit(OP_CONSTANT, &[ty_u32, c0, 0]);
        a.emit(OP_CONSTANT, &[ty_u32, c1, 1]);
        a.emit(OP_CONSTANT, &[ty_u32, c2, 2]);
        a.emit(OP_CONSTANT, &[ty_u32, c8, 8]);
        a.emit(
            OP_CONSTANT,
            &[ty_u32, c16, VA_ENTRY_FLAG_WRITE_PROTECTED as u32],
        );

        let va_fn = emit_va_helper_uvec2(
            &mut a, ty_u32, ty_bool, ty_uvec2, ty_va_ret, ty_va_fn, ptr_pc_u32, pc_var, c2, c16,
        );

        let lbl = a.id();
        let ac0 = a.id();
        let ac1 = a.id();
        let tbl_lo = a.id();
        let tbl_hi = a.id();
        let tbl_va = a.id();
        let tbl_call = a.id();
        let tbl_bda = a.id();
        let tbl_ptr = a.id();
        let ind_va = a.id();
        let ind_lo = a.id();
        let ind_hi = a.id();
        let ind_re = a.id();
        let wr_call = a.id();

        a.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_main_fn]);
        a.emit(OP_LABEL, &[lbl]);
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac0, pc_var, c0]);
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac1, pc_var, c1]);
        a.emit(OP_LOAD, &[ty_u32, tbl_lo, ac0]);
        a.emit(OP_LOAD, &[ty_u32, tbl_hi, ac1]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, tbl_va, tbl_lo, tbl_hi]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, tbl_call, va_fn, tbl_va, c8, c_false],
        );
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_uvec2, tbl_bda, tbl_call, 0]);
        a.emit(OP_BITCAST, &[ptr_psb_uvec2, tbl_ptr, tbl_bda]);
        a.emit(OP_LOAD, &[ty_uvec2, ind_va, tbl_ptr]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, ind_lo, ind_va, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, ind_hi, ind_va, 1]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, ind_re, ind_lo, ind_hi]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, wr_call, va_fn, ind_re, c8, c_true],
        );
        a.emit(OP_RETURN, &[]);
        a.emit(OP_FUNCTION_END, &[]);

        let words = a.finish();
        assert!(scan_mutating_root_const_va_pairs(&words, &root_params).is_empty());
    }

    #[test]
    fn cross_param_and_table_coalescing_member_alignment() {
        // Root layout:
        //   param 0: Cbv (1 member: 0)
        //   param 1: Table with 3 non-sampler ranges (Srv, Srv, Uav) -> coalesced into 1 host range! (1 member: 1)
        //   param 2: Srv (1 member: 2)
        //   param 3: Constants(2 dwords -> members 3, 4)
        //   param 4: Uav (1 member: 5)
        //   param 5: Constants(2 dwords -> members 6, 7)
        //   guest_member_end = 8; VA table members = 8..16
        // Cross-param pair: lo = (param 3, dword 1) [member 4], hi = (param 5, dword 0) [member 6]!
        let root_params = vec![
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![
                    TableRange::new(DescriptorKind::ShaderResourceView, 4),
                    TableRange::new(DescriptorKind::ShaderResourceView, 2),
                    TableRange::new(DescriptorKind::UnorderedAccessView, 2),
                ],
            },
            RootParamMeta::Srv {
                shader_register: 10,
                register_space: 0,
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            RootParamMeta::Uav {
                shader_register: 10,
                register_space: 0,
            },
            RootParamMeta::Constants {
                shader_register: 1,
                register_space: 0,
                dword_count: 2,
            },
        ];

        let RootMemberMaps {
            member_to_const: map,
            member_to_desc: desc_map,
            guest_member_end: guest_end,
        } = build_root_member_maps(&root_params);
        assert_eq!(guest_end, 8);
        assert_eq!(map.get(&3), Some(&(3, 0)));
        assert_eq!(map.get(&4), Some(&(3, 1)));
        assert_eq!(map.get(&6), Some(&(5, 0)));
        assert_eq!(map.get(&7), Some(&(5, 1)));
        assert_eq!(desc_map.get(&0), Some(&0));
        assert_eq!(desc_map.get(&5), Some(&4));
        assert!(!map.contains_key(&0));
        assert!(!map.contains_key(&1));
        assert!(!map.contains_key(&5));

        let mut a = SpvAsm::new();
        let main_fn = a.id();
        a.emit(OP_CAPABILITY, &[1]);
        a.emit(OP_MEMORY_MODEL, &[0, 1]);
        a.emit_entry_main(main_fn);

        let ty_void = a.id();
        let ty_bool = a.id();
        let ty_u32 = a.id();
        let ty_uvec2 = a.id();
        let ty_uvec4 = a.id();
        let ty_va_ret = a.id();
        let ty_va_fn = a.id();
        let ty_main_fn = a.id();
        let ty_pc_struct = a.id();
        let ptr_pc_struct = a.id();
        let ptr_pc_u32 = a.id();
        let pc_var = a.id();

        a.emit(OP_TYPE_VOID, &[ty_void]);
        a.emit(OP_TYPE_BOOL, &[ty_bool]);
        a.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
        a.emit(OP_TYPE_VECTOR, &[ty_uvec2, ty_u32, 2]);
        a.emit(OP_TYPE_VECTOR, &[ty_uvec4, ty_u32, 4]);
        a.emit(OP_TYPE_STRUCT, &[ty_va_ret, ty_uvec2, ty_bool]);
        a.emit(
            OP_TYPE_FUNCTION,
            &[ty_va_fn, ty_va_ret, ty_uvec2, ty_u32, ty_bool],
        );
        a.emit(OP_TYPE_FUNCTION, &[ty_main_fn, ty_void]);
        let mut pc_members = vec![
            ty_pc_struct,
            ty_uvec4, // 0: Cbv
            ty_uvec2, // 1: Table coalesced single host range
            ty_uvec4, // 2: Srv
            ty_u32,   // 3: param 3 dword 0
            ty_u32,   // 4: param 3 dword 1
            ty_uvec4, // 5: Uav
            ty_u32,   // 6: param 5 dword 0
            ty_u32,   // 7: param 5 dword 1
        ];
        pc_members.extend(std::iter::repeat_n(ty_u32, 8)); // 8..16: VA table
        a.emit(OP_TYPE_STRUCT, &pc_members);
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_struct, STORAGE_CLASS_PUSH_CONSTANT, ty_pc_struct],
        );
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_u32, STORAGE_CLASS_PUSH_CONSTANT, ty_u32],
        );
        a.emit(
            OP_VARIABLE,
            &[ptr_pc_struct, pc_var, STORAGE_CLASS_PUSH_CONSTANT],
        );

        let c_true = a.id();
        let c4 = a.id();
        let c6 = a.id();
        let c8 = a.id();
        let c16 = a.id();
        a.emit(OP_CONSTANT_TRUE, &[ty_bool, c_true]);
        a.emit(OP_CONSTANT, &[ty_u32, c4, 4]);
        a.emit(OP_CONSTANT, &[ty_u32, c6, 6]);
        a.emit(OP_CONSTANT, &[ty_u32, c8, 8]);
        a.emit(
            OP_CONSTANT,
            &[ty_u32, c16, VA_ENTRY_FLAG_WRITE_PROTECTED as u32],
        );

        let va_fn = emit_va_helper_uvec2(
            &mut a, ty_u32, ty_bool, ty_uvec2, ty_va_ret, ty_va_fn, ptr_pc_u32, pc_var, c8, c16,
        );

        let lbl = a.id();
        let ac4 = a.id();
        let ac6 = a.id();
        let lo = a.id();
        let hi = a.id();
        let va = a.id();
        let call_res = a.id();
        a.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_main_fn]);
        a.emit(OP_LABEL, &[lbl]);
        a.emit(OP_IN_BOUNDS_ACCESS_CHAIN, &[ptr_pc_u32, ac4, pc_var, c4]);
        a.emit(OP_IN_BOUNDS_ACCESS_CHAIN, &[ptr_pc_u32, ac6, pc_var, c6]);
        a.emit(OP_LOAD, &[ty_u32, lo, ac4]);
        a.emit(OP_LOAD, &[ty_u32, hi, ac6]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, va, lo, hi]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call_res, va_fn, va, c4, c_true],
        );
        a.emit(OP_RETURN, &[]);
        a.emit(OP_FUNCTION_END, &[]);

        let words = a.finish();
        assert_eq!(
            scan_mutating_root_const_va_pairs(&words, &root_params),
            vec![RootConstVaPair {
                lo_param: 3,
                lo_dword: 1,
                hi_param: 5,
                hi_dword: 0,
            }]
        );
    }

    #[test]
    fn dynamic_is_write_included_and_copy_false_excluded_and_sub_borrow_and_select() {
        // Param 0 = Constants(8 dwords):
        //   [0, 1] = wr VA via OpISubBorrow -> F_va(..., dynamic_is_write) -> INCLUDED (conservative!)
        //   [2, 3] = wr VA selected via OpSelect(cond, pair_a, pair_b) -> INCLUDED!
        //   [4, 5] = rd VA -> F_va(..., OpCopyObject(OpConstantFalse)) -> EXCLUDED!
        //   [6, 7] = scalar offset PC[6] added to PC[0] via OpIAddCarry -> (6, 1) MUST NOT be emitted!
        let root_params = vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        }];

        let mut a = SpvAsm::new();
        let main_fn = a.id();
        a.emit(OP_CAPABILITY, &[1]);
        a.emit(OP_MEMORY_MODEL, &[0, 1]);
        a.emit_entry_main(main_fn);

        let ty_void = a.id();
        let ty_bool = a.id();
        let ty_u32 = a.id();
        let ty_uvec2 = a.id();
        let ty_carry = a.id();
        let ty_va_ret = a.id();
        let ty_va_fn = a.id();
        let ty_main_fn = a.id();
        let ty_pc_struct = a.id();
        let ptr_pc_struct = a.id();
        let ptr_pc_u32 = a.id();
        let pc_var = a.id();

        a.emit(OP_TYPE_VOID, &[ty_void]);
        a.emit(OP_TYPE_BOOL, &[ty_bool]);
        a.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
        a.emit(OP_TYPE_VECTOR, &[ty_uvec2, ty_u32, 2]);
        a.emit(OP_TYPE_STRUCT, &[ty_carry, ty_u32, ty_u32]);
        a.emit(OP_TYPE_STRUCT, &[ty_va_ret, ty_uvec2, ty_bool]);
        a.emit(
            OP_TYPE_FUNCTION,
            &[ty_va_fn, ty_va_ret, ty_uvec2, ty_u32, ty_bool],
        );
        a.emit(OP_TYPE_FUNCTION, &[ty_main_fn, ty_void]);
        let mut pc_members = vec![ty_pc_struct];
        pc_members.extend(std::iter::repeat_n(ty_u32, 8 + 8));
        a.emit(OP_TYPE_STRUCT, &pc_members);
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_struct, STORAGE_CLASS_PUSH_CONSTANT, ty_pc_struct],
        );
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_u32, STORAGE_CLASS_PUSH_CONSTANT, ty_u32],
        );
        a.emit(
            OP_VARIABLE,
            &[ptr_pc_struct, pc_var, STORAGE_CLASS_PUSH_CONSTANT],
        );

        let c_false = a.id();
        let c_true = a.id();
        let c0 = a.id();
        let c1 = a.id();
        let c2 = a.id();
        let c3 = a.id();
        let c4 = a.id();
        let c5 = a.id();
        let c6 = a.id();
        let c8 = a.id();
        let c16 = a.id();
        a.emit(OP_CONSTANT_FALSE, &[ty_bool, c_false]);
        a.emit(OP_CONSTANT_TRUE, &[ty_bool, c_true]);
        a.emit(OP_CONSTANT, &[ty_u32, c0, 0]);
        a.emit(OP_CONSTANT, &[ty_u32, c1, 1]);
        a.emit(OP_CONSTANT, &[ty_u32, c2, 2]);
        a.emit(OP_CONSTANT, &[ty_u32, c3, 3]);
        a.emit(OP_CONSTANT, &[ty_u32, c4, 4]);
        a.emit(OP_CONSTANT, &[ty_u32, c5, 5]);
        a.emit(OP_CONSTANT, &[ty_u32, c6, 6]);
        a.emit(OP_CONSTANT, &[ty_u32, c8, 8]);
        a.emit(
            OP_CONSTANT,
            &[ty_u32, c16, VA_ENTRY_FLAG_WRITE_PROTECTED as u32],
        );

        let va_fn = emit_va_helper_uvec2(
            &mut a, ty_u32, ty_bool, ty_uvec2, ty_va_ret, ty_va_fn, ptr_pc_u32, pc_var, c8, c16,
        );

        let lbl = a.id();
        a.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_main_fn]);
        a.emit(OP_LABEL, &[lbl]);

        // Load PC[0], PC[1], PC[2], PC[3], PC[4], PC[5], PC[6]
        let mut pcs = [0u32; 7];
        for (idx, c_idx) in [c0, c1, c2, c3, c4, c5, c6].into_iter().enumerate() {
            let ac = a.id();
            let val = a.id();
            a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac, pc_var, c_idx]);
            a.emit(OP_LOAD, &[ty_u32, val, ac]);
            pcs[idx] = val;
        }

        // Dynamic bool via OpSelect(c_true, c_true, c_false) (non-constant SSA id)
        let dyn_write = a.id();
        a.emit(OP_SELECT, &[ty_bool, dyn_write, c_true, c_true, c_false]);

        // (PC[0], PC[1]) + PC[6] (root-constant offset) via OpIAddCarry, then - 16 via OpISubBorrow
        let addc = a.id();
        let add_lo = a.id();
        let carry = a.id();
        let add_hi = a.id();
        let subb = a.id();
        let sub_lo = a.id();
        let borrow = a.id();
        let sub_hi = a.id();
        let va01 = a.id();
        a.emit(OP_I_ADD_CARRY, &[ty_carry, addc, pcs[0], pcs[6]]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, add_lo, addc, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, carry, addc, 1]);
        a.emit(OP_I_ADD, &[ty_u32, add_hi, pcs[1], carry]);
        a.emit(OP_I_SUB_BORROW, &[ty_carry, subb, add_lo, c16]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, sub_lo, subb, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, borrow, subb, 1]);
        a.emit(OP_I_SUB, &[ty_u32, sub_hi, add_hi, borrow]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, va01, sub_lo, sub_hi]);

        // va23 = uvec2(PC[2], PC[3]), selected with va01 -> F_va(sel_va, 4, dyn_write)
        let va23 = a.id();
        let sel_va = a.id();
        let wr_call = a.id();
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, va23, pcs[2], pcs[3]]);
        a.emit(OP_SELECT, &[ty_uvec2, sel_va, dyn_write, va01, va23]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, wr_call, va_fn, sel_va, c4, dyn_write],
        );

        // Read-only PC[4, 5] with OpCopyObject(OpConstantFalse) -> MUST BE EXCLUDED
        let false_copy = a.id();
        let va45 = a.id();
        let rd_call = a.id();
        a.emit(OP_COPY_OBJECT, &[ty_bool, false_copy, c_false]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, va45, pcs[4], pcs[5]]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, rd_call, va_fn, va45, c4, false_copy],
        );

        a.emit(OP_RETURN, &[]);
        a.emit(OP_FUNCTION_END, &[]);

        let words = a.finish();
        assert_eq!(
            scan_mutating_root_const_va_pairs(&words, &root_params),
            vec![
                RootConstVaPair {
                    lo_param: 0,
                    lo_dword: 0,
                    hi_param: 0,
                    hi_dword: 1,
                },
                RootConstVaPair {
                    lo_param: 0,
                    lo_dword: 2,
                    hi_param: 0,
                    hi_dword: 3,
                },
            ]
        );
    }

    #[test]
    fn fssm_hi_dword_masked_0xffff_and_lo_pc_offset_disambiguated() {
        // Param 0 = Constants(6 dwords):
        //   [0, 1] -> FSSM pack_u64 with `lo = PC[0] + PC[4]` (PC[4] is a byte offset!) and
        //             `hi = PC[1] & 0xFFFF` (48-bit VA mask emitted by gfx10-spv) -> MUST extract
        //             ONLY `(0, 0) / (0, 1)` and NEVER spurious `(0, 4) / (0, 1)`!
        //   [2, 3] -> DXIL uvec2 with `hi = OpBitFieldUExtract(PC[3], 0, 16)` -> MUST extract
        //             `(0, 2) / (0, 3)`!
        //   [4, 5] -> scalar offset PC[4] & unused PC[5] -> MUST NOT be extracted!
        let root_params = vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 6,
        }];

        let mut a = SpvAsm::new();
        let main_fn = a.id();
        a.emit(OP_CAPABILITY, &[1]);
        a.emit(OP_MEMORY_MODEL, &[0, 1]);
        a.emit_entry_main(main_fn);

        let ty_void = a.id();
        let ty_bool = a.id();
        let ty_u32 = a.id();
        let ty_u64 = a.id();
        let ty_uvec2 = a.id();
        let ty_va_ret = a.id();
        let ty_va_fn = a.id();
        let ty_main_fn = a.id();
        let ty_pc_struct = a.id();
        let ptr_pc_struct = a.id();
        let ptr_pc_u32 = a.id();
        let pc_var = a.id();

        a.emit(OP_TYPE_VOID, &[ty_void]);
        a.emit(OP_TYPE_BOOL, &[ty_bool]);
        a.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
        a.emit(OP_TYPE_INT, &[ty_u64, 64, 0]);
        a.emit(OP_TYPE_VECTOR, &[ty_uvec2, ty_u32, 2]);
        a.emit(OP_TYPE_STRUCT, &[ty_va_ret, ty_uvec2, ty_bool]);
        a.emit(
            OP_TYPE_FUNCTION,
            &[ty_va_fn, ty_va_ret, ty_uvec2, ty_u32, ty_bool],
        );
        a.emit(OP_TYPE_FUNCTION, &[ty_main_fn, ty_void]);
        let mut pc_members = vec![ty_pc_struct];
        pc_members.extend(std::iter::repeat_n(ty_u32, 6 + 8));
        a.emit(OP_TYPE_STRUCT, &pc_members);
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_struct, STORAGE_CLASS_PUSH_CONSTANT, ty_pc_struct],
        );
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_u32, STORAGE_CLASS_PUSH_CONSTANT, ty_u32],
        );
        a.emit(
            OP_VARIABLE,
            &[ptr_pc_struct, pc_var, STORAGE_CLASS_PUSH_CONSTANT],
        );

        let c_true = a.id();
        let c0 = a.id();
        let c1 = a.id();
        let c2 = a.id();
        let c3 = a.id();
        let c4 = a.id();
        let c6 = a.id();
        let c16 = a.id();
        let c_0xffff = a.id();
        let c32_u64 = a.id();
        a.emit(OP_CONSTANT_TRUE, &[ty_bool, c_true]);
        a.emit(OP_CONSTANT, &[ty_u32, c0, 0]);
        a.emit(OP_CONSTANT, &[ty_u32, c1, 1]);
        a.emit(OP_CONSTANT, &[ty_u32, c2, 2]);
        a.emit(OP_CONSTANT, &[ty_u32, c3, 3]);
        a.emit(OP_CONSTANT, &[ty_u32, c4, 4]);
        a.emit(OP_CONSTANT, &[ty_u32, c6, 6]);
        a.emit(
            OP_CONSTANT,
            &[ty_u32, c16, VA_ENTRY_FLAG_WRITE_PROTECTED as u32],
        );
        a.emit(OP_CONSTANT, &[ty_u32, c_0xffff, 0xFFFF]);
        a.emit(OP_CONSTANT, &[ty_u64, c32_u64, 32, 0]);

        let va_fn = emit_va_helper_uvec2(
            &mut a, ty_u32, ty_bool, ty_uvec2, ty_va_ret, ty_va_fn, ptr_pc_u32, pc_var, c6, c16,
        );

        let lbl = a.id();
        a.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_main_fn]);
        a.emit(OP_LABEL, &[lbl]);

        let mut pcs = [0u32; 5];
        for (idx, c_idx) in [c0, c1, c2, c3, c4].into_iter().enumerate() {
            let ac = a.id();
            let val = a.id();
            a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac, pc_var, c_idx]);
            a.emit(OP_LOAD, &[ty_u32, val, ac]);
            pcs[idx] = val;
        }

        // Case 1: FSSM `pack_u64(PC[0] + PC[4], PC[1] & 0xFFFF)` split -> F_va(..., true).
        let lo_plus_off = a.id();
        let hi_masked = a.id();
        let u_lo = a.id();
        let u_hi = a.id();
        let sh_hi = a.id();
        let va64 = a.id();
        let s_lo = a.id();
        let s_hi64 = a.id();
        let s_hi = a.id();
        let s_v2 = a.id();
        let call1 = a.id();
        a.emit(OP_I_ADD, &[ty_u32, lo_plus_off, pcs[0], pcs[4]]);
        a.emit(OP_BITWISE_AND, &[ty_u32, hi_masked, pcs[1], c_0xffff]);
        a.emit(OP_U_CONVERT, &[ty_u64, u_lo, lo_plus_off]);
        a.emit(OP_U_CONVERT, &[ty_u64, u_hi, hi_masked]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, sh_hi, u_hi, c32_u64]);
        a.emit(OP_BITWISE_OR, &[ty_u64, va64, u_lo, sh_hi]);
        a.emit(OP_U_CONVERT, &[ty_u32, s_lo, va64]);
        a.emit(OP_SHIFT_RIGHT_LOGICAL, &[ty_u64, s_hi64, va64, c32_u64]);
        a.emit(OP_U_CONVERT, &[ty_u32, s_hi, s_hi64]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, s_v2, s_lo, s_hi]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call1, va_fn, s_v2, c4, c_true],
        );

        // Case 2: DXIL `uvec2(PC[2], OpBitFieldUExtract(PC[3], 0, 16))` -> F_va(..., true).
        let hi_bfe = a.id();
        let v2_bfe = a.id();
        let call2 = a.id();
        a.emit(OP_BIT_FIELD_U_EXTRACT, &[ty_u32, hi_bfe, pcs[3], c0, c16]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, v2_bfe, pcs[2], hi_bfe]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call2, va_fn, v2_bfe, c4, c_true],
        );

        a.emit(OP_RETURN, &[]);
        a.emit(OP_FUNCTION_END, &[]);

        let words = a.finish();
        assert_eq!(
            scan_mutating_root_const_va_pairs(&words, &root_params),
            vec![
                RootConstVaPair {
                    lo_param: 0,
                    lo_dword: 0,
                    hi_param: 0,
                    hi_dword: 1,
                },
                RootConstVaPair {
                    lo_param: 0,
                    lo_dword: 2,
                    hi_param: 0,
                    hi_dword: 3,
                },
            ]
        );
    }

    /// Emit `base_uvec2 + offset_u32` via DXIL's `OpIAddCarry` sequence (`add_u64_offset_raw`).
    #[allow(clippy::too_many_arguments)]
    fn emit_add_u64_offset_raw(
        a: &mut SpvAsm,
        ty_u32: u32,
        ty_uvec2: u32,
        ty_carry: u32,
        base_uvec2: u32,
        offset_u32: u32,
    ) -> u32 {
        let lo = a.id();
        let hi = a.id();
        let sum = a.id();
        let new_lo = a.id();
        let carry = a.id();
        let new_hi = a.id();
        let out = a.id();
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, lo, base_uvec2, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, hi, base_uvec2, 1]);
        a.emit(OP_I_ADD_CARRY, &[ty_carry, sum, lo, offset_u32]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, new_lo, sum, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, carry, sum, 1]);
        a.emit(OP_I_ADD, &[ty_u32, new_hi, hi, carry]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, out, new_lo, new_hi]);
        out
    }

    #[test]
    fn dxil_indirect_va_batched_root_desc_mul_and_phi_excludes_read_only() {
        // Root layout:
        //   param 0: Srv (structured task buffer, stride 40, uvec4 at PC[0])
        //   private VA-table header at PC[1..9]
        // Pattern:
        //   base = uvec2(vsharp.x, vsharp.y & 0xFFFF)
        //   byte_off = OpUMulExtended(tid, 40).lo
        //   Load VA A from base + byte_off + 0/+4 (wrapped in OpPhi like emit_psb_guarded_value)
        //   Load VA B from base + byte_off + 8/+12 (wrapped in OpPhi)
        //   Merge VA A / VA B through another OpPhi -> F_va(merged_va, 4, true)
        //   Load VA C from base + byte_off + 16/+20 -> F_va(va_c, 4, false) (MUST BE EXCLUDED!)
        let root_params = vec![RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        }];

        let mut a = SpvAsm::new();
        let main_fn = a.id();
        a.emit(OP_CAPABILITY, &[1]);
        a.emit(OP_MEMORY_MODEL, &[0, 1]);
        a.emit_entry_main(main_fn);

        let ty_void = a.id();
        let ty_bool = a.id();
        let ty_u32 = a.id();
        let ty_uvec2 = a.id();
        let ty_uvec4 = a.id();
        let ty_carry = a.id();
        let ty_va_ret = a.id();
        let ty_va_fn = a.id();
        let ty_main_fn = a.id();
        let ty_pc_struct = a.id();
        let ptr_pc_struct = a.id();
        let ptr_pc_u32 = a.id();
        let ptr_pc_v4 = a.id();
        let ptr_psb_u32 = a.id();
        let pc_var = a.id();

        a.emit(OP_TYPE_VOID, &[ty_void]);
        a.emit(OP_TYPE_BOOL, &[ty_bool]);
        a.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
        a.emit(OP_TYPE_VECTOR, &[ty_uvec2, ty_u32, 2]);
        a.emit(OP_TYPE_VECTOR, &[ty_uvec4, ty_u32, 4]);
        a.emit(OP_TYPE_STRUCT, &[ty_carry, ty_u32, ty_u32]);
        a.emit(OP_TYPE_STRUCT, &[ty_va_ret, ty_uvec2, ty_bool]);
        a.emit(
            OP_TYPE_FUNCTION,
            &[ty_va_fn, ty_va_ret, ty_uvec2, ty_u32, ty_bool],
        );
        a.emit(OP_TYPE_FUNCTION, &[ty_main_fn, ty_void]);
        let mut pc_members = vec![ty_pc_struct, ty_uvec4];
        pc_members.extend(std::iter::repeat_n(ty_u32, 8));
        a.emit(OP_TYPE_STRUCT, &pc_members);
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_struct, STORAGE_CLASS_PUSH_CONSTANT, ty_pc_struct],
        );
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_u32, STORAGE_CLASS_PUSH_CONSTANT, ty_u32],
        );
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_v4, STORAGE_CLASS_PUSH_CONSTANT, ty_uvec4],
        );
        a.emit(OP_TYPE_POINTER, &[ptr_psb_u32, STORAGE_CLASS_PSB, ty_u32]);
        a.emit(
            OP_VARIABLE,
            &[ptr_pc_struct, pc_var, STORAGE_CLASS_PUSH_CONSTANT],
        );

        let c_false = a.id();
        let c_true = a.id();
        let c0 = a.id();
        let c1 = a.id();
        let c4 = a.id();
        let c8 = a.id();
        let c12 = a.id();
        let c16 = a.id();
        let c20 = a.id();
        let c40 = a.id();
        let c_0xffff = a.id();
        let c_v2_zero = a.id();
        a.emit(OP_CONSTANT_FALSE, &[ty_bool, c_false]);
        a.emit(OP_CONSTANT_TRUE, &[ty_bool, c_true]);
        a.emit(OP_CONSTANT, &[ty_u32, c0, 0]);
        a.emit(OP_CONSTANT, &[ty_u32, c1, 1]);
        a.emit(OP_CONSTANT, &[ty_u32, c4, 4]);
        a.emit(OP_CONSTANT, &[ty_u32, c8, 8]);
        a.emit(OP_CONSTANT, &[ty_u32, c12, 12]);
        a.emit(OP_CONSTANT, &[ty_u32, c16, 16]);
        a.emit(OP_CONSTANT, &[ty_u32, c20, 20]);
        a.emit(OP_CONSTANT, &[ty_u32, c40, 40]);
        a.emit(OP_CONSTANT, &[ty_u32, c_0xffff, 0xFFFF]);
        a.emit(OP_CONSTANT_NULL, &[ty_uvec2, c_v2_zero]);

        let va_fn = emit_va_helper_uvec2(
            &mut a, ty_u32, ty_bool, ty_uvec2, ty_va_ret, ty_va_fn, ptr_pc_u32, pc_var, c1, c16,
        );

        let lbl0 = a.id();
        let lbl1 = a.id();
        let lbl2 = a.id();
        let tid = a.id(); // opaque invocation index
        a.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_main_fn]);
        a.emit(OP_LABEL, &[lbl0]);

        // Load RootDescriptor 0 -> base_va
        let ac_vsharp = a.id();
        let vsharp = a.id();
        let base_lo = a.id();
        let base_hi_raw = a.id();
        let base_hi = a.id();
        let base_va = a.id();
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_v4, ac_vsharp, pc_var, c0]);
        a.emit(OP_LOAD, &[ty_uvec4, vsharp, ac_vsharp]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, base_lo, vsharp, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, base_hi_raw, vsharp, 1]);
        a.emit(OP_BITWISE_AND, &[ty_u32, base_hi, base_hi_raw, c_0xffff]);
        a.emit(
            OP_COMPOSITE_CONSTRUCT,
            &[ty_uvec2, base_va, base_lo, base_hi],
        );

        // byte_off = OpUMulExtended(tid, 40).lo
        let mul_ext = a.id();
        let byte_off = a.id();
        a.emit(OP_U_MUL_EXTENDED, &[ty_carry, mul_ext, tid, c40]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, byte_off, mul_ext, 0]);

        // Helper to emit a 64-bit PSB load pair at `byte_off + off_lo` / `byte_off + off_hi`.
        let emit_task_va_load =
            |a: &mut SpvAsm, off_lo_c: Option<u32>, off_hi_c: u32, guard_lbl: u32| -> u32 {
                let lo_off = match off_lo_c {
                    Some(c) => {
                        let o = a.id();
                        a.emit(OP_I_ADD, &[ty_u32, o, byte_off, c]);
                        o
                    }
                    None => byte_off,
                };
                let hi_off = a.id();
                a.emit(OP_I_ADD, &[ty_u32, hi_off, byte_off, off_hi_c]);
                let lo_addr =
                    emit_add_u64_offset_raw(a, ty_u32, ty_uvec2, ty_carry, base_va, lo_off);
                let hi_addr =
                    emit_add_u64_offset_raw(a, ty_u32, ty_uvec2, ty_carry, base_va, hi_off);
                let lo_ptr = a.id();
                let lo_w = a.id();
                let hi_ptr = a.id();
                let hi_w = a.id();
                let packed = a.id();
                let phi = a.id();
                a.emit(OP_BITCAST, &[ptr_psb_u32, lo_ptr, lo_addr]);
                a.emit(OP_LOAD, &[ty_u32, lo_w, lo_ptr, 2, 4]);
                a.emit(OP_BITCAST, &[ptr_psb_u32, hi_ptr, hi_addr]);
                a.emit(OP_LOAD, &[ty_u32, hi_w, hi_ptr, 2, 4]);
                a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, packed, lo_w, hi_w]);
                a.emit(OP_PHI, &[ty_uvec2, phi, packed, guard_lbl, c_v2_zero, lbl0]);
                phi
            };

        let va_0 = emit_task_va_load(&mut a, None, c4, lbl1);
        let va_8 = emit_task_va_load(&mut a, Some(c8), c12, lbl2);
        let va_ro_16 = emit_task_va_load(&mut a, Some(c16), c20, lbl2);

        // Merge VA at +0 and VA at +8 via OpPhi -> F_va(merged, 4, true).
        let merged_va = a.id();
        let call_wr = a.id();
        let call_ro = a.id();
        a.emit(OP_PHI, &[ty_uvec2, merged_va, va_0, lbl1, va_8, lbl2]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call_wr, va_fn, merged_va, c4, c_true],
        );
        // Read-only VA at +16/+20 -> F_va(va_ro_16, 4, false) MUST be excluded!
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call_ro, va_fn, va_ro_16, c4, c_false],
        );

        a.emit(OP_RETURN, &[]);
        a.emit(OP_FUNCTION_END, &[]);

        let words = a.finish();
        let res = scan_mutating_va_sources(&words, &root_params);
        assert!(res.root_const_va_pairs.is_empty());
        assert_eq!(
            res.indirect_va_descs,
            vec![
                IndirectVaRootDesc {
                    desc_param: 0,
                    stride_bytes: 40,
                    va_field_offset: 0,
                },
                IndirectVaRootDesc {
                    desc_param: 0,
                    stride_bytes: 40,
                    va_field_offset: 8,
                },
            ]
        );
    }

    #[test]
    fn dxil_indirect_va_shift_add_stride_u64_pack_and_bounds_filtering() {
        // Root layout:
        //   param 0: Constants(2) -> PC[0..2]
        //   param 1: Srv (task buffer A, shift-add stride `(tid << 5) + (tid << 3) = 40`, u64 pack) -> PC[2]
        //   param 2: Uav (task buffer B, shift stride `tid << 4 = 16`, single 64-bit PSB load via ConvertUToPtr) -> PC[3]
        //   param 3: Srv (bad stride 4 < 8 -> excluded!) -> PC[4]
        //   private VA-table header at PC[5..13]
        let root_params = vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Srv {
                shader_register: 1,
                register_space: 0,
            },
        ];

        let mut a = SpvAsm::new();
        let main_fn = a.id();
        a.emit(OP_CAPABILITY, &[1]);
        a.emit(OP_MEMORY_MODEL, &[0, 1]);
        a.emit_entry_main(main_fn);

        let ty_void = a.id();
        let ty_bool = a.id();
        let ty_u32 = a.id();
        let ty_u64 = a.id();
        let ty_uvec2 = a.id();
        let ty_uvec4 = a.id();
        let ty_carry = a.id();
        let ty_va_ret = a.id();
        let ty_va_fn = a.id();
        let ty_main_fn = a.id();
        let ty_pc_struct = a.id();
        let ptr_pc_struct = a.id();
        let ptr_pc_u32 = a.id();
        let ptr_pc_v4 = a.id();
        let ptr_psb_u32 = a.id();
        let ptr_psb_u64 = a.id();
        let pc_var = a.id();

        a.emit(OP_TYPE_VOID, &[ty_void]);
        a.emit(OP_TYPE_BOOL, &[ty_bool]);
        a.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
        a.emit(OP_TYPE_INT, &[ty_u64, 64, 0]);
        a.emit(OP_TYPE_VECTOR, &[ty_uvec2, ty_u32, 2]);
        a.emit(OP_TYPE_VECTOR, &[ty_uvec4, ty_u32, 4]);
        a.emit(OP_TYPE_STRUCT, &[ty_carry, ty_u32, ty_u32]);
        a.emit(OP_TYPE_STRUCT, &[ty_va_ret, ty_u64, ty_bool]);
        a.emit(
            OP_TYPE_FUNCTION,
            &[ty_va_fn, ty_va_ret, ty_u64, ty_u32, ty_bool],
        );
        a.emit(OP_TYPE_FUNCTION, &[ty_main_fn, ty_void]);
        let mut pc_members = vec![ty_pc_struct, ty_u32, ty_u32, ty_uvec4, ty_uvec4, ty_uvec4];
        pc_members.extend(std::iter::repeat_n(ty_u32, 8));
        a.emit(OP_TYPE_STRUCT, &pc_members);
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_struct, STORAGE_CLASS_PUSH_CONSTANT, ty_pc_struct],
        );
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_u32, STORAGE_CLASS_PUSH_CONSTANT, ty_u32],
        );
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_v4, STORAGE_CLASS_PUSH_CONSTANT, ty_uvec4],
        );
        a.emit(OP_TYPE_POINTER, &[ptr_psb_u32, STORAGE_CLASS_PSB, ty_u32]);
        a.emit(OP_TYPE_POINTER, &[ptr_psb_u64, STORAGE_CLASS_PSB, ty_u64]);
        a.emit(
            OP_VARIABLE,
            &[ptr_pc_struct, pc_var, STORAGE_CLASS_PUSH_CONSTANT],
        );

        let c_false = a.id();
        let c_true = a.id();
        let c2 = a.id();
        let c3 = a.id();
        let c4 = a.id();
        let c5 = a.id();
        let c8 = a.id();
        let c16 = a.id();
        let c64 = a.id();
        let c_0xffff = a.id();
        let c32_u64 = a.id();
        let c8_u64 = a.id();
        a.emit(OP_CONSTANT_FALSE, &[ty_bool, c_false]);
        a.emit(OP_CONSTANT_TRUE, &[ty_bool, c_true]);
        a.emit(OP_CONSTANT, &[ty_u32, c2, 2]);
        a.emit(OP_CONSTANT, &[ty_u32, c3, 3]);
        a.emit(OP_CONSTANT, &[ty_u32, c4, 4]);
        a.emit(OP_CONSTANT, &[ty_u32, c5, 5]);
        a.emit(OP_CONSTANT, &[ty_u32, c8, 8]);
        a.emit(OP_CONSTANT, &[ty_u32, c16, 16]);
        a.emit(OP_CONSTANT, &[ty_u32, c64, 64]);
        a.emit(OP_CONSTANT, &[ty_u32, c_0xffff, 0xFFFF]);
        a.emit(OP_CONSTANT, &[ty_u64, c32_u64, 32, 0]);
        a.emit(OP_CONSTANT, &[ty_u64, c8_u64, 8, 0]);

        // u64-signature VA helper at PC[5]
        let va_fn = a.id();
        {
            let p_va = a.id();
            let p_sz = a.id();
            let p_wr = a.id();
            let lbl = a.id();
            let ac = a.id();
            let ld = a.id();
            let wp = a.id();
            let ret = a.id();
            a.emit(OP_FUNCTION, &[ty_va_ret, va_fn, 2, ty_va_fn]);
            a.emit(OP_FUNCTION_PARAMETER, &[ty_u64, p_va]);
            a.emit(OP_FUNCTION_PARAMETER, &[ty_u32, p_sz]);
            a.emit(OP_FUNCTION_PARAMETER, &[ty_bool, p_wr]);
            a.emit(OP_LABEL, &[lbl]);
            a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac, pc_var, c5]);
            a.emit(OP_LOAD, &[ty_u32, ld, ac]);
            a.emit(OP_BITWISE_AND, &[ty_u32, wp, ld, c16]);
            a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_va_ret, ret, p_va, p_wr]);
            a.emit(OP_RETURN_VALUE, &[ret]);
            a.emit(OP_FUNCTION_END, &[]);
        }

        let lbl = a.id();
        let gid = a.id();
        let lid = a.id();
        let grp_off = a.id();
        let tid = a.id();
        a.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_main_fn]);
        a.emit(OP_LABEL, &[lbl]);
        // tid = gid * 64 + lid (composite opaque index variable!)
        a.emit(OP_I_MUL, &[ty_u32, grp_off, gid, c64]);
        a.emit(OP_I_ADD, &[ty_u32, tid, grp_off, lid]);

        // Case 1: param 1 (PC[2]), stride = (tid << 5) + (tid << 3) = 40, hi offset via `| 4`!
        let ac_p1 = a.id();
        let v1 = a.id();
        let v1_lo = a.id();
        let v1_hi_raw = a.id();
        let v1_hi = a.id();
        let b1 = a.id();
        let sh5 = a.id();
        let sh3 = a.id();
        let off40 = a.id();
        let off40_hi = a.id();
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_v4, ac_p1, pc_var, c2]);
        a.emit(OP_LOAD, &[ty_uvec4, v1, ac_p1]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, v1_lo, v1, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, v1_hi_raw, v1, 1]);
        a.emit(OP_BITWISE_AND, &[ty_u32, v1_hi, v1_hi_raw, c_0xffff]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, b1, v1_lo, v1_hi]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sh5, tid, c5]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sh3, tid, c3]);
        a.emit(OP_I_ADD, &[ty_u32, off40, sh5, sh3]);
        a.emit(OP_BITWISE_OR, &[ty_u32, off40_hi, off40, c4]);
        let p1_lo_addr = emit_add_u64_offset_raw(&mut a, ty_u32, ty_uvec2, ty_carry, b1, off40);
        let p1_hi_addr = emit_add_u64_offset_raw(&mut a, ty_u32, ty_uvec2, ty_carry, b1, off40_hi);
        let p1_lo_ptr = a.id();
        let p1_lo = a.id();
        let p1_hi_ptr = a.id();
        let p1_hi = a.id();
        let p1_lo64 = a.id();
        let p1_hi64 = a.id();
        let p1_hi_sh = a.id();
        let p1_va64 = a.id();
        let call1 = a.id();
        a.emit(OP_BITCAST, &[ptr_psb_u32, p1_lo_ptr, p1_lo_addr]);
        a.emit(OP_LOAD, &[ty_u32, p1_lo, p1_lo_ptr, 2, 4]);
        a.emit(OP_BITCAST, &[ptr_psb_u32, p1_hi_ptr, p1_hi_addr]);
        a.emit(OP_LOAD, &[ty_u32, p1_hi, p1_hi_ptr, 2, 4]);
        a.emit(OP_U_CONVERT, &[ty_u64, p1_lo64, p1_lo]);
        a.emit(OP_U_CONVERT, &[ty_u64, p1_hi64, p1_hi]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, p1_hi_sh, p1_hi64, c32_u64]);
        a.emit(OP_BITWISE_OR, &[ty_u64, p1_va64, p1_lo64, p1_hi_sh]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call1, va_fn, p1_va64, c4, c_true],
        );

        // Case 2: param 2 (PC[3]), u64 base + (tid << 4) + 8 -> OpConvertUToPtr + single 64-bit OpLoad.
        let ac_p2 = a.id();
        let v2 = a.id();
        let v2_lo = a.id();
        let v2_hi_raw = a.id();
        let v2_hi = a.id();
        let v2_lo64 = a.id();
        let v2_hi64 = a.id();
        let v2_hi_sh = a.id();
        let b2_u64 = a.id();
        let sh4 = a.id();
        let sh4_u64 = a.id();
        let elem_u64 = a.id();
        let field_u64 = a.id();
        let ptr_u64 = a.id();
        let loaded_u64 = a.id();
        let call2 = a.id();
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_v4, ac_p2, pc_var, c3]);
        a.emit(OP_LOAD, &[ty_uvec4, v2, ac_p2]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, v2_lo, v2, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, v2_hi_raw, v2, 1]);
        a.emit(OP_BITWISE_AND, &[ty_u32, v2_hi, v2_hi_raw, c_0xffff]);
        a.emit(OP_U_CONVERT, &[ty_u64, v2_lo64, v2_lo]);
        a.emit(OP_U_CONVERT, &[ty_u64, v2_hi64, v2_hi]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, v2_hi_sh, v2_hi64, c32_u64]);
        a.emit(OP_BITWISE_OR, &[ty_u64, b2_u64, v2_lo64, v2_hi_sh]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sh4, tid, c4]);
        a.emit(OP_U_CONVERT, &[ty_u64, sh4_u64, sh4]);
        a.emit(OP_I_ADD, &[ty_u64, elem_u64, b2_u64, sh4_u64]);
        a.emit(OP_I_ADD, &[ty_u64, field_u64, elem_u64, c8_u64]);
        a.emit(OP_CONVERT_U_TO_PTR, &[ptr_psb_u64, ptr_u64, field_u64]);
        a.emit(OP_LOAD, &[ty_u64, loaded_u64, ptr_u64, 2, 8]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call2, va_fn, loaded_u64, c8, c_true],
        );

        // Case 3: param 3 (PC[4]), stride = tid << 2 = 4 (< 8) -> MUST BE EXCLUDED!
        let ac_p3 = a.id();
        let v3 = a.id();
        let v3_lo = a.id();
        let v3_hi = a.id();
        let v3_lo64 = a.id();
        let v3_hi64 = a.id();
        let v3_hi_sh = a.id();
        let b3_u64 = a.id();
        let sh2 = a.id();
        let sh2_u64 = a.id();
        let bad_addr = a.id();
        let bad_ptr = a.id();
        let bad_va = a.id();
        let call3 = a.id();
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_v4, ac_p3, pc_var, c4]);
        a.emit(OP_LOAD, &[ty_uvec4, v3, ac_p3]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, v3_lo, v3, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, v3_hi, v3, 1]);
        a.emit(OP_U_CONVERT, &[ty_u64, v3_lo64, v3_lo]);
        a.emit(OP_U_CONVERT, &[ty_u64, v3_hi64, v3_hi]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, v3_hi_sh, v3_hi64, c32_u64]);
        a.emit(OP_BITWISE_OR, &[ty_u64, b3_u64, v3_lo64, v3_hi_sh]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sh2, tid, c2]);
        a.emit(OP_U_CONVERT, &[ty_u64, sh2_u64, sh2]);
        a.emit(OP_I_ADD, &[ty_u64, bad_addr, b3_u64, sh2_u64]);
        a.emit(OP_CONVERT_U_TO_PTR, &[ptr_psb_u64, bad_ptr, bad_addr]);
        a.emit(OP_LOAD, &[ty_u64, bad_va, bad_ptr, 2, 8]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call3, va_fn, bad_va, c4, c_true],
        );

        a.emit(OP_RETURN, &[]);
        a.emit(OP_FUNCTION_END, &[]);

        let words = a.finish();
        let res = scan_mutating_va_sources(&words, &root_params);
        assert!(res.root_const_va_pairs.is_empty());
        assert_eq!(
            res.indirect_va_descs,
            vec![
                IndirectVaRootDesc {
                    desc_param: 1,
                    stride_bytes: 40,
                    va_field_offset: 0,
                },
                IndirectVaRootDesc {
                    desc_param: 2,
                    stride_bytes: 16,
                    va_field_offset: 8,
                },
            ]
        );
    }

    #[test]
    fn shifted_40bit_u64_and_uvec2_root_constants_and_phi_propagation() {
        // Param 0 = Constants(10 dwords):
        //   [0] = u64(pc[0]) << 8 | 0x40 -> F_va(..., true)      => detected (shift=8)
        //   [1] = u64(pc[1]) << 8 merged via OpPhi with [2]      => detected (shift=8)
        //   [2] = u64(pc[2]) << 8 merged via OpPhi with [1]      => detected (shift=8)
        //   [3] = uvec2((pc[3] << 8) | 0x40, pc[3] >> 24)        => detected (shift=8)
        //   [4] = u64(pc[4]) << 8 -> F_va(..., false)            => EXCLUDED (read-only)
        //   [5] = uvec2(pc[5] << 8, separate_load(pc[5]) >> 24)  => detected (shift=8)
        //   [6] = OpSelect(cond, pc[6], pc[7]) -> u64 << 4       => BOTH detected (shift=4)
        //   [7] = (see [6])
        //   [8] = u64(pc[8]) << 0 -> F_va(..., true)             => EXCLUDED (shift=0)
        //   [9] = u64(pc[9]) << 25 -> F_va(..., true)            => EXCLUDED (shift>24)
        let root_params = vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 10,
        }];

        let mut a = SpvAsm::new();
        let main_fn = a.id();
        a.emit(OP_CAPABILITY, &[1]);
        a.emit(OP_MEMORY_MODEL, &[0, 1]);
        a.emit_entry_main(main_fn);

        let ty_void = a.id();
        let ty_bool = a.id();
        let ty_u32 = a.id();
        let ty_u64 = a.id();
        let ty_uvec2 = a.id();
        let ty_va_ret = a.id();
        let ty_va_fn = a.id();
        let ty_main_fn = a.id();
        let ty_pc_struct = a.id();
        let ptr_pc_struct = a.id();
        let ptr_pc_u32 = a.id();
        let pc_var = a.id();

        a.emit(OP_TYPE_VOID, &[ty_void]);
        a.emit(OP_TYPE_BOOL, &[ty_bool]);
        a.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
        a.emit(OP_TYPE_INT, &[ty_u64, 64, 0]);
        a.emit(OP_TYPE_VECTOR, &[ty_uvec2, ty_u32, 2]);
        a.emit(OP_TYPE_STRUCT, &[ty_va_ret, ty_uvec2, ty_bool]);
        a.emit(
            OP_TYPE_FUNCTION,
            &[ty_va_fn, ty_va_ret, ty_uvec2, ty_u32, ty_bool],
        );
        a.emit(OP_TYPE_FUNCTION, &[ty_main_fn, ty_void]);
        let mut pc_members = vec![ty_pc_struct];
        pc_members.extend(std::iter::repeat_n(ty_u32, 10 + 8));
        a.emit(OP_TYPE_STRUCT, &pc_members);
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_struct, STORAGE_CLASS_PUSH_CONSTANT, ty_pc_struct],
        );
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_u32, STORAGE_CLASS_PUSH_CONSTANT, ty_u32],
        );
        a.emit(
            OP_VARIABLE,
            &[ptr_pc_struct, pc_var, STORAGE_CLASS_PUSH_CONSTANT],
        );

        let c_false = a.id();
        let c_true = a.id();
        let mut c_idx = [0u32; 11];
        for (i, slot) in c_idx.iter_mut().enumerate() {
            let id = a.id();
            a.emit(OP_CONSTANT, &[ty_u32, id, i as u32]);
            *slot = id;
        }
        a.emit(OP_CONSTANT_FALSE, &[ty_bool, c_false]);
        a.emit(OP_CONSTANT_TRUE, &[ty_bool, c_true]);
        let c_wp = a.id();
        let c_24 = a.id();
        let c_25 = a.id();
        let c_64 = a.id();
        let c_shl0_64 = a.id();
        let c_shl4_64 = a.id();
        let c_shl8_64 = a.id();
        let c_shl25_64 = a.id();
        let c_shl32_64 = a.id();
        let c_off64_64 = a.id();
        a.emit(
            OP_CONSTANT,
            &[ty_u32, c_wp, VA_ENTRY_FLAG_WRITE_PROTECTED as u32],
        );
        a.emit(OP_CONSTANT, &[ty_u32, c_24, 24]);
        a.emit(OP_CONSTANT, &[ty_u32, c_25, 25]);
        a.emit(OP_CONSTANT, &[ty_u32, c_64, 64]);
        a.emit(OP_CONSTANT, &[ty_u64, c_shl0_64, 0, 0]);
        a.emit(OP_CONSTANT, &[ty_u64, c_shl4_64, 4, 0]);
        a.emit(OP_CONSTANT, &[ty_u64, c_shl8_64, 8, 0]);
        a.emit(OP_CONSTANT, &[ty_u64, c_shl25_64, 25, 0]);
        a.emit(OP_CONSTANT, &[ty_u64, c_shl32_64, 32, 0]);
        a.emit(OP_CONSTANT, &[ty_u64, c_off64_64, 64, 0]);

        let va_fn = emit_va_helper_uvec2(
            &mut a, ty_u32, ty_bool, ty_uvec2, ty_va_ret, ty_va_fn, ptr_pc_u32, pc_var, c_idx[10],
            c_wp,
        );

        let load_pc = |a: &mut SpvAsm, idx_id: u32| -> u32 {
            let ac = a.id();
            let val = a.id();
            a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac, pc_var, idx_id]);
            a.emit(OP_LOAD, &[ty_u32, val, ac]);
            val
        };
        let split_u64_to_uvec2 = |a: &mut SpvAsm, val64: u32| -> u32 {
            let lo = a.id();
            let hi64 = a.id();
            let hi = a.id();
            let v2 = a.id();
            a.emit(OP_U_CONVERT, &[ty_u32, lo, val64]);
            a.emit(OP_SHIFT_RIGHT_LOGICAL, &[ty_u64, hi64, val64, c_shl32_64]);
            a.emit(OP_U_CONVERT, &[ty_u32, hi, hi64]);
            a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, v2, lo, hi]);
            v2
        };

        let lbl0 = a.id();
        let lbl1 = a.id();
        let lbl_merge = a.id();
        a.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_main_fn]);
        a.emit(OP_LABEL, &[lbl0]);

        // [0]: u64(pc[0]) << 8 | 0x40 -> mutating F_va
        let p0 = load_pc(&mut a, c_idx[0]);
        let p0_64 = a.id();
        let p0_sh = a.id();
        let p0_off = a.id();
        let p0_v2 = {
            a.emit(OP_U_CONVERT, &[ty_u64, p0_64, p0]);
            a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, p0_sh, p0_64, c_shl8_64]);
            a.emit(OP_BITWISE_OR, &[ty_u64, p0_off, p0_sh, c_off64_64]);
            split_u64_to_uvec2(&mut a, p0_off)
        };
        let call0 = a.id();
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call0, va_fn, p0_v2, c_idx[4], c_true],
        );

        // [1] in lbl0, [2] in lbl1, merged in lbl_merge via OpPhi -> mutating F_va
        let p1 = load_pc(&mut a, c_idx[1]);
        let p1_64 = a.id();
        let p1_sh = a.id();
        a.emit(OP_U_CONVERT, &[ty_u64, p1_64, p1]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, p1_sh, p1_64, c_shl8_64]);

        a.emit(OP_LABEL, &[lbl1]);
        let p2 = load_pc(&mut a, c_idx[2]);
        let p2_64 = a.id();
        let p2_sh = a.id();
        a.emit(OP_U_CONVERT, &[ty_u64, p2_64, p2]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, p2_sh, p2_64, c_shl8_64]);

        a.emit(OP_LABEL, &[lbl_merge]);
        let phi_sh = a.id();
        a.emit(OP_PHI, &[ty_u64, phi_sh, p1_sh, lbl0, p2_sh, lbl1]);
        let phi_v2 = split_u64_to_uvec2(&mut a, phi_sh);
        let call_phi = a.id();
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call_phi, va_fn, phi_v2, c_idx[4], c_true],
        );

        // [3]: uvec2((pc[3] << 8) | 0x40, pc[3] >> 24) -> mutating F_va
        let p3 = load_pc(&mut a, c_idx[3]);
        let p3_lo_sh = a.id();
        let p3_lo = a.id();
        let p3_hi = a.id();
        let p3_v2 = a.id();
        let call3 = a.id();
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, p3_lo_sh, p3, c_idx[8]]);
        a.emit(OP_BITWISE_OR, &[ty_u32, p3_lo, p3_lo_sh, c_64]);
        a.emit(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, p3_hi, p3, c_24]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, p3_v2, p3_lo, p3_hi]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call3, va_fn, p3_v2, c_idx[4], c_true],
        );

        // [4]: u64(pc[4]) << 8 -> read-only F_va(..., false) => EXCLUDED
        let p4 = load_pc(&mut a, c_idx[4]);
        let p4_64 = a.id();
        let p4_sh = a.id();
        a.emit(OP_U_CONVERT, &[ty_u64, p4_64, p4]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, p4_sh, p4_64, c_shl8_64]);
        let p4_v2 = split_u64_to_uvec2(&mut a, p4_sh);
        let call4 = a.id();
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call4, va_fn, p4_v2, c_idx[4], c_false],
        );

        // [5]: uvec2(load_a(pc[5]) << 8, load_b(pc[5]) >> 24) -> mutating F_va
        let p5a = load_pc(&mut a, c_idx[5]);
        let p5b = load_pc(&mut a, c_idx[5]);
        let p5_lo = a.id();
        let p5_hi = a.id();
        let p5_v2 = a.id();
        let call5 = a.id();
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, p5_lo, p5a, c_idx[8]]);
        a.emit(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, p5_hi, p5b, c_24]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, p5_v2, p5_lo, p5_hi]);
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call5, va_fn, p5_v2, c_idx[4], c_true],
        );

        // [6], [7]: OpSelect(true, pc[6], pc[7]) -> u64 << 4 -> mutating F_va
        let p6 = load_pc(&mut a, c_idx[6]);
        let p7 = load_pc(&mut a, c_idx[7]);
        let sel67 = a.id();
        let sel67_64 = a.id();
        let sel67_sh = a.id();
        a.emit(OP_SELECT, &[ty_u32, sel67, c_true, p6, p7]);
        a.emit(OP_U_CONVERT, &[ty_u64, sel67_64, sel67]);
        a.emit(
            OP_SHIFT_LEFT_LOGICAL,
            &[ty_u64, sel67_sh, sel67_64, c_shl4_64],
        );
        let sel67_v2 = split_u64_to_uvec2(&mut a, sel67_sh);
        let call67 = a.id();
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call67, va_fn, sel67_v2, c_idx[4], c_true],
        );

        // [8]: u64(pc[8]) << 0 -> EXCLUDED
        let p8 = load_pc(&mut a, c_idx[8]);
        let p8_64 = a.id();
        let p8_sh = a.id();
        a.emit(OP_U_CONVERT, &[ty_u64, p8_64, p8]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, p8_sh, p8_64, c_shl0_64]);
        let p8_v2 = split_u64_to_uvec2(&mut a, p8_sh);
        let call8 = a.id();
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call8, va_fn, p8_v2, c_idx[4], c_true],
        );

        // [9]: u64(pc[9]) << 25 -> EXCLUDED
        let p9 = load_pc(&mut a, c_idx[9]);
        let p9_64 = a.id();
        let p9_sh = a.id();
        a.emit(OP_U_CONVERT, &[ty_u64, p9_64, p9]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, p9_sh, p9_64, c_shl25_64]);
        let p9_v2 = split_u64_to_uvec2(&mut a, p9_sh);
        let call9 = a.id();
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call9, va_fn, p9_v2, c_idx[4], c_true],
        );

        // Mismatched uvec2 shifts (<< 8 and >> 25) and mismatched members (pc[8] << 8, pc[9] >> 24) -> EXCLUDED
        let bad_lo1 = a.id();
        let bad_hi1 = a.id();
        let bad_v1 = a.id();
        let bad_call1 = a.id();
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, bad_lo1, p8, c_idx[8]]);
        a.emit(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, bad_hi1, p8, c_25]);
        a.emit(
            OP_COMPOSITE_CONSTRUCT,
            &[ty_uvec2, bad_v1, bad_lo1, bad_hi1],
        );
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, bad_call1, va_fn, bad_v1, c_idx[4], c_true],
        );

        let bad_lo2 = a.id();
        let bad_hi2 = a.id();
        let bad_v2 = a.id();
        let bad_call2 = a.id();
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, bad_lo2, p8, c_idx[8]]);
        a.emit(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, bad_hi2, p9, c_24]);
        a.emit(
            OP_COMPOSITE_CONSTRUCT,
            &[ty_uvec2, bad_v2, bad_lo2, bad_hi2],
        );
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, bad_call2, va_fn, bad_v2, c_idx[4], c_true],
        );

        a.emit(OP_RETURN, &[]);
        a.emit(OP_FUNCTION_END, &[]);

        let words = a.finish();
        let res = scan_mutating_va_sources(&words, &root_params);
        assert!(res.root_const_va_pairs.is_empty());
        assert!(res.indirect_va_descs.is_empty());
        assert_eq!(
            res.root_const_shifted_vas,
            vec![
                RootConstShiftedVa {
                    param: 0,
                    dword: 0,
                    shift_bits: 8,
                },
                RootConstShiftedVa {
                    param: 0,
                    dword: 1,
                    shift_bits: 8,
                },
                RootConstShiftedVa {
                    param: 0,
                    dword: 2,
                    shift_bits: 8,
                },
                RootConstShiftedVa {
                    param: 0,
                    dword: 3,
                    shift_bits: 8,
                },
                RootConstShiftedVa {
                    param: 0,
                    dword: 5,
                    shift_bits: 8,
                },
                RootConstShiftedVa {
                    param: 0,
                    dword: 6,
                    shift_bits: 4,
                },
                RootConstShiftedVa {
                    param: 0,
                    dword: 7,
                    shift_bits: 4,
                },
            ]
        );
    }

    #[test]
    fn phi_merging_two_root_const_va_pairs_emits_both() {
        // Param 0 = Constants(4 dwords): [0, 1] and [2, 3] merged via component-wise OpPhi.
        let root_params = vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }];

        let mut a = SpvAsm::new();
        let main_fn = a.id();
        a.emit(OP_CAPABILITY, &[1]);
        a.emit(OP_MEMORY_MODEL, &[0, 1]);
        a.emit_entry_main(main_fn);

        let ty_void = a.id();
        let ty_bool = a.id();
        let ty_u32 = a.id();
        let ty_uvec2 = a.id();
        let ty_va_ret = a.id();
        let ty_va_fn = a.id();
        let ty_main_fn = a.id();
        let ty_pc_struct = a.id();
        let ptr_pc_struct = a.id();
        let ptr_pc_u32 = a.id();
        let pc_var = a.id();

        a.emit(OP_TYPE_VOID, &[ty_void]);
        a.emit(OP_TYPE_BOOL, &[ty_bool]);
        a.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
        a.emit(OP_TYPE_VECTOR, &[ty_uvec2, ty_u32, 2]);
        a.emit(OP_TYPE_STRUCT, &[ty_va_ret, ty_uvec2, ty_bool]);
        a.emit(
            OP_TYPE_FUNCTION,
            &[ty_va_fn, ty_va_ret, ty_uvec2, ty_u32, ty_bool],
        );
        a.emit(OP_TYPE_FUNCTION, &[ty_main_fn, ty_void]);
        let mut pc_members = vec![ty_pc_struct];
        pc_members.extend(std::iter::repeat_n(ty_u32, 4 + 8));
        a.emit(OP_TYPE_STRUCT, &pc_members);
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_struct, STORAGE_CLASS_PUSH_CONSTANT, ty_pc_struct],
        );
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_u32, STORAGE_CLASS_PUSH_CONSTANT, ty_u32],
        );
        a.emit(
            OP_VARIABLE,
            &[ptr_pc_struct, pc_var, STORAGE_CLASS_PUSH_CONSTANT],
        );

        let c_true = a.id();
        let c0 = a.id();
        let c1 = a.id();
        let c2 = a.id();
        let c3 = a.id();
        let c4 = a.id();
        let c_wp = a.id();
        a.emit(OP_CONSTANT_TRUE, &[ty_bool, c_true]);
        a.emit(OP_CONSTANT, &[ty_u32, c0, 0]);
        a.emit(OP_CONSTANT, &[ty_u32, c1, 1]);
        a.emit(OP_CONSTANT, &[ty_u32, c2, 2]);
        a.emit(OP_CONSTANT, &[ty_u32, c3, 3]);
        a.emit(OP_CONSTANT, &[ty_u32, c4, 4]);
        a.emit(
            OP_CONSTANT,
            &[ty_u32, c_wp, VA_ENTRY_FLAG_WRITE_PROTECTED as u32],
        );

        let va_fn = emit_va_helper_uvec2(
            &mut a, ty_u32, ty_bool, ty_uvec2, ty_va_ret, ty_va_fn, ptr_pc_u32, pc_var, c4, c_wp,
        );

        let load_pc = |a: &mut SpvAsm, idx_id: u32| -> u32 {
            let ac = a.id();
            let val = a.id();
            a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac, pc_var, idx_id]);
            a.emit(OP_LOAD, &[ty_u32, val, ac]);
            val
        };

        let lbl0 = a.id();
        let lbl1 = a.id();
        let lbl_merge = a.id();
        a.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_main_fn]);
        a.emit(OP_LABEL, &[lbl0]);
        let lo0 = load_pc(&mut a, c0);
        let hi0 = load_pc(&mut a, c1);
        a.emit(OP_LABEL, &[lbl1]);
        let lo1 = load_pc(&mut a, c2);
        let hi1 = load_pc(&mut a, c3);
        a.emit(OP_LABEL, &[lbl_merge]);
        let phi_lo = a.id();
        let phi_hi = a.id();
        let v2 = a.id();
        let call = a.id();
        a.emit(OP_PHI, &[ty_u32, phi_lo, lo0, lbl0, lo1, lbl1]);
        a.emit(OP_PHI, &[ty_u32, phi_hi, hi0, lbl0, hi1, lbl1]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, v2, phi_lo, phi_hi]);
        a.emit(OP_FUNCTION_CALL, &[ty_va_ret, call, va_fn, v2, c4, c_true]);
        a.emit(OP_RETURN, &[]);
        a.emit(OP_FUNCTION_END, &[]);

        let words = a.finish();
        let res = scan_mutating_va_sources(&words, &root_params);
        assert!(res.root_const_shifted_vas.is_empty());
        assert_eq!(
            res.root_const_va_pairs,
            vec![
                RootConstVaPair {
                    lo_param: 0,
                    lo_dword: 0,
                    hi_param: 0,
                    hi_dword: 1,
                },
                RootConstVaPair {
                    lo_param: 0,
                    lo_dword: 2,
                    hi_param: 0,
                    hi_dword: 3,
                },
            ]
        );
    }

    #[test]
    fn dxil_emulated_v2uint_shl8_with_phi_and_iaddcarry_detects_shifted_va() {
        let root_params = [RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 6,
        }];
        let mut a = SpvAsm::new();
        let main_fn = a.id();
        a.emit_entry_main(main_fn);

        let ty_void = a.id();
        let ty_bool = a.id();
        let ty_u32 = a.id();
        let ty_uvec2 = a.id();
        let ty_carry = a.id();
        let ty_va_ret = a.id();
        let ty_main_fn = a.id();
        let ty_va_fn = a.id();
        let ty_pc_struct = a.id();
        let ptr_pc_struct = a.id();
        let ptr_pc_u32 = a.id();
        let pc_var = a.id();

        a.emit(OP_TYPE_VOID, &[ty_void]);
        a.emit(OP_TYPE_BOOL, &[ty_bool]);
        a.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
        a.emit(OP_TYPE_VECTOR, &[ty_uvec2, ty_u32, 2]);
        a.emit(OP_TYPE_STRUCT, &[ty_carry, ty_u32, ty_u32]);
        a.emit(OP_TYPE_STRUCT, &[ty_va_ret, ty_uvec2, ty_bool]);
        a.emit(OP_TYPE_FUNCTION, &[ty_main_fn, ty_void]);
        a.emit(
            OP_TYPE_FUNCTION,
            &[ty_va_fn, ty_va_ret, ty_uvec2, ty_u32, ty_bool],
        );
        let mut pc_ops = vec![ty_pc_struct];
        pc_ops.extend(std::iter::repeat_n(
            ty_u32,
            6 + VA_TABLE_SHADER_BINDING_DWORDS as usize,
        ));
        a.emit(OP_TYPE_STRUCT, &pc_ops);
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_struct, STORAGE_CLASS_PUSH_CONSTANT, ty_pc_struct],
        );
        a.emit(
            OP_TYPE_POINTER,
            &[ptr_pc_u32, STORAGE_CLASS_PUSH_CONSTANT, ty_u32],
        );
        a.emit(
            OP_VARIABLE,
            &[ptr_pc_struct, pc_var, STORAGE_CLASS_PUSH_CONSTANT],
        );

        let c_true = a.id();
        let c0 = a.id();
        let c3 = a.id();
        let c4 = a.id();
        let c6 = a.id();
        let c8 = a.id();
        let c31 = a.id();
        let c32 = a.id();
        let c63 = a.id();
        let c_wp = a.id();
        let c_shift_v2 = a.id();
        let c_off_v2 = a.id();
        a.emit(OP_CONSTANT_TRUE, &[ty_bool, c_true]);
        a.emit(OP_CONSTANT, &[ty_u32, c0, 0]);
        a.emit(OP_CONSTANT, &[ty_u32, c3, 3]);
        a.emit(OP_CONSTANT, &[ty_u32, c4, 4]);
        a.emit(OP_CONSTANT, &[ty_u32, c6, 6]);
        a.emit(OP_CONSTANT, &[ty_u32, c8, 8]);
        a.emit(OP_CONSTANT, &[ty_u32, c31, 31]);
        a.emit(OP_CONSTANT, &[ty_u32, c32, 32]);
        a.emit(OP_CONSTANT, &[ty_u32, c63, 63]);
        a.emit(
            OP_CONSTANT,
            &[ty_u32, c_wp, VA_ENTRY_FLAG_WRITE_PROTECTED as u32],
        );
        a.emit(OP_CONSTANT_COMPOSITE, &[ty_uvec2, c_shift_v2, c8, c0]);
        a.emit(OP_CONSTANT_COMPOSITE, &[ty_uvec2, c_off_v2, c4, c0]);

        let va_fn = emit_va_helper_uvec2(
            &mut a, ty_u32, ty_bool, ty_uvec2, ty_va_ret, ty_va_fn, ptr_pc_u32, pc_var, c6, c_wp,
        );

        let lbl_entry = a.id();
        let lbl_loop = a.id();
        a.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_main_fn]);
        a.emit(OP_LABEL, &[lbl_entry]);

        // Load pc[3] and emit the exact `dxil/emit/alu.rs` emulated `v2uint` 64-bit `<< 8`.
        let ac3 = a.id();
        let pc3 = a.id();
        a.emit(OP_ACCESS_CHAIN, &[ptr_pc_u32, ac3, pc_var, c3]);
        a.emit(OP_LOAD, &[ty_u32, pc3, ac3]);

        let zext = a.id();
        let lo_a = a.id();
        let hi_a = a.id();
        let rhs_lo = a.id();
        let s = a.id();
        let s_lo = a.id();
        let neg_s = a.id();
        let inv = a.id();
        let is_zero_lo = a.id();
        let ge32 = a.id();
        let lo_small = a.id();
        let hi_shift = a.id();
        let carry_raw = a.id();
        let carry = a.id();
        let hi_small = a.id();
        let out_lo = a.id();
        let out_hi = a.id();
        let shifted = a.id();

        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, zext, pc3, c0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, lo_a, zext, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, hi_a, zext, 1]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, rhs_lo, c_shift_v2, 0]);
        a.emit(OP_BITWISE_AND, &[ty_u32, s, rhs_lo, c63]);
        a.emit(OP_BITWISE_AND, &[ty_u32, s_lo, s, c31]);
        a.emit(OP_I_SUB, &[ty_u32, neg_s, c32, s_lo]);
        a.emit(OP_BITWISE_AND, &[ty_u32, inv, neg_s, c31]);
        a.emit(OP_I_EQUAL, &[ty_bool, is_zero_lo, s_lo, c0]);
        a.emit(OP_U_GREATER_THAN_EQUAL, &[ty_bool, ge32, s, c32]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, lo_small, lo_a, s_lo]);
        a.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, hi_shift, hi_a, s_lo]);
        a.emit(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, carry_raw, lo_a, inv]);
        a.emit(OP_SELECT, &[ty_u32, carry, is_zero_lo, c0, carry_raw]);
        a.emit(OP_BITWISE_OR, &[ty_u32, hi_small, hi_shift, carry]);
        a.emit(OP_SELECT, &[ty_u32, out_lo, ge32, c0, lo_small]);
        a.emit(OP_SELECT, &[ty_u32, out_hi, ge32, lo_small, hi_small]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, shifted, out_lo, out_hi]);

        // Loop phi + 64-bit OpIAddCarry byte offset + mutating F_va(..., true).
        a.emit(OP_LABEL, &[lbl_loop]);
        let phi_va = a.id();
        let next_va = a.id();
        a.emit(
            OP_PHI,
            &[ty_uvec2, phi_va, shifted, lbl_entry, next_va, lbl_loop],
        );
        let p_lo = a.id();
        let p_hi = a.id();
        let o_lo = a.id();
        let o_hi = a.id();
        let addc = a.id();
        let sum_lo = a.id();
        let sum_c = a.id();
        let sum_hi0 = a.id();
        let sum_hi = a.id();
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, p_lo, phi_va, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, p_hi, phi_va, 1]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, o_lo, c_off_v2, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, o_hi, c_off_v2, 1]);
        a.emit(OP_I_ADD_CARRY, &[ty_carry, addc, p_lo, o_lo]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, sum_lo, addc, 0]);
        a.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, sum_c, addc, 1]);
        a.emit(OP_I_ADD, &[ty_u32, sum_hi0, p_hi, o_hi]);
        a.emit(OP_I_ADD, &[ty_u32, sum_hi, sum_hi0, sum_c]);
        a.emit(OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, next_va, sum_lo, sum_hi]);
        let call = a.id();
        a.emit(
            OP_FUNCTION_CALL,
            &[ty_va_ret, call, va_fn, next_va, c4, c_true],
        );
        a.emit(OP_RETURN, &[]);
        a.emit(OP_FUNCTION_END, &[]);

        let words = a.finish();
        let res = scan_mutating_va_sources(&words, &root_params);
        assert!(res.root_const_va_pairs.is_empty());
        assert_eq!(
            res.root_const_shifted_vas,
            vec![RootConstShiftedVa {
                param: 0,
                dword: 3,
                shift_bits: 8,
            }]
        );
    }
}
