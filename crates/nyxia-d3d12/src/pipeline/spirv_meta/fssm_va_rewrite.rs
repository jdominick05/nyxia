//! Post-emission SPIR-V Guest-VA -> Host-BDA & `gantry_bvh_translate_va` translation pass
//! for unrooted `NOBC+FSSM` compute shaders (`#935`).
//!
//! # Architecture & Domain Separation
//!
//! Reuses `#934`'s exact 8-dword private `PushConstant` VA-table header ABI (`VaTableHeader`
//! appended strictly past every guest `RootParamMeta` member, before any optional trailing
//! `sampler_table` `uvec2`) and `#933`'s `GpuVaTableOwner` submission-gated sync + replay path.
//!
//! - **Zero-op fast path**: Already-rooted FSSM compute modules without unrooted
//!   `PhysicalStorageBuffer` conversions and without a `gantry_bvh_translate_va` hook return
//!   [`FssmVaRewriteOutcome::NoOp`] with zero edits and zero root-signature augmentation.
//! - **Shared `DontInline` VA helper (`F_va`)**: Emitted once per rewritten module (< 2,000 SPIR-V
//!   words, pure 32-bit emulated 64-bit upper-bound binary search, zero `OpStore`, matching `#934`
//!   and verified structurally by `va_table_guard.rs` without `OpName` matching). It calls a
//!   second helper that counts every miss of a non-null address in the record past the sink.
//! - **Unrooted FSSM `OpConvertUToPtr` / `OpBitcast` -> `PhysicalStorageBuffer` sites**:
//!   - Loads (`OpLoad`): `F_va(va, access_bytes, false)` -> `zero_sentinel_bda + (va.lo & 0xFFF0)` on miss.
//!   - Stores (`OpStore`): `F_va(va, access_bytes, true)` -> `sink_sentinel_bda + (va.lo & 0xFFF0)` on miss.
//!   - Atomics (`OpAtomic*`, plus `subword_store_helper` CAS loops): `F_va(va, access_bytes, true)`
//!     -> `OpSelectionMerge` + `OpBranchConditional(valid)` -> execute atomic only when `valid`,
//!     merging `0` / `0.0` via `OpPhi` on miss.
//!   - Shared `gfx10-spv` memory helpers (`guarded_load`, `guarded_store`, `guarded_phys_atomic`,
//!     `subword_load`, `subword_store`, `buffer_load`) called from both rooted and unrooted sites
//!     are cloned on demand so rooted callers keep direct host-BDA access while unrooted callers
//!     translate via `F_va`.
//! - **Gantry BV4 `gantry_bvh_translate_va(guest_va: u64, byte_len: u32) -> u64` hook**:
//!   Replaces the default hook body to call `F_va(split(guest_va), byte_len, false)` and return
//!   `valid ? host_bda_u64 : 0u64`. Returning `0u64` on miss/OOB preserves Gantry BV4's contract
//!   so `bvh_helper` executes zero `PhysicalStorageBuffer` loads and yields `[0xFFFF_FFFF; 4]`.
//! - **Fail-closed guarantee**: Any unhandled, dynamic-stride, or escaping pointer consumer leaves
//!   the module unmodified ([`FssmVaRewriteOutcome::LeftUnrewritten`]) so `psb_analysis` refuses
//!   the dispatch fail-closed.
//! - **Decision 5 (v1 uncached)**: Emits uncached lookups in v1; per-invocation caching is
//!   deferred until live profiling establishes translation lookup cost.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::cmdlist::va_table::{
    VA_ENTRY_FLAG_WRITE_PROTECTED, VA_SENTINEL_OFFSET_MASK_16, VA_TABLE_SHADER_BINDING_DWORDS,
};
use crate::root_sig::RootParamMeta;
use crate::rt_control::{
    FvaSamplePath, VA_MISS_GRANULE_SHIFT, VA_MISS_READ_SLOTS_OFFSET, VA_MISS_RECORD_OFFSET,
    VA_MISS_SLOTS, VA_MISS_WRITE_COUNT_OFFSET, VA_MISS_WRITE_SLOTS_OFFSET, va_site_lines,
};

use super::entry::parse_compute_spirv_meta_with_roots;
use super::parse::{ParsedSpirvModule, parse_spirv_module_for_meta};
use super::provenance::ClauseSet;
use super::psb_analysis::analyze_psb_with_site_plan;
use super::va_table_guard::{
    count_guest_root_block_members, find_verified_telem_atomic_fns, pointee_byte_size,
};

/// Hard SPIR-V word-overhead ceiling for the shared `DontInline` VA->BDA helper (`#935`).
pub const MAX_FSSM_VA_HELPER_WORDS: usize = 2000;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_HEADER_WORDS: usize = 5;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

const OP_LINE: u32 = 8;
const OP_MEMBER_NAME: u32 = 6;
const OP_CAPABILITY: u32 = 17;
const CAPABILITY_INT64: u32 = 11;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT_TRUE: u32 = 41;
const OP_CONSTANT_FALSE: u32 = 42;
const OP_CONSTANT: u32 = 43;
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
const OP_PTR_ACCESS_CHAIN: u32 = 67;
const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u32 = 70;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_DECORATION_GROUP: u32 = 73;
const OP_GROUP_DECORATE: u32 = 74;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;
const OP_VECTOR_SHUFFLE: u32 = 79;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COMPOSITE_INSERT: u32 = 82;
const OP_COPY_OBJECT: u32 = 83;
const OP_U_CONVERT: u32 = 113;
const OP_CONVERT_PTR_TO_U: u32 = 117;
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
const OP_LIFETIME_START: u32 = 256;
const OP_LIFETIME_STOP: u32 = 257;
const OP_ATOMIC_FLAG_TEST_AND_SET: u32 = 318;
const OP_ATOMIC_FLAG_CLEAR: u32 = 319;
const OP_DECORATE_ID: u32 = 332;
const OP_TERMINATE_INVOCATION: u32 = 4416;
const OP_ATOMIC_F_MIN_EXT: u32 = 5614;
const OP_ATOMIC_F_MAX_EXT: u32 = 5615;
const OP_ATOMIC_F_ADD_EXT: u32 = 6035;
const OP_DECORATE_STRING: u32 = 5632;
const OP_MEMBER_DECORATE_STRING: u32 = 5633;

const FUNC_CONTROL_DONT_INLINE: u32 = 2;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PSB: u32 = 5349;
const DECORATION_OFFSET: u32 = 35;
const MEM_ACCESS_ALIGNED: u32 = 2;

const BVH_TRANSLATE_VA_NAME: &str = "gantry_bvh_translate_va";

/// Statistics recorded when [`rewrite_fssm_compute_va_table`] rewrites a compute SPIR-V module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FssmVaRewriteStats {
    /// Exact SPIR-V word count of the emitted shared `DontInline` VA->BDA helper.
    pub helper_words: usize,
    /// Original module word count before rewriting.
    pub original_words: usize,
    /// Rewritten module word count after rewriting.
    pub rewritten_words: usize,
    /// Number of unrooted read-only load sites rewritten.
    pub rewritten_load_sites: usize,
    /// Number of unrooted write-only store sites rewritten.
    pub rewritten_store_sites: usize,
    /// Number of unrooted atomic / CAS-loop sites rewritten.
    pub rewritten_atomic_sites: usize,
    /// Number of shared `gfx10-spv` memory helpers cloned to isolate rooted vs unrooted callers.
    pub cloned_helpers: usize,
    /// `true` when Gantry BV4's `gantry_bvh_translate_va` hook body was replaced.
    pub bvh_hook_replaced: bool,
}

/// Outcome of running [`rewrite_fssm_compute_va_table`] on a compiled FSSM compute SPIR-V module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FssmVaRewriteOutcome {
    /// Module is already rooted and has no `gantry_bvh_translate_va` hook (100% no-op).
    NoOp,
    /// Module contained unrooted PSB conversions that could not all be safely rewritten;
    /// callers keep the unmodified SPIR-V so `psb_analysis` fails closed.
    LeftUnrewritten,
    /// Module was cleanly rewritten and structurally verified (`uses_va_translated_bda == true`,
    /// `uses_unrooted_bda == false`, `uses_unguarded_psb_bitcast == false`).
    Rewritten {
        /// Rewritten Vulkan 1.3 SPIR-V words.
        words: Vec<u32>,
        /// Rewrite overhead and site counts.
        stats: FssmVaRewriteStats,
    },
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

fn is_void_atomic_op(op: u32) -> bool {
    matches!(op, OP_ATOMIC_STORE | OP_ATOMIC_FLAG_CLEAR)
}

fn is_annotation_op(op: u32) -> bool {
    matches!(
        op,
        OP_DECORATE
            | OP_MEMBER_DECORATE
            | OP_DECORATION_GROUP
            | OP_GROUP_DECORATE
            | OP_GROUP_MEMBER_DECORATE
            | OP_DECORATE_ID
            | OP_DECORATE_STRING
            | OP_MEMBER_DECORATE_STRING
    )
}

fn is_terminator_op(op: u32) -> bool {
    matches!(
        op,
        OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_KILL
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
            | OP_TERMINATE_INVOCATION
    )
}

fn inst_has_result_id(op: u32) -> bool {
    // Every SPIR-V instruction inside a function body that defines a result ID has it at
    // `words[2]` (`ops[1]`) except `OpLabel` (at `ops[0]`), `OpExtInst` (at `ops[1]`), etc.
    !matches!(
        op,
        0 /* OpNop */
            | 8 /* OpLine */
            | 317 /* OpNoLine */
            | OP_STORE
            | OP_COPY_MEMORY
            | OP_COPY_MEMORY_SIZED
            | OP_ATOMIC_STORE
            | OP_ATOMIC_FLAG_CLEAR
            | OP_LOOP_MERGE
            | OP_SELECTION_MERGE
            | OP_LABEL
            | OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_KILL
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
            | OP_TERMINATE_INVOCATION
            | 224 /* OpControlBarrier */
            | 225 /* OpMemoryBarrier */
            | 99 /* OpImageWrite */
            | 256 /* OpLifetimeStart */
            | 257 /* OpLifetimeStop */
            | 244 /* OpEmitStreamVertex */
            | 218 /* OpEmitVertex */
            | 219 /* OpEndPrimitive */
            | 5294 /* OpSetMeshOutputsEXT */
            | OP_FUNCTION_END
    )
}

#[inline]
fn encode_inst(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(operands.len() + 1);
    out.push((((operands.len() + 1) as u32) << 16) | (op & 0xFFFF));
    out.extend_from_slice(operands);
    out
}

#[derive(Clone)]
struct RawInst {
    orig_start: usize,
    words: Vec<u32>,
}

impl RawInst {
    #[inline]
    fn opcode(&self) -> u32 {
        self.words[0] & 0xFFFF
    }

    #[inline]
    fn ops(&self) -> &[u32] {
        &self.words[1..]
    }

    #[inline]
    fn ops_mut(&mut self) -> &mut [u32] {
        &mut self.words[1..]
    }

    fn fresh(op: u32, operands: &[u32]) -> Self {
        Self {
            orig_start: usize::MAX,
            words: encode_inst(op, operands),
        }
    }
}

#[derive(Clone)]
struct RawFunc {
    header: RawInst,      // OpFunction
    params: Vec<RawInst>, // OpFunctionParameter*
    body: Vec<RawInst>,   // instructions between params and OpFunctionEnd
    end: RawInst,         // OpFunctionEnd
}

impl RawFunc {
    #[inline]
    fn id(&self) -> u32 {
        self.header.ops()[1]
    }
}

/// What the translate helper needs to count and sample misses.
#[derive(Clone, Copy)]
struct FssmFvaTelemetry {
    telem_lo: usize,
    atomic_fn: u32,
    shader_tag: u32,
}

/// The IDs the telemetry tail of the translate helper uses.
#[derive(Clone, Copy)]
struct FssmFvaTelemetryIds {
    atomic_fn: u32,
    sample_fn: u32,
    ty_u64: u32,
    c_u64_0: u32,
    c_u64_32: u32,
    c_u64_read_miss: u32,
    c_u64_wp_drop: u32,
    c_u64_write_miss: u32,
    c_u64_null_read_miss: u32,
    c_u32_kind_read: u32,
    c_u32_kind_wp: u32,
    c_u32_kind_write: u32,
    c_u32_access_mask: u32,
    c_u32_site_shift: u32,
    m_telem_lo: u32,
    m_telem_hi: u32,
}

/// Compute the exact byte offset where the appended 8-dword private VA-table constants begin
/// past all guest `root_params`, matching `gfx10_spv::spirv::RootBlock::layout`.
fn compute_guest_root_block_byte_end(root_params: &[RootParamMeta]) -> Option<u32> {
    let mut dwords = 0u32;
    for param in root_params {
        match param {
            RootParamMeta::Constants { dword_count, .. } => {
                if *dword_count == 0 {
                    return None;
                }
                dwords = dwords.checked_add(*dword_count)?;
            }
            RootParamMeta::Cbv { .. }
            | RootParamMeta::Srv { .. }
            | RootParamMeta::Uav { .. }
            | RootParamMeta::ResourceHeap
            | RootParamMeta::SamplerHeap => {
                dwords = dwords.checked_next_multiple_of(4)?.checked_add(4)?;
            }
            RootParamMeta::Table { ranges, .. } => {
                let host_ranges = crate::root_sig::coalesce_host_table_ranges(ranges);
                if host_ranges.is_empty() {
                    return None;
                }
                let r_dwords = u32::try_from(host_ranges.len()).ok()?.checked_mul(2)?;
                dwords = dwords.checked_next_multiple_of(2)?.checked_add(r_dwords)?;
            }
        }
    }
    dwords.checked_mul(4)
}

/// Locate Gantry's default `DontInline` `gantry_bvh_translate_va(u64, u32) -> u64` hook function.
fn find_default_bvh_va_hook(
    words: &[u32],
    parsed: &ParsedSpirvModule,
    main_entry_id: u32,
    reachable_fns: &HashSet<u32>,
) -> Option<u32> {
    let is_u32 = |ty: u32| parsed.int32_types.get(&ty) == Some(&0);
    let is_u64 = |ty: u32| parsed.int64_types.get(&ty) == Some(&0);
    let mut found: Option<u32> = None;
    for f in &parsed.funcs {
        if f.id == main_entry_id || !reachable_fns.contains(&f.id) {
            continue;
        }
        if parsed.op_names.get(&f.id).map(String::as_str) != Some(BVH_TRANSLATE_VA_NAME) {
            continue;
        }
        if (f.func_control & FUNC_CONTROL_DONT_INLINE) == 0 {
            continue;
        }
        if f.params.len() != 2
            || !is_u64(f.return_type)
            || !is_u64(f.params[0].0)
            || !is_u32(f.params[1].0)
        {
            continue;
        }
        // Must be Gantry's pure read-only default stub (no memory ops, no PSB conversions).
        let is_pure_stub = f.insts.iter().all(|inst| {
            let ops = inst.ops(words);
            !matches!(
                inst.opcode,
                OP_LOAD
                    | OP_STORE
                    | OP_COPY_MEMORY
                    | OP_COPY_MEMORY_SIZED
                    | OP_CONVERT_U_TO_PTR
                    | OP_FUNCTION_CALL
            ) && !is_atomic_op(inst.opcode)
                && !(inst.opcode == OP_BITCAST
                    && ops.len() == 3
                    && parsed.psb_ptr_types.contains(&ops[0]))
        });
        if !is_pure_stub {
            continue;
        }
        if found.is_some() {
            return None; // ambiguous
        }
        found = Some(f.id);
    }
    found
}

/// Collect `OpConvertUToPtr` result IDs inside `func` whose address derives solely from a call
/// to `bvh_hook_fn_id` plus bounded constant/select/uconvert/add arithmetic (i.e. Gantry BV4
/// `bvh_helper`'s `bvh_phys_load` sites, which are already translated by `bvh_hook_fn_id`).
fn collect_bvh_hook_derived_converts(
    words: &[u32],
    func: &super::parse::SpirvFunc,
    parsed: &ParsedSpirvModule,
    bvh_hook_fn_id: u32,
) -> HashSet<u32> {
    let mut hook_derived: HashSet<u32> = HashSet::new();
    for inst in &func.insts {
        let ops = inst.ops(words);
        if inst.opcode == OP_FUNCTION_CALL && ops.len() == 5 && ops[2] == bvh_hook_fn_id {
            hook_derived.insert(ops[1]);
        }
    }
    if hook_derived.is_empty() {
        return HashSet::new();
    }
    let mut changed = true;
    while changed {
        changed = false;
        for inst in &func.insts {
            let ops = inst.ops(words);
            match inst.opcode {
                OP_COPY_OBJECT if ops.len() == 3 && hook_derived.contains(&ops[2]) => {
                    changed |= hook_derived.insert(ops[1]);
                }
                OP_I_ADD
                    if ops.len() == 4
                        && (hook_derived.contains(&ops[2]) || hook_derived.contains(&ops[3])) =>
                {
                    changed |= hook_derived.insert(ops[1]);
                }
                _ => {}
            }
        }
    }
    let mut converts = HashSet::new();
    for inst in &func.insts {
        let ops = inst.ops(words);
        if inst.opcode == OP_CONVERT_U_TO_PTR
            && ops.len() == 3
            && parsed.psb_ptr_types.contains(&ops[0])
            && hook_derived.contains(&ops[2])
        {
            converts.insert(ops[1]);
        }
    }
    converts
}

/// Universal SPIR-V maximum ID bound (`4_194_303`).
const SPIRV_MAX_ID_BOUND: u32 = 0x003F_FFFF;
/// Minimum free ID headroom required before starting a rewrite.
const MIN_SPIRV_ID_HEADROOM: u32 = 65_536;

/// Mutable SPIR-V module editor preserving strict SPIR-V 1.6 section ordering.
struct SpirvEditor {
    header: [u32; 5],
    next_id: u32,
    id_overflow: bool,
    pre_annot: Vec<RawInst>,
    annots: Vec<RawInst>,
    types_consts_vars: Vec<RawInst>,
    funcs: Vec<RawFunc>,
    // Cached / lazily created type & constant IDs
    ty_bool: u32,
    ty_u32: u32,
    ty_u64: Option<u32>,
    ty_v2u32: u32,
    ty_v4u32: u32,
    ty_carry: u32,
    ty_va_result: u32,
    ty_va_fn: u32,
    ptr_pc_u32: u32,
    ptr_psb_v4u32: u32,
    c_bool_false: u32,
    c_bool_true: u32,
    u32_consts: HashMap<u32, u32>,
    u64_consts: HashMap<u64, u32>,
    zero_consts_by_ty: HashMap<u32, u32>,
    // Type metadata mirrored for rewriting
    int_types: HashMap<u32, (u32, u32)>,
    float_types: HashMap<u32, u32>,
    vec_types: HashMap<u32, (u32, u32)>,
    array_elem_types: HashMap<u32, u32>,
    struct_members: HashMap<u32, Vec<u32>>,
    member_offsets: HashMap<(u32, u32), u32>,
    array_strides: HashMap<u32, u32>,
    ptr_types: HashMap<u32, (u32, u32)>,
    psb_ptr_types: HashSet<u32>,
    const_u32_vals: HashMap<u32, u32>,
}

impl SpirvEditor {
    fn from_words(words: &[u32], parsed: &ParsedSpirvModule) -> Option<Self> {
        if words.len() < SPIRV_HEADER_WORDS || words[0] != SPIRV_MAGIC {
            return None;
        }
        let header = [words[0], words[1], words[2], words[3], words[4]];
        let max_initial_id = SPIRV_MAX_ID_BOUND.saturating_sub(MIN_SPIRV_ID_HEADROOM);
        if words[3] >= max_initial_id {
            return None;
        }
        let mut next_id = words[3].max(1);

        let mut pre_annot: Vec<RawInst> = Vec::new();
        let mut annots: Vec<RawInst> = Vec::new();
        let mut types_consts_vars: Vec<RawInst> = Vec::new();
        let mut funcs: Vec<RawFunc> = Vec::new();
        let mut cur_func: Option<RawFunc> = None;
        let mut array_elem_types: HashMap<u32, u32> = HashMap::new();

        // Phase: 0 = pre_annot, 1 = annots, 2 = types/consts/vars, 3 = funcs
        let mut phase = 0u8;
        let mut at = SPIRV_HEADER_WORDS;
        while at < words.len() {
            let hdr = words[at];
            let wc = (hdr >> 16) as usize;
            let op = hdr & 0xFFFF;
            let end = at.checked_add(wc)?;
            if wc == 0 || end > words.len() {
                return None;
            }
            let raw = RawInst {
                orig_start: at,
                words: words[at..end].to_vec(),
            };
            let ops = &words[at + 1..end];

            // Track maximum ID defensively across actual ID-defining instructions only (never
            // literal-string opcodes like `OpExtension` or `OpName`).
            if cur_func.is_some() {
                if op == OP_LABEL && !ops.is_empty() {
                    next_id = next_id.max(ops[0].saturating_add(1));
                } else if ops.len() >= 2 && inst_has_result_id(op) {
                    next_id = next_id.max(ops[1].saturating_add(1));
                }
            } else if matches!(
                op,
                11 /* OpExtInstImport */
                    | 19..=39 /* OpType* */
            ) && !ops.is_empty()
            {
                next_id = next_id.max(ops[0].saturating_add(1));
            } else if matches!(
                op,
                1 /* OpUndef */
                    | 41
                    ..=52 /* OpConstant* / OpSpecConstant* */
                    | OP_FUNCTION
                    | 59 /* OpVariable */
            ) && ops.len() >= 2
            {
                next_id = next_id.max(ops[1].saturating_add(1));
            }

            if op == OP_FUNCTION {
                if cur_func.is_some() {
                    return None;
                }
                phase = 3;
                cur_func = Some(RawFunc {
                    header: raw,
                    params: Vec::new(),
                    body: Vec::new(),
                    end: RawInst::fresh(OP_FUNCTION_END, &[]),
                });
            } else if op == OP_FUNCTION_END {
                let mut f = cur_func.take()?;
                f.end = raw;
                funcs.push(f);
            } else if let Some(ref mut f) = cur_func {
                if op == OP_FUNCTION_PARAMETER {
                    f.params.push(raw);
                } else {
                    f.body.push(raw);
                }
            } else {
                if matches!(op, OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY) && ops.len() >= 2 {
                    array_elem_types.insert(ops[0], ops[1]);
                }
                if is_annotation_op(op) {
                    if phase < 1 {
                        phase = 1;
                    }
                    annots.push(raw);
                } else if phase >= 1
                    || matches!(
                        op,
                        19..=52 | 59 /* OpType*, OpConstant*, OpSpecConstant*, OpVariable */
                            | 1 /* OpUndef */
                    )
                {
                    phase = 2;
                    types_consts_vars.push(raw);
                } else {
                    pre_annot.push(raw);
                }
            }
            at = end;
        }
        if cur_func.is_some() || next_id >= max_initial_id {
            return None;
        }

        // Collect existing u32 / u64 / bool constants & key types.
        let existing_bool = parsed.bool_types.iter().copied().next();
        let existing_u32 = parsed
            .int32_types
            .iter()
            .find_map(|(&id, &s)| (s == 0).then_some(id));
        let existing_u64 = parsed
            .int64_types
            .iter()
            .find_map(|(&id, &s)| (s == 0).then_some(id));

        let mut u32_consts: HashMap<u32, u32> = HashMap::new();
        let mut const_u32_vals: HashMap<u32, u32> = HashMap::new();
        let mut zero_consts_by_ty: HashMap<u32, u32> = HashMap::new();
        for (&cid, &(ty, val)) in &parsed.const_u32_words {
            if parsed.int32_types.contains_key(&ty) {
                const_u32_vals.insert(cid, val);
                if parsed.int32_types.get(&ty) == Some(&0) {
                    u32_consts
                        .entry(val)
                        .and_modify(|cur| *cur = (*cur).min(cid))
                        .or_insert(cid);
                }
            }
            if val == 0 {
                zero_consts_by_ty
                    .entry(ty)
                    .and_modify(|cur| *cur = (*cur).min(cid))
                    .or_insert(cid);
            }
        }
        let mut u64_consts: HashMap<u64, u32> = HashMap::new();
        for (&cid, &(ty, val)) in &parsed.const_u64_words {
            if parsed.int64_types.get(&ty) == Some(&0) {
                u64_consts
                    .entry(val)
                    .and_modify(|cur| *cur = (*cur).min(cid))
                    .or_insert(cid);
            }
            if val == 0 {
                zero_consts_by_ty
                    .entry(ty)
                    .and_modify(|cur| *cur = (*cur).min(cid))
                    .or_insert(cid);
            }
        }
        for inst in &types_consts_vars {
            let op = inst.opcode();
            let ops = inst.ops();
            if op == OP_CONSTANT_NULL && ops.len() == 2 {
                zero_consts_by_ty.entry(ops[0]).or_insert(ops[1]);
            } else if op == OP_CONSTANT && ops.len() >= 3 && ops[2..].iter().all(|&w| w == 0) {
                zero_consts_by_ty.entry(ops[0]).or_insert(ops[1]);
            }
        }

        let mut editor = Self {
            header,
            next_id,
            id_overflow: false,
            pre_annot,
            annots,
            types_consts_vars,
            funcs,
            ty_bool: 0,
            ty_u32: 0,
            ty_u64: existing_u64,
            ty_v2u32: 0,
            ty_v4u32: 0,
            ty_carry: 0,
            ty_va_result: 0,
            ty_va_fn: 0,
            ptr_pc_u32: 0,
            ptr_psb_v4u32: 0,
            c_bool_false: 0,
            c_bool_true: 0,
            u32_consts,
            u64_consts,
            zero_consts_by_ty,
            int_types: parsed.int_types.clone(),
            float_types: parsed.float_types.clone(),
            vec_types: parsed.vec_types.clone(),
            array_elem_types,
            struct_members: parsed.struct_members.clone(),
            member_offsets: parsed.member_offsets.clone(),
            array_strides: parsed.array_strides.clone(),
            ptr_types: parsed.ptr_types.clone(),
            psb_ptr_types: parsed.psb_ptr_types.clone(),
            const_u32_vals,
        };

        // Ensure core scalar/vector/pointer/struct types and bool constants exist.
        editor.ty_bool = existing_bool.unwrap_or_else(|| {
            let id = editor.alloc();
            editor
                .types_consts_vars
                .push(RawInst::fresh(OP_TYPE_BOOL, &[id]));
            id
        });
        editor.ty_u32 = existing_u32.unwrap_or_else(|| {
            let id = editor.alloc();
            editor
                .types_consts_vars
                .push(RawInst::fresh(OP_TYPE_INT, &[id, 32, 0]));
            editor.int_types.insert(id, (32, 0));
            id
        });
        let ty_u32 = editor.ty_u32;
        editor.ty_v2u32 = parsed
            .vec_types
            .iter()
            .find_map(|(&id, &(e, c))| (e == ty_u32 && c == 2).then_some(id))
            .unwrap_or_else(|| {
                let id = editor.alloc();
                editor
                    .types_consts_vars
                    .push(RawInst::fresh(OP_TYPE_VECTOR, &[id, ty_u32, 2]));
                editor.vec_types.insert(id, (ty_u32, 2));
                id
            });
        editor.ty_v4u32 = parsed
            .vec_types
            .iter()
            .find_map(|(&id, &(e, c))| (e == ty_u32 && c == 4).then_some(id))
            .unwrap_or_else(|| {
                let id = editor.alloc();
                editor
                    .types_consts_vars
                    .push(RawInst::fresh(OP_TYPE_VECTOR, &[id, ty_u32, 4]));
                editor.vec_types.insert(id, (ty_u32, 4));
                id
            });
        editor.ptr_pc_u32 = parsed
            .ptr_types
            .iter()
            .find_map(|(&id, &(sc, p))| (sc == SC_PUSH_CONSTANT && p == ty_u32).then_some(id))
            .unwrap_or_else(|| {
                let id = editor.alloc();
                editor.types_consts_vars.push(RawInst::fresh(
                    OP_TYPE_POINTER,
                    &[id, SC_PUSH_CONSTANT, ty_u32],
                ));
                editor.ptr_types.insert(id, (SC_PUSH_CONSTANT, ty_u32));
                id
            });
        let ty_v4u32 = editor.ty_v4u32;
        editor.ptr_psb_v4u32 = parsed
            .ptr_types
            .iter()
            .find_map(|(&id, &(sc, p))| (sc == SC_PSB && p == ty_v4u32).then_some(id))
            .unwrap_or_else(|| {
                let id = editor.alloc();
                editor
                    .types_consts_vars
                    .push(RawInst::fresh(OP_TYPE_POINTER, &[id, SC_PSB, ty_v4u32]));
                editor.ptr_types.insert(id, (SC_PSB, ty_v4u32));
                editor.psb_ptr_types.insert(id);
                id
            });

        // Fresh undecorated carry struct `{ u32, u32 }`, result struct `{ uvec2, bool }`,
        // and `F_va` function type `(uvec2, u32, bool) -> { uvec2, bool }`.
        editor.ty_carry = editor.alloc();
        editor.types_consts_vars.push(RawInst::fresh(
            OP_TYPE_STRUCT,
            &[editor.ty_carry, ty_u32, ty_u32],
        ));
        editor.ty_va_result = editor.alloc();
        editor.types_consts_vars.push(RawInst::fresh(
            OP_TYPE_STRUCT,
            &[editor.ty_va_result, editor.ty_v2u32, editor.ty_bool],
        ));
        editor.ty_va_fn = editor.alloc();
        editor.types_consts_vars.push(RawInst::fresh(
            OP_TYPE_FUNCTION,
            &[
                editor.ty_va_fn,
                editor.ty_va_result,
                editor.ty_v2u32,
                ty_u32,
                editor.ty_bool,
            ],
        ));

        editor.c_bool_false = parsed
            .const_false_ids
            .iter()
            .copied()
            .next()
            .unwrap_or_else(|| {
                let id = editor.alloc();
                editor
                    .types_consts_vars
                    .push(RawInst::fresh(OP_CONSTANT_FALSE, &[editor.ty_bool, id]));
                id
            });
        editor.c_bool_true = parsed
            .const_true_ids
            .iter()
            .copied()
            .next()
            .unwrap_or_else(|| {
                let id = editor.alloc();
                editor
                    .types_consts_vars
                    .push(RawInst::fresh(OP_CONSTANT_TRUE, &[editor.ty_bool, id]));
                id
            });

        Some(editor)
    }

    #[inline]
    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        if let Some(next) = self.next_id.checked_add(1)
            && next <= SPIRV_MAX_ID_BOUND
        {
            self.next_id = next;
        } else {
            self.id_overflow = true;
        }
        id
    }

    fn get_u32_const(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            return id;
        }
        let id = self.alloc();
        self.types_consts_vars
            .push(RawInst::fresh(OP_CONSTANT, &[self.ty_u32, id, val]));
        self.u32_consts.insert(val, id);
        self.const_u32_vals.insert(id, val);
        if val == 0 {
            self.zero_consts_by_ty.entry(self.ty_u32).or_insert(id);
        }
        id
    }

    fn ensure_u64_type(&mut self) -> u32 {
        if let Some(id) = self.ty_u64 {
            return id;
        }
        let has_int64_cap = self
            .pre_annot
            .iter()
            .any(|inst| inst.opcode() == OP_CAPABILITY && inst.ops() == [CAPABILITY_INT64]);
        if !has_int64_cap {
            let insert_pos = self
                .pre_annot
                .iter()
                .take_while(|inst| inst.opcode() == OP_CAPABILITY)
                .count();
            self.pre_annot.insert(
                insert_pos,
                RawInst::fresh(OP_CAPABILITY, &[CAPABILITY_INT64]),
            );
        }
        let id = self.alloc();
        self.types_consts_vars
            .push(RawInst::fresh(OP_TYPE_INT, &[id, 64, 0]));
        self.int_types.insert(id, (64, 0));
        self.ty_u64 = Some(id);
        id
    }

    fn ensure_ptr_psb_u32(&mut self) -> u32 {
        let ty_u32 = self.ty_u32;
        if let Some(&id) = self
            .ptr_types
            .iter()
            .find_map(|(id, &(sc, p))| (sc == SC_PSB && p == ty_u32).then_some(id))
        {
            return id;
        }
        let id = self.alloc();
        self.types_consts_vars
            .push(RawInst::fresh(OP_TYPE_POINTER, &[id, SC_PSB, ty_u32]));
        self.ptr_types.insert(id, (SC_PSB, ty_u32));
        self.psb_ptr_types.insert(id);
        id
    }

    /// Emit one `DontInline` `guarded_phys_atomic_helper(u64 addr, u32 val, bool allowed) -> u32`
    /// matching Gantry's Device(1)/Relaxed(0) `OpAtomicIAdd` helper when the module does not
    /// already contain one (e.g. non-BVH FSSM compute shaders with `NYXIA_RT_BVH_TELEMETRY=1`).
    /// `M(rec: uvec2, granule: u32, is_write: bool, miss: bool) -> u32`, the body of the DXIL
    /// emitter's `emit_va_miss_helper`: when `miss`, count the access in the miss record at `rec`
    /// and store the region it missed.
    fn emit_va_miss_helper_fn(&mut self) -> u32 {
        let ty_u32 = self.ty_u32;
        let ty_v2u32 = self.ty_v2u32;
        let ty_bool = self.ty_bool;
        let ty_carry = self.ty_carry;
        let ptr_psb_u32 = self.ensure_ptr_psb_u32();
        let zero = self.get_u32_const(0);
        let one = self.get_u32_const(1);
        let two = self.get_u32_const(2);
        let write_count = self.get_u32_const(VA_MISS_WRITE_COUNT_OFFSET);
        let slot_mask = self.get_u32_const(VA_MISS_SLOTS - 1);
        let read_slots = self.get_u32_const(VA_MISS_READ_SLOTS_OFFSET);
        let write_slots = self.get_u32_const(VA_MISS_WRITE_SLOTS_OFFSET);
        let ty_fn = self.ensure_fn_type(ty_u32, &[ty_v2u32, ty_u32, ty_bool, ty_bool]);

        let fn_id = self.alloc();
        let p_rec = self.alloc();
        let p_granule = self.alloc();
        let p_is_write = self.alloc();
        let p_miss = self.alloc();
        let lbl_entry = self.alloc();
        let lbl_count = self.alloc();
        let lbl_done = self.alloc();

        let mut body = vec![
            RawInst::fresh(OP_LABEL, &[lbl_entry]),
            RawInst::fresh(OP_SELECTION_MERGE, &[lbl_done, 0]),
            RawInst::fresh(OP_BRANCH_CONDITIONAL, &[p_miss, lbl_count, lbl_done]),
            RawInst::fresh(OP_LABEL, &[lbl_count]),
        ];
        let value = |ed: &mut Self, body: &mut Vec<RawInst>, op: u32, ty: u32, args: &[u32]| {
            let id = ed.alloc();
            let mut operands = vec![ty, id];
            operands.extend_from_slice(args);
            body.push(RawInst::fresh(op, &operands));
            id
        };
        let rec_lo = value(self, &mut body, OP_COMPOSITE_EXTRACT, ty_u32, &[p_rec, 0]);
        let rec_hi = value(self, &mut body, OP_COMPOSITE_EXTRACT, ty_u32, &[p_rec, 1]);
        // A `u32` pointer to `rec + off`.
        let at = |ed: &mut Self, body: &mut Vec<RawInst>, off: u32| {
            let sum = value(ed, body, OP_I_ADD_CARRY, ty_carry, &[rec_lo, off]);
            let lo = value(ed, body, OP_COMPOSITE_EXTRACT, ty_u32, &[sum, 0]);
            let carry = value(ed, body, OP_COMPOSITE_EXTRACT, ty_u32, &[sum, 1]);
            let hi = value(ed, body, OP_I_ADD, ty_u32, &[rec_hi, carry]);
            let addr = value(ed, body, OP_COMPOSITE_CONSTRUCT, ty_v2u32, &[lo, hi]);
            value(ed, body, OP_BITCAST, ptr_psb_u32, &[addr])
        };
        let counter_off = value(
            self,
            &mut body,
            OP_SELECT,
            ty_u32,
            &[p_is_write, write_count, zero],
        );
        let counter = at(self, &mut body, counter_off);
        // Device scope, relaxed.
        value(
            self,
            &mut body,
            OP_ATOMIC_I_ADD,
            ty_u32,
            &[counter, one, zero, one],
        );
        let slot = value(
            self,
            &mut body,
            OP_BITWISE_AND,
            ty_u32,
            &[p_granule, slot_mask],
        );
        let slot_bytes = value(self, &mut body, OP_SHIFT_LEFT_LOGICAL, ty_u32, &[slot, two]);
        let array = value(
            self,
            &mut body,
            OP_SELECT,
            ty_u32,
            &[p_is_write, write_slots, read_slots],
        );
        let slot_off = value(self, &mut body, OP_I_ADD, ty_u32, &[array, slot_bytes]);
        let slot_ptr = at(self, &mut body, slot_off);
        body.push(RawInst::fresh(
            OP_STORE,
            &[slot_ptr, p_granule, MEM_ACCESS_ALIGNED, 4],
        ));
        body.push(RawInst::fresh(OP_BRANCH, &[lbl_done]));
        body.push(RawInst::fresh(OP_LABEL, &[lbl_done]));
        body.push(RawInst::fresh(OP_RETURN_VALUE, &[zero]));

        self.funcs.insert(
            0,
            RawFunc {
                header: RawInst::fresh(
                    OP_FUNCTION,
                    &[ty_u32, fn_id, FUNC_CONTROL_DONT_INLINE, ty_fn],
                ),
                params: vec![
                    RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_v2u32, p_rec]),
                    RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_u32, p_granule]),
                    RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_bool, p_is_write]),
                    RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_bool, p_miss]),
                ],
                body,
                end: RawInst::fresh(OP_FUNCTION_END, &[]),
            },
        );
        fn_id
    }

    fn emit_telem_atomic_helper_fn(&mut self) -> u32 {
        let ty_u32 = self.ty_u32;
        let ty_u64 = self.ensure_u64_type();
        let ty_bool = self.ty_bool;
        let ptr_psb_u32 = self.ensure_ptr_psb_u32();
        let c_u32_0 = self.get_u32_const(0);
        let c_u32_1 = self.get_u32_const(1);

        let ty_fn = self.ensure_fn_type(ty_u32, &[ty_u64, ty_u32, ty_bool]);

        let fn_id = self.alloc();
        let p_addr = self.alloc();
        let p_val = self.alloc();
        let p_allowed = self.alloc();
        let lbl_entry = self.alloc();
        let lbl_op = self.alloc();
        let lbl_merge = self.alloc();
        let ptr_id = self.alloc();
        let old_id = self.alloc();
        let res_id = self.alloc();

        let body = vec![
            RawInst::fresh(OP_LABEL, &[lbl_entry]),
            RawInst::fresh(OP_SELECTION_MERGE, &[lbl_merge, 0]),
            RawInst::fresh(OP_BRANCH_CONDITIONAL, &[p_allowed, lbl_op, lbl_merge]),
            RawInst::fresh(OP_LABEL, &[lbl_op]),
            RawInst::fresh(OP_CONVERT_U_TO_PTR, &[ptr_psb_u32, ptr_id, p_addr]),
            RawInst::fresh(
                OP_ATOMIC_I_ADD,
                &[ty_u32, old_id, ptr_id, c_u32_1, c_u32_0, p_val],
            ),
            RawInst::fresh(OP_BRANCH, &[lbl_merge]),
            RawInst::fresh(OP_LABEL, &[lbl_merge]),
            RawInst::fresh(
                OP_PHI,
                &[ty_u32, res_id, old_id, lbl_op, c_u32_0, lbl_entry],
            ),
            RawInst::fresh(OP_RETURN_VALUE, &[res_id]),
        ];

        let raw_func = RawFunc {
            header: RawInst::fresh(
                OP_FUNCTION,
                &[ty_u32, fn_id, FUNC_CONTROL_DONT_INLINE, ty_fn],
            ),
            params: vec![
                RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_u64, p_addr]),
                RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_u32, p_val]),
                RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_bool, p_allowed]),
            ],
            body,
            end: RawInst::fresh(OP_FUNCTION_END, &[]),
        };
        self.funcs.insert(0, raw_func);
        fn_id
    }

    /// The `OpTypeFunction` for `ret (params..)`, reusing one the module already has: SPIR-V
    /// forbids declaring a non-aggregate type twice.
    fn ensure_fn_type(&mut self, ret: u32, params: &[u32]) -> u32 {
        let existing = self.types_consts_vars.iter().find_map(|inst| {
            let ops = inst.ops();
            (inst.opcode() == OP_TYPE_FUNCTION
                && ops.len() == params.len() + 2
                && ops[1] == ret
                && ops[2..] == *params)
                .then(|| ops[0])
        });
        if let Some(id) = existing {
            return id;
        }
        let id = self.alloc();
        let mut ops = vec![id, ret];
        ops.extend_from_slice(params);
        self.types_consts_vars
            .push(RawInst::fresh(OP_TYPE_FUNCTION, &ops));
        id
    }

    /// Emit the FSSM path's missed-VA sample writer: the DXIL one instruction for instruction
    /// (`va_table_guard` matches it exactly), writing to the FSSM rings.
    fn emit_fva_miss_sample_helper_fn(&mut self, shader_tag: u32) -> Option<u32> {
        let rings = crate::rt_control::FvaSamplePath::Fssm
            .rings(crate::rt_control::fva_sample_bucket(shader_tag));
        let ty_u64 = self.ensure_u64_type();
        let ptr_psb_u32 = self.ensure_ptr_psb_u32();
        let ty_u32 = self.ty_u32;
        let ty_bool = self.ty_bool;
        let c_u32_0 = self.get_u32_const(0);
        let c_u32_1 = self.get_u32_const(1);
        let c_u32_slots =
            self.get_u32_const(u32::try_from(crate::rt_control::FVA_TELEMETRY_SUBRING_COUNT).ok()?);
        let c_u32_28 = self.get_u32_const(28);
        let c_u32_tag = self.get_u32_const(shader_tag);
        let c_u64_4 = self.get_u64_const(4)?;
        let c_u64_8 = self.get_u64_const(8)?;
        let c_u64_12 = self.get_u64_const(12)?;
        let c_read_cursor = self.get_u64_const(rings.read_cursor)?;
        let c_write_cursor = self.get_u64_const(rings.write_cursor)?;
        let c_read_base = self.get_u64_const(rings.read_base)?;
        let c_write_base = self.get_u64_const(rings.write_base)?;
        let ty_fn = self.ensure_fn_type(ty_u32, &[ty_u64, ty_u32, ty_u32, ty_u32, ty_bool]);

        let fn_id = self.alloc();
        let [p_bda, p_va_lo, p_va_hi, p_kind_access, p_cond] =
            std::array::from_fn(|_| self.alloc());
        let [lbl_entry, lbl_do, lbl_write, lbl_inner, lbl_merge] =
            std::array::from_fn(|_| self.alloc());
        let [
            kind_bits,
            is_read,
            cursor_off,
            cursor_addr,
            cursor_ptr,
            slot,
            in_ring,
        ] = std::array::from_fn(|_| self.alloc());
        let [slot64, slot_off, ring_base, base_off, base_addr] =
            std::array::from_fn(|_| self.alloc());
        let [ptr0, addr1, ptr1, addr2, ptr2, addr3, ptr3] = std::array::from_fn(|_| self.alloc());

        let mut body = vec![
            RawInst::fresh(OP_LABEL, &[lbl_entry]),
            RawInst::fresh(OP_SELECTION_MERGE, &[lbl_merge, 0]),
            RawInst::fresh(OP_BRANCH_CONDITIONAL, &[p_cond, lbl_do, lbl_merge]),
            RawInst::fresh(OP_LABEL, &[lbl_do]),
            RawInst::fresh(
                OP_SHIFT_RIGHT_LOGICAL,
                &[ty_u32, kind_bits, p_kind_access, c_u32_28],
            ),
            RawInst::fresh(OP_I_EQUAL, &[ty_bool, is_read, kind_bits, c_u32_1]),
            RawInst::fresh(
                OP_SELECT,
                &[ty_u64, cursor_off, is_read, c_read_cursor, c_write_cursor],
            ),
            RawInst::fresh(OP_I_ADD, &[ty_u64, cursor_addr, p_bda, cursor_off]),
            RawInst::fresh(OP_CONVERT_U_TO_PTR, &[ptr_psb_u32, cursor_ptr, cursor_addr]),
            RawInst::fresh(
                OP_ATOMIC_I_ADD,
                &[ty_u32, slot, cursor_ptr, c_u32_1, c_u32_0, c_u32_1],
            ),
            RawInst::fresh(OP_U_LESS_THAN, &[ty_bool, in_ring, slot, c_u32_slots]),
            RawInst::fresh(OP_SELECTION_MERGE, &[lbl_inner, 0]),
            RawInst::fresh(OP_BRANCH_CONDITIONAL, &[in_ring, lbl_write, lbl_inner]),
            RawInst::fresh(OP_LABEL, &[lbl_write]),
            RawInst::fresh(OP_U_CONVERT, &[ty_u64, slot64, slot]),
            RawInst::fresh(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, slot_off, slot64, c_u64_4]),
            RawInst::fresh(
                OP_SELECT,
                &[ty_u64, ring_base, is_read, c_read_base, c_write_base],
            ),
            RawInst::fresh(OP_I_ADD, &[ty_u64, base_off, ring_base, slot_off]),
            RawInst::fresh(OP_I_ADD, &[ty_u64, base_addr, p_bda, base_off]),
            RawInst::fresh(OP_CONVERT_U_TO_PTR, &[ptr_psb_u32, ptr0, base_addr]),
            RawInst::fresh(OP_STORE, &[ptr0, p_va_lo, MEM_ACCESS_ALIGNED, 4]),
        ];
        for (addr, ptr, offset, value) in [
            (addr1, ptr1, c_u64_4, p_va_hi),
            (addr2, ptr2, c_u64_8, p_kind_access),
            (addr3, ptr3, c_u64_12, c_u32_tag),
        ] {
            body.push(RawInst::fresh(OP_I_ADD, &[ty_u64, addr, base_addr, offset]));
            body.push(RawInst::fresh(
                OP_CONVERT_U_TO_PTR,
                &[ptr_psb_u32, ptr, addr],
            ));
            body.push(RawInst::fresh(
                OP_STORE,
                &[ptr, value, MEM_ACCESS_ALIGNED, 4],
            ));
        }
        body.extend([
            RawInst::fresh(OP_BRANCH, &[lbl_inner]),
            RawInst::fresh(OP_LABEL, &[lbl_inner]),
            RawInst::fresh(OP_BRANCH, &[lbl_merge]),
            RawInst::fresh(OP_LABEL, &[lbl_merge]),
            RawInst::fresh(OP_RETURN_VALUE, &[c_u32_0]),
        ]);

        let raw_func = RawFunc {
            header: RawInst::fresh(
                OP_FUNCTION,
                &[ty_u32, fn_id, FUNC_CONTROL_DONT_INLINE, ty_fn],
            ),
            params: vec![
                RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_u64, p_bda]),
                RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_u32, p_va_lo]),
                RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_u32, p_va_hi]),
                RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_u32, p_kind_access]),
                RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_bool, p_cond]),
            ],
            body,
            end: RawInst::fresh(OP_FUNCTION_END, &[]),
        };
        self.funcs.insert(0, raw_func);
        Some(fn_id)
    }

    /// Append each translate-helper call's site number as its fourth argument, numbering in module
    /// order. Returns the site count and a description of the first sites.
    fn number_va_sites(&mut self, va_fn_id: u32, hook_fn_id: Option<u32>) -> (usize, Vec<String>) {
        let mut sites = 0usize;
        let mut listed: Vec<String> = Vec::new();
        for f_idx in 0..self.funcs.len() {
            let func_id = self.funcs[f_idx].id();
            let mut blocks = 0usize;
            for i in 0..self.funcs[f_idx].body.len() {
                let inst = &self.funcs[f_idx].body[i];
                if inst.opcode() == OP_LABEL {
                    blocks += 1;
                    continue;
                }
                if !(inst.opcode() == OP_FUNCTION_CALL
                    && inst.ops().len() == 6
                    && inst.ops()[2] == va_fn_id)
                {
                    continue;
                }
                let mut ops = inst.ops().to_vec();
                sites += 1;
                if sites <= crate::rt_control::MAX_LOGGED_VA_SITES {
                    listed.push(if Some(func_id) == hook_fn_id {
                        // Its width is the hook's run-time `byte_len`.
                        format!("{sites}:r@bvh_hook")
                    } else {
                        let direction = if ops[5] == self.c_bool_true { 'w' } else { 'r' };
                        let bytes = self.const_u32_vals.get(&ops[4]).copied().unwrap_or(0);
                        let block = blocks.saturating_sub(1);
                        format!("{sites}:{direction}{bytes}@%{func_id}.bb{block}")
                    });
                }
                let site = u32::try_from(sites)
                    .unwrap_or(u32::MAX)
                    .min(crate::rt_control::FVA_SAMPLE_SITE_MAX);
                ops.push(self.get_u32_const(site));
                self.funcs[f_idx].body[i] = RawInst::fresh(OP_FUNCTION_CALL, &ops);
            }
        }
        (sites, listed)
    }

    fn get_u64_const(&mut self, val: u64) -> Option<u32> {
        let ty_u64 = self.ty_u64?;
        if let Some(&id) = self.u64_consts.get(&val) {
            return Some(id);
        }
        let id = self.alloc();
        self.types_consts_vars.push(RawInst::fresh(
            OP_CONSTANT,
            &[ty_u64, id, val as u32, (val >> 32) as u32],
        ));
        self.u64_consts.insert(val, id);
        if val == 0 {
            self.zero_consts_by_ty.entry(ty_u64).or_insert(id);
        }
        Some(id)
    }

    fn get_zero_const_for_type(&mut self, ty: u32) -> u32 {
        if let Some(&id) = self.zero_consts_by_ty.get(&ty) {
            return id;
        }
        let id = self.alloc();
        self.types_consts_vars
            .push(RawInst::fresh(OP_CONSTANT_NULL, &[ty, id]));
        self.zero_consts_by_ty.insert(ty, id);
        id
    }

    fn psb_ptr_elem_bytes(&self, ptr_ty: u32) -> Option<u32> {
        let &(sc, pointee) = self.ptr_types.get(&ptr_ty)?;
        if sc != SC_PSB {
            return None;
        }
        pointee_byte_size(
            pointee,
            &self.int_types,
            &self.float_types,
            &self.vec_types,
            &self.struct_members,
            &self.member_offsets,
            0,
        )
    }

    /// Augment the module's `PushConstant` `RootBlock` struct with 8 private `u32` VA-table header
    /// members starting at `va_base` (`va_base_byte_offset`), shifting any trailing `bvh_telemetry`
    /// `u32[2]` and/or `sampler_table` `uvec2` members, and optionally appending fresh 2-dword
    /// `bvh_telemetry` members when `want_telem` is `true` and none were emitted by Gantry.
    ///
    /// Returns `Some(telem_lo_member_idx)` on success (`Some(va_base + 8)` when telemetry members
    /// are present, `None` otherwise).
    fn augment_push_constant_block(
        &mut self,
        pc_var: u32,
        push_type: u32,
        va_base: usize,
        va_base_byte_offset: u32,
        want_telem: bool,
    ) -> Option<Option<usize>> {
        let need = VA_TABLE_SHADER_BINDING_DWORDS as usize;
        let is_u32 = |ty: u32| self.int_types.get(&ty) == Some(&(32, 0));
        let is_uvec2 = |ty: u32| {
            self.vec_types
                .get(&ty)
                .is_some_and(|&(elem, count)| count == 2 && is_u32(elem))
        };

        let existing_members = self.struct_members.get(&push_type)?.clone();
        let telem_need = crate::rt_control::BVH_TELEMETRY_BINDING_DWORDS as usize;
        let has_trailing_telem = existing_members.len() >= va_base + telem_need
            && existing_members[va_base..va_base + telem_need]
                .iter()
                .all(|&m| is_u32(m))
            && (existing_members.len() == va_base + telem_need
                || (existing_members.len() == va_base + telem_need + 1
                    && is_uvec2(existing_members[va_base + telem_need])));
        let telem_offset_in_tail = if has_trailing_telem { telem_need } else { 0 };
        let has_trailing_sampler = existing_members.len() == va_base + telem_offset_in_tail + 1
            && is_uvec2(existing_members[va_base + telem_offset_in_tail]);
        let is_empty_root_dummy =
            va_base == 0 && existing_members.len() == 1 && is_u32(existing_members[0]);

        if is_empty_root_dummy {
            // Confirm dummy member 0 is never accessed by any `OpAccessChain` on `pc_var`.
            for f in &self.funcs {
                for inst in &f.body {
                    if matches!(inst.opcode(), OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                        && inst.ops().len() >= 4
                        && inst.ops()[2] == pc_var
                    {
                        return None;
                    }
                }
            }
        } else if !has_trailing_telem && !has_trailing_sampler && existing_members.len() != va_base
        {
            return None;
        }

        let append_fresh_telem = want_telem && !has_trailing_telem;
        let final_telem_count = if has_trailing_telem || append_fresh_telem {
            telem_need
        } else {
            0
        };

        // Build new member list for `OpTypeStruct %push_type ...`:
        // `[guest..., va_table[8], bvh_telemetry[2]?, sampler_table?]`.
        let mut new_members: Vec<u32> = Vec::with_capacity(
            va_base + need + final_telem_count + usize::from(has_trailing_sampler),
        );
        if !is_empty_root_dummy {
            new_members.extend_from_slice(&existing_members[..va_base]);
        }
        for _ in 0..need {
            new_members.push(self.ty_u32);
        }
        // `(old_member_idx, new_member_idx, new_byte_offset)` applied in a single pass so shifts
        // never collide with each other.
        let mut shifts: Vec<(u32, u32, u32)> = Vec::new();
        let va_end_byte_offset = va_base_byte_offset.checked_add(32)?;
        let after_telem_byte_offset = if has_trailing_telem {
            for i in 0..telem_need {
                let old_idx = u32::try_from(va_base + i).ok()?;
                let new_idx = u32::try_from(va_base + need + i).ok()?;
                let new_off = va_end_byte_offset.checked_add((i as u32) * 4)?;
                new_members.push(existing_members[va_base + i]);
                shifts.push((old_idx, new_idx, new_off));
            }
            va_end_byte_offset.checked_add((telem_need as u32) * 4)?
        } else if append_fresh_telem {
            for _ in 0..telem_need {
                new_members.push(self.ty_u32);
            }
            va_end_byte_offset.checked_add((telem_need as u32) * 4)?
        } else {
            va_end_byte_offset
        };
        if has_trailing_sampler {
            let old_sampler_pos = va_base + telem_offset_in_tail;
            let new_sampler_pos = va_base + need + final_telem_count;
            let old_idx = u32::try_from(old_sampler_pos).ok()?;
            let new_idx = u32::try_from(new_sampler_pos).ok()?;
            let new_sampler_off = after_telem_byte_offset.checked_next_multiple_of(8)?;
            new_members.push(existing_members[old_sampler_pos]);
            shifts.push((old_idx, new_idx, new_sampler_off));
        }

        // Patch `OpTypeStruct %push_type` in place.
        let mut patched_struct = false;
        for inst in &mut self.types_consts_vars {
            if inst.opcode() == OP_TYPE_STRUCT && inst.ops().first() == Some(&push_type) {
                let mut ops = Vec::with_capacity(1 + new_members.len());
                ops.push(push_type);
                ops.extend_from_slice(&new_members);
                inst.words = encode_inst(OP_TYPE_STRUCT, &ops);
                patched_struct = true;
                break;
            }
        }
        if !patched_struct {
            return None;
        }
        self.struct_members.insert(push_type, new_members);

        // Update / append `OpMemberDecorate %push_type <m> Offset <off>` decorations.
        if is_empty_root_dummy {
            self.annots.retain(|inst| {
                !(inst.opcode() == OP_MEMBER_DECORATE
                    && inst.ops().len() == 4
                    && inst.ops()[0] == push_type
                    && inst.ops()[1] == 0
                    && inst.ops()[2] == DECORATION_OFFSET)
            });
        } else if !shifts.is_empty() {
            for inst in &mut self.annots {
                if inst.opcode() == OP_MEMBER_DECORATE
                    && inst.ops().len() >= 3
                    && inst.ops()[0] == push_type
                    && let Some(&(_, new_idx, new_off)) = shifts
                        .iter()
                        .find(|&&(old_idx, _, _)| old_idx == inst.ops()[1])
                {
                    inst.ops_mut()[1] = new_idx;
                    if inst.ops()[2] == DECORATION_OFFSET && inst.ops().len() == 4 {
                        inst.ops_mut()[3] = new_off;
                    }
                }
            }
            for inst in &mut self.pre_annot {
                if inst.opcode() == OP_MEMBER_NAME
                    && inst.ops().len() >= 2
                    && inst.ops()[0] == push_type
                    && let Some(&(_, new_idx, _)) = shifts
                        .iter()
                        .find(|&&(old_idx, _, _)| old_idx == inst.ops()[1])
                {
                    inst.ops_mut()[1] = new_idx;
                }
            }
            for &(old_idx, _, _) in &shifts {
                self.member_offsets.remove(&(push_type, old_idx));
            }
            for &(_, new_idx, new_off) in &shifts {
                self.member_offsets.insert((push_type, new_idx), new_off);
            }
            // Rewrite any `OpAccessChain` / `OpInBoundsAccessChain` targeting shifted members on
            // `pc_var` in a single pass. Pre-allocate constant IDs before iterating `self.funcs`.
            let idx_remap: Vec<(u32, u32)> = shifts
                .iter()
                .map(|&(old_idx, new_idx, _)| (old_idx, self.get_u32_const(new_idx)))
                .collect();
            for f in &mut self.funcs {
                for inst in &mut f.body {
                    if matches!(inst.opcode(), OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                        && inst.ops().len() >= 4
                        && inst.ops()[2] == pc_var
                        && let Some(&cur_idx) = self.const_u32_vals.get(&inst.ops()[3])
                        && let Some(&(_, new_const_id)) =
                            idx_remap.iter().find(|&&(old_idx, _)| old_idx == cur_idx)
                    {
                        inst.ops_mut()[3] = new_const_id;
                    }
                }
            }
        }

        for i in 0..need {
            let member = u32::try_from(va_base + i).ok()?;
            let off = va_base_byte_offset.checked_add((i as u32) * 4)?;
            self.annots.push(RawInst::fresh(
                OP_MEMBER_DECORATE,
                &[push_type, member, DECORATION_OFFSET, off],
            ));
            self.member_offsets.insert((push_type, member), off);
        }
        if append_fresh_telem {
            for i in 0..telem_need {
                let member = u32::try_from(va_base + need + i).ok()?;
                let off = va_end_byte_offset.checked_add((i as u32) * 4)?;
                self.annots.push(RawInst::fresh(
                    OP_MEMBER_DECORATE,
                    &[push_type, member, DECORATION_OFFSET, off],
                ));
                self.member_offsets.insert((push_type, member), off);
            }
        }
        Some((final_telem_count > 0).then_some(va_base + need))
    }

    /// Emit the shared `DontInline` VA->BDA binary-search helper function (`F_va`), identical in
    /// structure to `#934` (`dxil/emit/va_translate.rs`), returning `(fn_id, helper_words_len)`.
    ///
    /// When `fva_telem` is `None` (`NYXIA_RT_BVH_TELEMETRY=0`), emits no telemetry instructions or
    /// constants. Otherwise the helper takes a fourth `u32`
    /// call-site argument and, guarded by `telem_bda != 0 && !final_ok`, increments `+64`
    /// (`fva_all_read_misses`), `+68` (`fva_wp_dropped_writes`), `+72`
    /// (`fva_write_misses_unmapped`) and `+76` (null reads), and samples non-zero misses.
    fn emit_va_translate_helper_fn(
        &mut self,
        pc_var: u32,
        va_base: usize,
        fva_telem: Option<FssmFvaTelemetry>,
    ) -> Option<(u32, usize)> {
        let telem_consts = if let Some(telem) = fva_telem {
            let ty_u64 = self.ensure_u64_type();
            let sample_fn = self.emit_fva_miss_sample_helper_fn(telem.shader_tag)?;
            Some(FssmFvaTelemetryIds {
                atomic_fn: telem.atomic_fn,
                sample_fn,
                ty_u64,
                c_u64_0: self.get_u64_const(0)?,
                c_u64_32: self.get_u64_const(32)?,
                c_u64_read_miss: self
                    .get_u64_const(crate::rt_control::FVA_TELEMETRY_OFFSET_ALL_READ_MISSES)?,
                c_u64_wp_drop: self
                    .get_u64_const(crate::rt_control::FVA_TELEMETRY_OFFSET_WP_DROPPED_WRITES)?,
                c_u64_write_miss: self
                    .get_u64_const(crate::rt_control::FVA_TELEMETRY_OFFSET_WRITE_MISSES_UNMAPPED)?,
                c_u64_null_read_miss: self
                    .get_u64_const(crate::rt_control::FVA_TELEMETRY_OFFSET_NULL_READ_MISSES)?,
                c_u32_kind_read: self.get_u32_const(
                    u32::from(crate::rt_control::FVA_MISS_KIND_NONZERO_READ_MISS) << 28,
                ),
                c_u32_kind_wp: self.get_u32_const(
                    u32::from(crate::rt_control::FVA_MISS_KIND_WP_DROPPED_WRITE) << 28,
                ),
                c_u32_kind_write: self.get_u32_const(
                    u32::from(crate::rt_control::FVA_MISS_KIND_UNMAPPED_WRITE_MISS) << 28,
                ),
                c_u32_access_mask: self.get_u32_const(crate::rt_control::FVA_SAMPLE_ACCESS_MASK),
                c_u32_site_shift: self.get_u32_const(crate::rt_control::FVA_SAMPLE_SITE_SHIFT),
                m_telem_lo: self.get_u32_const(u32::try_from(telem.telem_lo).ok()?),
                m_telem_hi: self.get_u32_const(u32::try_from(telem.telem_lo + 1).ok()?),
            })
        } else {
            None
        };
        let miss_fn = self.emit_va_miss_helper_fn();
        let c_record = self.get_u32_const(VA_MISS_RECORD_OFFSET);
        let c_granule_shift = self.get_u32_const(VA_MISS_GRANULE_SHIFT);
        let c_granule_high = self.get_u32_const(32 - VA_MISS_GRANULE_SHIFT);
        let c_u32_0 = self.get_u32_const(0);
        let c_u32_1 = self.get_u32_const(1);
        let c_u32_5 = self.get_u32_const(5);
        let c_u32_16 = self.get_u32_const(16);
        let c_u32_27 = self.get_u32_const(27);
        let c_wp_flag = self.get_u32_const(VA_ENTRY_FLAG_WRITE_PROTECTED as u32);
        let c_sentinel_mask = self.get_u32_const(VA_SENTINEL_OFFSET_MASK_16 as u32);
        let m_table_lo = self.get_u32_const(va_base as u32);
        let m_table_hi = self.get_u32_const((va_base + 1) as u32);
        let m_entry_count = self.get_u32_const((va_base + 2) as u32);
        let m_zero_lo = self.get_u32_const((va_base + 4) as u32);
        let m_zero_hi = self.get_u32_const((va_base + 5) as u32);
        let m_sink_lo = self.get_u32_const((va_base + 6) as u32);
        let m_sink_hi = self.get_u32_const((va_base + 7) as u32);

        let ty_bool = self.ty_bool;
        let ty_u32 = self.ty_u32;
        let ty_v2u32 = self.ty_v2u32;
        let ty_v4u32 = self.ty_v4u32;
        let ty_carry = self.ty_carry;
        let ty_result = self.ty_va_result;
        let ty_fn = if telem_consts.is_some() {
            let (ty_v2u32, ty_u32, ty_bool) = (self.ty_v2u32, self.ty_u32, self.ty_bool);
            self.ensure_fn_type(ty_result, &[ty_v2u32, ty_u32, ty_bool, ty_u32])
        } else {
            self.ty_va_fn
        };
        let ptr_pc_u32 = self.ptr_pc_u32;
        let ptr_psb_v4u32 = self.ptr_psb_v4u32;
        let c_bool_false = self.c_bool_false;

        let fn_id = self.alloc();
        let p_guest_va = self.alloc();
        let p_access_bytes = self.alloc();
        let p_is_write = self.alloc();
        let p_site = telem_consts.map(|_| self.alloc());

        let lbl_entry = self.alloc();
        let lbl_loop_hdr = self.alloc();
        let lbl_loop_body = self.alloc();
        let lbl_loop_cont = self.alloc();
        let lbl_after_loop = self.alloc();
        let lbl_check_cand = self.alloc();
        let lbl_cand_merge = self.alloc();
        let lbl_exit = self.alloc();

        let mut body: Vec<RawInst> = Vec::with_capacity(180);
        let push = |body: &mut Vec<RawInst>, op: u32, ops: &[u32]| {
            body.push(RawInst::fresh(op, ops));
        };

        let add64 = |ed: &mut Self,
                     body: &mut Vec<RawInst>,
                     a_lo: u32,
                     a_hi: u32,
                     b_lo: u32,
                     b_hi: u32|
         -> (u32, u32) {
            let sum = ed.alloc();
            push(body, OP_I_ADD_CARRY, &[ty_carry, sum, a_lo, b_lo]);
            let r_lo = ed.alloc();
            push(body, OP_COMPOSITE_EXTRACT, &[ty_u32, r_lo, sum, 0]);
            let carry = ed.alloc();
            push(body, OP_COMPOSITE_EXTRACT, &[ty_u32, carry, sum, 1]);
            let hi_tmp = ed.alloc();
            push(body, OP_I_ADD, &[ty_u32, hi_tmp, a_hi, b_hi]);
            let r_hi = ed.alloc();
            push(body, OP_I_ADD, &[ty_u32, r_hi, hi_tmp, carry]);
            (r_lo, r_hi)
        };
        let sub64 = |ed: &mut Self,
                     body: &mut Vec<RawInst>,
                     a_lo: u32,
                     a_hi: u32,
                     b_lo: u32,
                     b_hi: u32|
         -> (u32, u32) {
            let diff = ed.alloc();
            push(body, OP_I_SUB_BORROW, &[ty_carry, diff, a_lo, b_lo]);
            let r_lo = ed.alloc();
            push(body, OP_COMPOSITE_EXTRACT, &[ty_u32, r_lo, diff, 0]);
            let borrow = ed.alloc();
            push(body, OP_COMPOSITE_EXTRACT, &[ty_u32, borrow, diff, 1]);
            let hi_tmp = ed.alloc();
            push(body, OP_I_SUB, &[ty_u32, hi_tmp, a_hi, b_hi]);
            let r_hi = ed.alloc();
            push(body, OP_I_SUB, &[ty_u32, r_hi, hi_tmp, borrow]);
            (r_lo, r_hi)
        };
        let cmp64_u = |ed: &mut Self,
                       body: &mut Vec<RawInst>,
                       a_lo: u32,
                       a_hi: u32,
                       b_lo: u32,
                       b_hi: u32,
                       lo_op: u32|
         -> u32 {
            let hi_lt = ed.alloc();
            push(body, OP_U_LESS_THAN, &[ty_bool, hi_lt, a_hi, b_hi]);
            let hi_eq = ed.alloc();
            push(body, OP_I_EQUAL, &[ty_bool, hi_eq, a_hi, b_hi]);
            let lo_cmp = ed.alloc();
            push(body, lo_op, &[ty_bool, lo_cmp, a_lo, b_lo]);
            let hi_eq_lo = ed.alloc();
            push(body, OP_LOGICAL_AND, &[ty_bool, hi_eq_lo, hi_eq, lo_cmp]);
            let res = ed.alloc();
            push(body, OP_LOGICAL_OR, &[ty_bool, res, hi_lt, hi_eq_lo]);
            res
        };
        let load_pc_u32 = |ed: &mut Self, body: &mut Vec<RawInst>, member_c: u32| -> u32 {
            let ptr = ed.alloc();
            push(body, OP_ACCESS_CHAIN, &[ptr_pc_u32, ptr, pc_var, member_c]);
            let val = ed.alloc();
            push(body, OP_LOAD, &[ty_u32, val, ptr]);
            val
        };

        // %entry
        push(&mut body, OP_LABEL, &[lbl_entry]);
        let table_lo = load_pc_u32(self, &mut body, m_table_lo);
        let table_hi = load_pc_u32(self, &mut body, m_table_hi);
        let entry_count = load_pc_u32(self, &mut body, m_entry_count);
        let zero_lo = load_pc_u32(self, &mut body, m_zero_lo);
        let zero_hi = load_pc_u32(self, &mut body, m_zero_hi);
        let sink_lo = load_pc_u32(self, &mut body, m_sink_lo);
        let sink_hi = load_pc_u32(self, &mut body, m_sink_hi);

        let guest_lo = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, guest_lo, p_guest_va, 0],
        );
        let guest_hi = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, guest_hi, p_guest_va, 1],
        );

        // Sentinel fallback: select(is_write, sink, zero) + (guest_lo & 0xFFF0).
        let sent_base_lo = self.alloc();
        push(
            &mut body,
            OP_SELECT,
            &[ty_u32, sent_base_lo, p_is_write, sink_lo, zero_lo],
        );
        let sent_base_hi = self.alloc();
        push(
            &mut body,
            OP_SELECT,
            &[ty_u32, sent_base_hi, p_is_write, sink_hi, zero_hi],
        );
        let sent_off = self.alloc();
        push(
            &mut body,
            OP_BITWISE_AND,
            &[ty_u32, sent_off, guest_lo, c_sentinel_mask],
        );
        let sent_sum = self.alloc();
        push(
            &mut body,
            OP_I_ADD_CARRY,
            &[ty_carry, sent_sum, sent_base_lo, sent_off],
        );
        let sent_lo = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, sent_lo, sent_sum, 0],
        );
        let sent_carry = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, sent_carry, sent_sum, 1],
        );
        let sent_hi = self.alloc();
        push(
            &mut body,
            OP_I_ADD,
            &[ty_u32, sent_hi, sent_base_hi, sent_carry],
        );
        let sentinel_bda = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_CONSTRUCT,
            &[ty_v2u32, sentinel_bda, sent_lo, sent_hi],
        );

        let has_entries = self.alloc();
        push(
            &mut body,
            OP_I_NOT_EQUAL,
            &[ty_bool, has_entries, entry_count, c_u32_0],
        );
        let guest_or = self.alloc();
        push(
            &mut body,
            OP_BITWISE_OR,
            &[ty_u32, guest_or, guest_lo, guest_hi],
        );
        let guest_nz = self.alloc();
        push(
            &mut body,
            OP_I_NOT_EQUAL,
            &[ty_bool, guest_nz, guest_or, c_u32_0],
        );
        let table_or = self.alloc();
        push(
            &mut body,
            OP_BITWISE_OR,
            &[ty_u32, table_or, table_lo, table_hi],
        );
        let table_nz = self.alloc();
        push(
            &mut body,
            OP_I_NOT_EQUAL,
            &[ty_bool, table_nz, table_or, c_u32_0],
        );
        let access_nz = self.alloc();
        push(
            &mut body,
            OP_I_NOT_EQUAL,
            &[ty_bool, access_nz, p_access_bytes, c_u32_0],
        );
        let g0 = self.alloc();
        push(
            &mut body,
            OP_LOGICAL_AND,
            &[ty_bool, g0, has_entries, guest_nz],
        );
        let g1 = self.alloc();
        push(
            &mut body,
            OP_LOGICAL_AND,
            &[ty_bool, g1, table_nz, access_nz],
        );
        let can_search = self.alloc();
        push(&mut body, OP_LOGICAL_AND, &[ty_bool, can_search, g0, g1]);
        push(&mut body, OP_SELECTION_MERGE, &[lbl_exit, 0]);
        push(
            &mut body,
            OP_BRANCH_CONDITIONAL,
            &[can_search, lbl_loop_hdr, lbl_exit],
        );

        // %loop_hdr
        push(&mut body, OP_LABEL, &[lbl_loop_hdr]);
        let lo_phi = self.alloc();
        let hi_phi = self.alloc();
        let lo_next = self.alloc();
        let hi_next = self.alloc();
        push(
            &mut body,
            OP_PHI,
            &[ty_u32, lo_phi, c_u32_0, lbl_entry, lo_next, lbl_loop_cont],
        );
        push(
            &mut body,
            OP_PHI,
            &[
                ty_u32,
                hi_phi,
                entry_count,
                lbl_entry,
                hi_next,
                lbl_loop_cont,
            ],
        );
        let keep = self.alloc();
        push(&mut body, OP_U_LESS_THAN, &[ty_bool, keep, lo_phi, hi_phi]);
        push(
            &mut body,
            OP_LOOP_MERGE,
            &[lbl_after_loop, lbl_loop_cont, 0],
        );
        push(
            &mut body,
            OP_BRANCH_CONDITIONAL,
            &[keep, lbl_loop_body, lbl_after_loop],
        );

        // %loop_body
        push(&mut body, OP_LABEL, &[lbl_loop_body]);
        let span = self.alloc();
        push(&mut body, OP_I_SUB, &[ty_u32, span, hi_phi, lo_phi]);
        let half = self.alloc();
        push(
            &mut body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u32, half, span, c_u32_1],
        );
        let mid = self.alloc();
        push(&mut body, OP_I_ADD, &[ty_u32, mid, lo_phi, half]);
        let e_off_lo = self.alloc();
        push(
            &mut body,
            OP_SHIFT_LEFT_LOGICAL,
            &[ty_u32, e_off_lo, mid, c_u32_5],
        );
        let e_off_hi = self.alloc();
        push(
            &mut body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u32, e_off_hi, mid, c_u32_27],
        );
        let (e_addr_lo, e_addr_hi) = add64(self, &mut body, table_lo, table_hi, e_off_lo, e_off_hi);
        let e_addr = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_CONSTRUCT,
            &[ty_v2u32, e_addr, e_addr_lo, e_addr_hi],
        );
        let e_ptr = self.alloc();
        push(&mut body, OP_BITCAST, &[ptr_psb_v4u32, e_ptr, e_addr]);
        let e_vec = self.alloc();
        push(
            &mut body,
            OP_LOAD,
            &[ty_v4u32, e_vec, e_ptr, MEM_ACCESS_ALIGNED, 16],
        );
        let e_va_lo = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, e_va_lo, e_vec, 0],
        );
        let e_va_hi = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, e_va_hi, e_vec, 1],
        );
        let va_le = cmp64_u(
            self,
            &mut body,
            e_va_lo,
            e_va_hi,
            guest_lo,
            guest_hi,
            OP_U_LESS_THAN_EQUAL,
        );
        let mid_p1 = self.alloc();
        push(&mut body, OP_I_ADD, &[ty_u32, mid_p1, mid, c_u32_1]);
        push(
            &mut body,
            OP_SELECT,
            &[ty_u32, lo_next, va_le, mid_p1, lo_phi],
        );
        push(&mut body, OP_SELECT, &[ty_u32, hi_next, va_le, hi_phi, mid]);
        push(&mut body, OP_BRANCH, &[lbl_loop_cont]);

        // %loop_cont
        push(&mut body, OP_LABEL, &[lbl_loop_cont]);
        push(&mut body, OP_BRANCH, &[lbl_loop_hdr]);

        // %after_loop
        push(&mut body, OP_LABEL, &[lbl_after_loop]);
        let has_cand = self.alloc();
        push(
            &mut body,
            OP_I_NOT_EQUAL,
            &[ty_bool, has_cand, lo_phi, c_u32_0],
        );
        push(&mut body, OP_SELECTION_MERGE, &[lbl_cand_merge, 0]);
        push(
            &mut body,
            OP_BRANCH_CONDITIONAL,
            &[has_cand, lbl_check_cand, lbl_cand_merge],
        );

        // %check_cand
        push(&mut body, OP_LABEL, &[lbl_check_cand]);
        let idx = self.alloc();
        push(&mut body, OP_I_SUB, &[ty_u32, idx, lo_phi, c_u32_1]);
        let c_off_lo = self.alloc();
        push(
            &mut body,
            OP_SHIFT_LEFT_LOGICAL,
            &[ty_u32, c_off_lo, idx, c_u32_5],
        );
        let c_off_hi = self.alloc();
        push(
            &mut body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u32, c_off_hi, idx, c_u32_27],
        );
        let (c_addr0_lo, c_addr0_hi) =
            add64(self, &mut body, table_lo, table_hi, c_off_lo, c_off_hi);
        let c_addr0 = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_CONSTRUCT,
            &[ty_v2u32, c_addr0, c_addr0_lo, c_addr0_hi],
        );
        let c_ptr0 = self.alloc();
        push(&mut body, OP_BITCAST, &[ptr_psb_v4u32, c_ptr0, c_addr0]);
        let c_vec0 = self.alloc();
        push(
            &mut body,
            OP_LOAD,
            &[ty_v4u32, c_vec0, c_ptr0, MEM_ACCESS_ALIGNED, 16],
        );
        let start_lo = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, start_lo, c_vec0, 0],
        );
        let start_hi = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, start_hi, c_vec0, 1],
        );
        let len_lo = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, len_lo, c_vec0, 2],
        );
        let len_hi = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, len_hi, c_vec0, 3],
        );

        let (c_addr1_lo, c_addr1_hi) =
            add64(self, &mut body, c_addr0_lo, c_addr0_hi, c_u32_16, c_u32_0);
        let c_addr1 = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_CONSTRUCT,
            &[ty_v2u32, c_addr1, c_addr1_lo, c_addr1_hi],
        );
        let c_ptr1 = self.alloc();
        push(&mut body, OP_BITCAST, &[ptr_psb_v4u32, c_ptr1, c_addr1]);
        let c_vec1 = self.alloc();
        push(
            &mut body,
            OP_LOAD,
            &[ty_v4u32, c_vec1, c_ptr1, MEM_ACCESS_ALIGNED, 16],
        );
        let host_lo = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, host_lo, c_vec1, 0],
        );
        let host_hi = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, host_hi, c_vec1, 1],
        );
        let flags_lo = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, flags_lo, c_vec1, 2],
        );

        let (off_lo, off_hi) = sub64(self, &mut body, guest_lo, guest_hi, start_lo, start_hi);
        let off_lt_len = cmp64_u(
            self,
            &mut body,
            off_lo,
            off_hi,
            len_lo,
            len_hi,
            OP_U_LESS_THAN,
        );
        let (rem_lo, rem_hi) = sub64(self, &mut body, len_lo, len_hi, off_lo, off_hi);
        let rem_hi_nz = self.alloc();
        push(
            &mut body,
            OP_I_NOT_EQUAL,
            &[ty_bool, rem_hi_nz, rem_hi, c_u32_0],
        );
        let access_le_rem_lo = self.alloc();
        push(
            &mut body,
            OP_U_LESS_THAN_EQUAL,
            &[ty_bool, access_le_rem_lo, p_access_bytes, rem_lo],
        );
        let fits = self.alloc();
        push(
            &mut body,
            OP_LOGICAL_OR,
            &[ty_bool, fits, rem_hi_nz, access_le_rem_lo],
        );
        let in_bounds = self.alloc();
        push(
            &mut body,
            OP_LOGICAL_AND,
            &[ty_bool, in_bounds, off_lt_len, fits],
        );
        // Enforce `VA_ENTRY_FLAG_WRITE_PROTECTED`: `is_write == false` loads hit `host_bda`,
        // while `is_write == true` stores/atomics fail closed to `sink_sentinel` (`#1051`).
        let wp_bits = self.alloc();
        push(
            &mut body,
            OP_BITWISE_AND,
            &[ty_u32, wp_bits, flags_lo, c_wp_flag],
        );
        let is_wp = self.alloc();
        push(
            &mut body,
            OP_I_NOT_EQUAL,
            &[ty_bool, is_wp, wp_bits, c_u32_0],
        );
        let write_denied = self.alloc();
        push(
            &mut body,
            OP_LOGICAL_AND,
            &[ty_bool, write_denied, p_is_write, is_wp],
        );
        let not_write_denied = self.alloc();
        push(
            &mut body,
            OP_LOGICAL_NOT,
            &[ty_bool, not_write_denied, write_denied],
        );
        let is_hit = self.alloc();
        push(
            &mut body,
            OP_LOGICAL_AND,
            &[ty_bool, is_hit, in_bounds, not_write_denied],
        );
        let wp_dropped = if telem_consts.is_some() {
            let id = self.alloc();
            push(
                &mut body,
                OP_LOGICAL_AND,
                &[ty_bool, id, in_bounds, write_denied],
            );
            Some(id)
        } else {
            None
        };

        let (hit_lo, hit_hi) = add64(self, &mut body, host_lo, host_hi, off_lo, off_hi);
        let sel_lo = self.alloc();
        push(
            &mut body,
            OP_SELECT,
            &[ty_u32, sel_lo, is_hit, hit_lo, sent_lo],
        );
        let sel_hi = self.alloc();
        push(
            &mut body,
            OP_SELECT,
            &[ty_u32, sel_hi, is_hit, hit_hi, sent_hi],
        );
        let cand_bda = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_CONSTRUCT,
            &[ty_v2u32, cand_bda, sel_lo, sel_hi],
        );
        push(&mut body, OP_BRANCH, &[lbl_cand_merge]);

        // %cand_merge
        push(&mut body, OP_LABEL, &[lbl_cand_merge]);
        let m_bda = self.alloc();
        push(
            &mut body,
            OP_PHI,
            &[
                ty_v2u32,
                m_bda,
                cand_bda,
                lbl_check_cand,
                sentinel_bda,
                lbl_after_loop,
            ],
        );
        let m_ok = self.alloc();
        push(
            &mut body,
            OP_PHI,
            &[
                ty_bool,
                m_ok,
                is_hit,
                lbl_check_cand,
                c_bool_false,
                lbl_after_loop,
            ],
        );
        let m_wp_dropped = if let Some(wp_drop_id) = wp_dropped {
            let id = self.alloc();
            push(
                &mut body,
                OP_PHI,
                &[
                    ty_bool,
                    id,
                    wp_drop_id,
                    lbl_check_cand,
                    c_bool_false,
                    lbl_after_loop,
                ],
            );
            Some(id)
        } else {
            None
        };
        push(&mut body, OP_BRANCH, &[lbl_exit]);

        // %exit
        push(&mut body, OP_LABEL, &[lbl_exit]);
        let final_bda = self.alloc();
        push(
            &mut body,
            OP_PHI,
            &[
                ty_v2u32,
                final_bda,
                m_bda,
                lbl_cand_merge,
                sentinel_bda,
                lbl_entry,
            ],
        );
        let final_ok = self.alloc();
        push(
            &mut body,
            OP_PHI,
            &[
                ty_bool,
                final_ok,
                m_ok,
                lbl_cand_merge,
                c_bool_false,
                lbl_entry,
            ],
        );
        if let (Some(ids), Some(m_wp_id), Some(p_site)) = (telem_consts, m_wp_dropped, p_site) {
            let FssmFvaTelemetryIds {
                atomic_fn,
                sample_fn,
                ty_u64,
                c_u64_0,
                c_u64_32,
                c_u64_read_miss,
                c_u64_wp_drop,
                c_u64_write_miss,
                c_u64_null_read_miss,
                c_u32_kind_read,
                c_u32_kind_wp,
                c_u32_kind_write,
                c_u32_access_mask,
                c_u32_site_shift,
                m_telem_lo,
                m_telem_hi,
            } = ids;
            let final_wp_dropped = self.alloc();
            push(
                &mut body,
                OP_PHI,
                &[
                    ty_bool,
                    final_wp_dropped,
                    m_wp_id,
                    lbl_cand_merge,
                    c_bool_false,
                    lbl_entry,
                ],
            );
            let is_miss = self.alloc();
            push(&mut body, OP_LOGICAL_NOT, &[ty_bool, is_miss, final_ok]);
            let t_lo = load_pc_u32(self, &mut body, m_telem_lo);
            let t_hi = load_pc_u32(self, &mut body, m_telem_hi);
            let t_lo64 = self.alloc();
            push(&mut body, OP_U_CONVERT, &[ty_u64, t_lo64, t_lo]);
            let t_hi64 = self.alloc();
            push(&mut body, OP_U_CONVERT, &[ty_u64, t_hi64, t_hi]);
            let t_hi_sh = self.alloc();
            push(
                &mut body,
                OP_SHIFT_LEFT_LOGICAL,
                &[ty_u64, t_hi_sh, t_hi64, c_u64_32],
            );
            let telem_bda = self.alloc();
            push(
                &mut body,
                OP_BITWISE_OR,
                &[ty_u64, telem_bda, t_lo64, t_hi_sh],
            );
            let telem_nz = self.alloc();
            push(
                &mut body,
                OP_I_NOT_EQUAL,
                &[ty_bool, telem_nz, telem_bda, c_u64_0],
            );
            let do_inc = self.alloc();
            push(
                &mut body,
                OP_LOGICAL_AND,
                &[ty_bool, do_inc, telem_nz, is_miss],
            );
            let unmapped_off = self.alloc();
            push(
                &mut body,
                OP_SELECT,
                &[
                    ty_u64,
                    unmapped_off,
                    p_is_write,
                    c_u64_write_miss,
                    c_u64_read_miss,
                ],
            );
            let telem_off = self.alloc();
            push(
                &mut body,
                OP_SELECT,
                &[
                    ty_u64,
                    telem_off,
                    final_wp_dropped,
                    c_u64_wp_drop,
                    unmapped_off,
                ],
            );
            let telem_addr = self.alloc();
            push(
                &mut body,
                OP_I_ADD,
                &[ty_u64, telem_addr, telem_bda, telem_off],
            );
            let old_val = self.alloc();
            push(
                &mut body,
                OP_FUNCTION_CALL,
                &[ty_u32, old_val, atomic_fn, telem_addr, c_u32_1, do_inc],
            );

            // Null-pointer read misses are counted apart at `+76`, as the DXIL helper does.
            let not_write = self.alloc();
            push(&mut body, OP_LOGICAL_NOT, &[ty_bool, not_write, p_is_write]);
            let is_null_va = self.alloc();
            push(&mut body, OP_LOGICAL_NOT, &[ty_bool, is_null_va, guest_nz]);
            let is_null_read = self.alloc();
            push(
                &mut body,
                OP_LOGICAL_AND,
                &[ty_bool, is_null_read, not_write, is_null_va],
            );
            let is_null_read_miss = self.alloc();
            push(
                &mut body,
                OP_LOGICAL_AND,
                &[ty_bool, is_null_read_miss, is_miss, is_null_read],
            );
            let do_null_inc = self.alloc();
            push(
                &mut body,
                OP_LOGICAL_AND,
                &[ty_bool, do_null_inc, telem_nz, is_null_read_miss],
            );
            let null_addr = self.alloc();
            push(
                &mut body,
                OP_I_ADD,
                &[ty_u64, null_addr, telem_bda, c_u64_null_read_miss],
            );
            let old_null = self.alloc();
            push(
                &mut body,
                OP_FUNCTION_CALL,
                &[ty_u32, old_null, atomic_fn, null_addr, c_u32_1, do_null_inc],
            );

            // Sample non-zero misses into the FSSM rings.
            let is_nz_miss = self.alloc();
            push(
                &mut body,
                OP_LOGICAL_AND,
                &[ty_bool, is_nz_miss, is_miss, guest_nz],
            );
            let do_sample = self.alloc();
            push(
                &mut body,
                OP_LOGICAL_AND,
                &[ty_bool, do_sample, telem_nz, is_nz_miss],
            );
            let kind_unmapped = self.alloc();
            push(
                &mut body,
                OP_SELECT,
                &[
                    ty_u32,
                    kind_unmapped,
                    p_is_write,
                    c_u32_kind_write,
                    c_u32_kind_read,
                ],
            );
            let kind_shifted = self.alloc();
            push(
                &mut body,
                OP_SELECT,
                &[
                    ty_u32,
                    kind_shifted,
                    final_wp_dropped,
                    c_u32_kind_wp,
                    kind_unmapped,
                ],
            );
            let access_masked = self.alloc();
            push(
                &mut body,
                OP_BITWISE_AND,
                &[ty_u32, access_masked, p_access_bytes, c_u32_access_mask],
            );
            let kind_bytes = self.alloc();
            push(
                &mut body,
                OP_BITWISE_OR,
                &[ty_u32, kind_bytes, kind_shifted, access_masked],
            );
            let site_shifted = self.alloc();
            push(
                &mut body,
                OP_SHIFT_LEFT_LOGICAL,
                &[ty_u32, site_shifted, p_site, c_u32_site_shift],
            );
            let kind_access = self.alloc();
            push(
                &mut body,
                OP_BITWISE_OR,
                &[ty_u32, kind_access, kind_bytes, site_shifted],
            );
            let sample_ret = self.alloc();
            push(
                &mut body,
                OP_FUNCTION_CALL,
                &[
                    ty_u32,
                    sample_ret,
                    sample_fn,
                    telem_bda,
                    guest_lo,
                    guest_hi,
                    kind_access,
                    do_sample,
                ],
            );
        }
        // Count the access when a non-null address did not translate and there is a sink.
        {
            let value = |ed: &mut Self, body: &mut Vec<RawInst>, op: u32, ty: u32, a: &[u32]| {
                let id = ed.alloc();
                let mut operands = vec![ty, id];
                operands.extend_from_slice(a);
                push(body, op, &operands);
                id
            };
            let failed = value(self, &mut body, OP_LOGICAL_NOT, ty_bool, &[final_ok]);
            let failed_nz = value(
                self,
                &mut body,
                OP_LOGICAL_AND,
                ty_bool,
                &[failed, guest_nz],
            );
            let sink_or = value(self, &mut body, OP_BITWISE_OR, ty_u32, &[sink_lo, sink_hi]);
            let sink_nz = value(
                self,
                &mut body,
                OP_I_NOT_EQUAL,
                ty_bool,
                &[sink_or, c_u32_0],
            );
            let miss = value(
                self,
                &mut body,
                OP_LOGICAL_AND,
                ty_bool,
                &[failed_nz, sink_nz],
            );
            let sum = value(
                self,
                &mut body,
                OP_I_ADD_CARRY,
                ty_carry,
                &[sink_lo, c_record],
            );
            let rec_lo = value(self, &mut body, OP_COMPOSITE_EXTRACT, ty_u32, &[sum, 0]);
            let carry = value(self, &mut body, OP_COMPOSITE_EXTRACT, ty_u32, &[sum, 1]);
            let rec_hi = value(self, &mut body, OP_I_ADD, ty_u32, &[sink_hi, carry]);
            let rec = value(
                self,
                &mut body,
                OP_COMPOSITE_CONSTRUCT,
                ty_v2u32,
                &[rec_lo, rec_hi],
            );
            let low = value(
                self,
                &mut body,
                OP_SHIFT_RIGHT_LOGICAL,
                ty_u32,
                &[guest_lo, c_granule_shift],
            );
            let high = value(
                self,
                &mut body,
                OP_SHIFT_LEFT_LOGICAL,
                ty_u32,
                &[guest_hi, c_granule_high],
            );
            let granule = value(self, &mut body, OP_BITWISE_OR, ty_u32, &[low, high]);
            value(
                self,
                &mut body,
                OP_FUNCTION_CALL,
                ty_u32,
                &[miss_fn, rec, granule, p_is_write, miss],
            );
        }
        let res = self.alloc();
        push(
            &mut body,
            OP_COMPOSITE_CONSTRUCT,
            &[ty_result, res, final_bda, final_ok],
        );
        push(&mut body, OP_RETURN_VALUE, &[res]);

        let mut params = vec![
            RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_v2u32, p_guest_va]),
            RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_u32, p_access_bytes]),
            RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_bool, p_is_write]),
        ];
        if let Some(p_site) = p_site {
            params.push(RawInst::fresh(OP_FUNCTION_PARAMETER, &[ty_u32, p_site]));
        }
        let raw_func = RawFunc {
            header: RawInst::fresh(
                OP_FUNCTION,
                &[ty_result, fn_id, FUNC_CONTROL_DONT_INLINE, ty_fn],
            ),
            params,
            body,
            end: RawInst::fresh(OP_FUNCTION_END, &[]),
        };
        let helper_words = raw_func.header.words.len()
            + raw_func.params.iter().map(|p| p.words.len()).sum::<usize>()
            + raw_func.body.iter().map(|i| i.words.len()).sum::<usize>()
            + raw_func.end.words.len();
        if helper_words > MAX_FSSM_VA_HELPER_WORDS {
            return None;
        }
        self.funcs.insert(0, raw_func);
        Some((fn_id, helper_words))
    }

    /// Replace Gantry BV4's `gantry_bvh_translate_va(guest_va: u64, byte_len: u32) -> u64`
    /// function body so it calls `F_va(split(guest_va), byte_len, false)` and returns
    /// `valid ? host_bda_u64 : 0u64`.
    fn replace_bvh_va_hook_body(&mut self, hook_fn_id: u32, va_fn_id: u32) -> Option<()> {
        let ty_u64 = self.ty_u64?;
        let c_u64_0 = self.get_u64_const(0)?;
        let c_u64_32 = self.get_u64_const(32)?;
        let ty_u32 = self.ty_u32;
        let ty_v2u32 = self.ty_v2u32;
        let ty_bool = self.ty_bool;
        let ty_va_result = self.ty_va_result;
        let c_bool_false = self.c_bool_false;

        let f_idx = self.funcs.iter().position(|f| f.id() == hook_fn_id)?;
        if self.funcs[f_idx].params.len() != 2 {
            return None;
        }
        let p_guest_va = self.funcs[f_idx].params[0].ops()[1];
        let p_byte_len = self.funcs[f_idx].params[1].ops()[1];

        let lbl = self.alloc();
        let va_lo = self.alloc();
        let va_hi64 = self.alloc();
        let va_hi = self.alloc();
        let va_uvec2 = self.alloc();
        let va_res = self.alloc();
        let bda_uvec2 = self.alloc();
        let valid = self.alloc();
        let bda_lo = self.alloc();
        let bda_hi = self.alloc();
        let bda_lo64 = self.alloc();
        let bda_hi64 = self.alloc();
        let bda_hi_sh = self.alloc();
        let bda_u64 = self.alloc();
        let ret = self.alloc();

        self.funcs[f_idx].body = vec![
            RawInst::fresh(OP_LABEL, &[lbl]),
            RawInst::fresh(OP_U_CONVERT, &[ty_u32, va_lo, p_guest_va]),
            RawInst::fresh(
                OP_SHIFT_RIGHT_LOGICAL,
                &[ty_u64, va_hi64, p_guest_va, c_u64_32],
            ),
            RawInst::fresh(OP_U_CONVERT, &[ty_u32, va_hi, va_hi64]),
            RawInst::fresh(OP_COMPOSITE_CONSTRUCT, &[ty_v2u32, va_uvec2, va_lo, va_hi]),
            RawInst::fresh(
                OP_FUNCTION_CALL,
                &[
                    ty_va_result,
                    va_res,
                    va_fn_id,
                    va_uvec2,
                    p_byte_len,
                    c_bool_false,
                ],
            ),
            RawInst::fresh(OP_COMPOSITE_EXTRACT, &[ty_v2u32, bda_uvec2, va_res, 0]),
            RawInst::fresh(OP_COMPOSITE_EXTRACT, &[ty_bool, valid, va_res, 1]),
            RawInst::fresh(OP_COMPOSITE_EXTRACT, &[ty_u32, bda_lo, bda_uvec2, 0]),
            RawInst::fresh(OP_COMPOSITE_EXTRACT, &[ty_u32, bda_hi, bda_uvec2, 1]),
            RawInst::fresh(OP_U_CONVERT, &[ty_u64, bda_lo64, bda_lo]),
            RawInst::fresh(OP_U_CONVERT, &[ty_u64, bda_hi64, bda_hi]),
            RawInst::fresh(
                OP_SHIFT_LEFT_LOGICAL,
                &[ty_u64, bda_hi_sh, bda_hi64, c_u64_32],
            ),
            RawInst::fresh(OP_BITWISE_OR, &[ty_u64, bda_u64, bda_lo64, bda_hi_sh]),
            RawInst::fresh(OP_SELECT, &[ty_u64, ret, valid, bda_u64, c_u64_0]),
            RawInst::fresh(OP_RETURN_VALUE, &[ret]),
        ];
        Some(())
    }

    /// Clone a helper function `orig_fn_id`, allocating fresh IDs for the function, parameters,
    /// labels, and local SSA definitions, and preserving any `OpDecorate` on cloned IDs.
    /// Returns `(cloned_fn_id, local_id_remap)`.
    fn clone_function(&mut self, orig_fn_id: u32) -> Option<(u32, HashMap<u32, u32>)> {
        let orig = self.funcs.iter().find(|f| f.id() == orig_fn_id)?.clone();
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let new_fn_id = self.alloc();
        remap.insert(orig_fn_id, new_fn_id);

        for p in &orig.params {
            if p.ops().len() >= 2 {
                remap.insert(p.ops()[1], self.alloc());
            }
        }
        for inst in &orig.body {
            let op = inst.opcode();
            let ops = inst.ops();
            if op == OP_LABEL && ops.len() == 1 {
                remap.insert(ops[0], self.alloc());
            } else if inst_has_result_id(op) && ops.len() >= 2 {
                remap.insert(ops[1], self.alloc());
            }
        }

        let mut cloned = orig;
        cloned.header.orig_start = usize::MAX;
        cloned.header.ops_mut()[1] = new_fn_id;
        for p in &mut cloned.params {
            p.orig_start = usize::MAX;
            if p.ops().len() >= 2 {
                let id = p.ops()[1];
                p.ops_mut()[1] = remap[&id];
            }
        }
        for inst in &mut cloned.body {
            inst.orig_start = usize::MAX;
            let op = inst.opcode();
            let ops = inst.ops_mut();
            // Remap all operand IDs that exist in `remap` (skipping literal immediates for
            // opcodes with trailing literals like OpCompositeExtract / OpLoad / OpStore /
            // OpLoopMerge / OpSelectionMerge / OpExtInst).
            match op {
                OP_LABEL | OP_LINE | OP_LIFETIME_START | OP_LIFETIME_STOP => {
                    if let Some(first) = ops.first_mut()
                        && let Some(&new_id) = remap.get(first)
                    {
                        *first = new_id;
                    }
                }
                OP_VARIABLE => {
                    for (idx, w) in ops.iter_mut().enumerate() {
                        // Skip literal StorageClass at operand index 2.
                        if idx != 2
                            && let Some(&new_id) = remap.get(w)
                        {
                            *w = new_id;
                        }
                    }
                }
                OP_COMPOSITE_EXTRACT | OP_LOAD | OP_COPY_MEMORY_SIZED => {
                    for w in ops.iter_mut().take(3) {
                        if let Some(&new_id) = remap.get(w) {
                            *w = new_id;
                        }
                    }
                }
                OP_COMPOSITE_INSERT | OP_VECTOR_SHUFFLE => {
                    for w in ops.iter_mut().take(4) {
                        if let Some(&new_id) = remap.get(w) {
                            *w = new_id;
                        }
                    }
                }
                OP_STORE | OP_COPY_MEMORY => {
                    for w in ops.iter_mut().take(2) {
                        if let Some(&new_id) = remap.get(w) {
                            *w = new_id;
                        }
                    }
                }
                OP_SELECTION_MERGE => {
                    if let Some(&new_id) = remap.get(&ops[0]) {
                        ops[0] = new_id;
                    }
                }
                OP_LOOP_MERGE => {
                    for w in ops.iter_mut().take(2) {
                        if let Some(&new_id) = remap.get(w) {
                            *w = new_id;
                        }
                    }
                }
                OP_BRANCH_CONDITIONAL => {
                    for w in ops.iter_mut().take(3) {
                        if let Some(&new_id) = remap.get(w) {
                            *w = new_id;
                        }
                    }
                }
                OP_SWITCH => {
                    if let Some(&new_id) = remap.get(&ops[0]) {
                        ops[0] = new_id;
                    }
                    if let Some(&new_id) = remap.get(&ops[1]) {
                        ops[1] = new_id;
                    }
                    let mut i = 3;
                    while i < ops.len() {
                        if let Some(&new_id) = remap.get(&ops[i]) {
                            ops[i] = new_id;
                        }
                        i += 2;
                    }
                }
                12 /* OpExtInst */ => {
                    for (idx, w) in ops.iter_mut().enumerate() {
                        if idx != 3
                            && let Some(&new_id) = remap.get(w)
                        {
                            *w = new_id;
                        }
                    }
                }
                _ => {
                    for w in ops.iter_mut() {
                        if let Some(&new_id) = remap.get(w) {
                            *w = new_id;
                        }
                    }
                }
            }
        }
        cloned.end.orig_start = usize::MAX;

        // Duplicate any `OpDecorate` targeting a cloned local ID.
        let mut extra_annots = Vec::new();
        for annot in &self.annots {
            if annot.opcode() == OP_DECORATE
                && !annot.ops().is_empty()
                && let Some(&new_target) = remap.get(&annot.ops()[0])
            {
                let mut ops = annot.ops().to_vec();
                ops[0] = new_target;
                extra_annots.push(RawInst::fresh(OP_DECORATE, &ops));
            }
        }
        self.annots.extend(extra_annots);
        self.funcs.push(cloned);
        Some((new_fn_id, remap))
    }

    /// Emit instructions converting `addr_id` (either `uvec2` or `u64`) into a `uvec2` guest VA,
    /// optionally adding a constant positive byte offset `add_const_off`.
    fn emit_addr_to_uvec2(
        &mut self,
        out: &mut Vec<RawInst>,
        addr_id: u32,
        addr_ty: u32,
        add_const_off: u32,
    ) -> Option<u32> {
        let base_v2 = if addr_ty == self.ty_v2u32 {
            addr_id
        } else if Some(addr_ty) == self.ty_u64 {
            let ty_u64 = self.ty_u64?;
            let c32 = self.get_u64_const(32)?;
            let lo = self.alloc();
            let hi64 = self.alloc();
            let hi = self.alloc();
            let v2 = self.alloc();
            out.push(RawInst::fresh(OP_U_CONVERT, &[self.ty_u32, lo, addr_id]));
            out.push(RawInst::fresh(
                OP_SHIFT_RIGHT_LOGICAL,
                &[ty_u64, hi64, addr_id, c32],
            ));
            out.push(RawInst::fresh(OP_U_CONVERT, &[self.ty_u32, hi, hi64]));
            out.push(RawInst::fresh(
                OP_COMPOSITE_CONSTRUCT,
                &[self.ty_v2u32, v2, lo, hi],
            ));
            v2
        } else {
            return None;
        };

        if add_const_off == 0 {
            return Some(base_v2);
        }
        let c_off = self.get_u32_const(add_const_off);
        let lo = self.alloc();
        let hi = self.alloc();
        let sum = self.alloc();
        let r_lo = self.alloc();
        let carry = self.alloc();
        let r_hi = self.alloc();
        let res = self.alloc();
        out.push(RawInst::fresh(
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, lo, base_v2, 0],
        ));
        out.push(RawInst::fresh(
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, hi, base_v2, 1],
        ));
        out.push(RawInst::fresh(
            OP_I_ADD_CARRY,
            &[self.ty_carry, sum, lo, c_off],
        ));
        out.push(RawInst::fresh(
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, r_lo, sum, 0],
        ));
        out.push(RawInst::fresh(
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, carry, sum, 1],
        ));
        out.push(RawInst::fresh(OP_I_ADD, &[self.ty_u32, r_hi, hi, carry]));
        out.push(RawInst::fresh(
            OP_COMPOSITE_CONSTRUCT,
            &[self.ty_v2u32, res, r_lo, r_hi],
        ));
        Some(res)
    }

    /// Resolve a constant-index `OpAccessChain` / `OpPtrAccessChain` chain rooted at a PSB pointer
    /// type `base_ptr_ty`, returning `(total_byte_offset, leaf_pointee_ty)`.
    fn resolve_const_access_chain(
        &self,
        op: u32,
        base_ptr_ty: u32,
        idx_ids: &[u32],
    ) -> Option<(u32, u32)> {
        let &(sc, mut cur_ty) = self.ptr_types.get(&base_ptr_ty)?;
        if sc != SC_PSB || idx_ids.is_empty() {
            return None;
        }
        let mut total_off = 0u32;
        let is_ptr_ac = matches!(op, OP_PTR_ACCESS_CHAIN | OP_IN_BOUNDS_PTR_ACCESS_CHAIN);
        for (pos, &idx_id) in idx_ids.iter().enumerate() {
            let idx = *self.const_u32_vals.get(&idx_id)?;
            if pos == 0 && is_ptr_ac {
                if idx != 0 {
                    let stride = *self.array_strides.get(&base_ptr_ty)?;
                    let delta = idx.checked_mul(stride)?;
                    total_off = total_off.checked_add(delta)?;
                }
                continue;
            }
            if let Some(members) = self.struct_members.get(&cur_ty) {
                let &m_ty = members.get(idx as usize)?;
                let m_off = *self.member_offsets.get(&(cur_ty, idx))?;
                total_off = total_off.checked_add(m_off)?;
                cur_ty = m_ty;
            } else if let Some(&elem_ty) = self.array_elem_types.get(&cur_ty) {
                let stride = *self.array_strides.get(&cur_ty)?;
                let delta = idx.checked_mul(stride)?;
                total_off = total_off.checked_add(delta)?;
                cur_ty = elem_ty;
            } else if let Some(&(elem_ty, count)) = self.vec_types.get(&cur_ty) {
                if idx >= count {
                    return None;
                }
                let elem_bytes = pointee_byte_size(
                    elem_ty,
                    &self.int_types,
                    &self.float_types,
                    &self.vec_types,
                    &self.struct_members,
                    &self.member_offsets,
                    0,
                )?;
                let delta = idx.checked_mul(elem_bytes)?;
                total_off = total_off.checked_add(delta)?;
                cur_ty = elem_ty;
            } else {
                return None;
            }
        }
        Some((total_off, cur_ty))
    }

    /// Rewrite all target unrooted PSB conversion result IDs in `fn_id`.
    /// Returns `None` (fail closed) if ANY target site has an unhandled or escaping consumer.
    fn rewrite_unrooted_sites_in_func(
        &mut self,
        fn_id: u32,
        target_sites: &HashSet<u32>,
        va_fn_id: u32,
        stats: &mut FssmVaRewriteStats,
    ) -> Option<()> {
        if target_sites.is_empty() {
            return Some(());
        }
        let f_idx = self.funcs.iter().position(|f| f.id() == fn_id)?;

        // Collect SSA value types inside `func` (params + body definitions) and basic block IDs.
        let mut val_types: HashMap<u32, u32> = HashMap::new();
        for p in &self.funcs[f_idx].params {
            if p.ops().len() >= 2 {
                val_types.insert(p.ops()[1], p.ops()[0]);
            }
        }
        let mut block_of_inst: Vec<u32> = Vec::with_capacity(self.funcs[f_idx].body.len());
        let mut cur_lbl = 0u32;
        for inst in &self.funcs[f_idx].body {
            let op = inst.opcode();
            let ops = inst.ops();
            if op == OP_LABEL && ops.len() == 1 {
                cur_lbl = ops[0];
            } else if inst_has_result_id(op) && ops.len() >= 2 {
                val_types.insert(ops[1], ops[0]);
            }
            block_of_inst.push(cur_lbl);
        }

        // Classify each target conversion site before mutating the function body.
        enum SitePlan {
            DirectLoad {
                ptr_ty: u32,
                addr_id: u32,
                addr_ty: u32,
                access_bytes: u32,
            },
            DirectStore {
                ptr_ty: u32,
                addr_id: u32,
                addr_ty: u32,
                access_bytes: u32,
            },
            AccessChainLeaves {
                addr_id: u32,
                addr_ty: u32,
                /// Dead intermediate instruction indices to remove (`OpAccessChain`/`OpCopyObject`).
                dead_insts: HashSet<usize>,
                /// `(leaf_inst_idx, leaf_ptr_ty, const_byte_off, access_bytes, is_write)`.
                leaves: HashMap<usize, (u32, u32, u32, bool)>,
            },
            SingleBlockAtomic {
                ptr_ty: u32,
                ptr_id: u32,
                addr_id: u32,
                addr_ty: u32,
                access_bytes: u32,
                atomic_inst_idx: usize,
            },
            CasRmwLoop {
                ptr_ty: u32,
                ptr_id: u32,
                addr_id: u32,
                addr_ty: u32,
                access_bytes: u32,
                load_inst_idx: usize,
                hdr_lbl: u32,
                loop_merge_lbl: u32,
            },
        }

        let body_snapshot = self.funcs[f_idx].body.clone();
        let mut site_plans: HashMap<usize, SitePlan> = HashMap::new();
        let mut seen_sites: HashSet<u32> = HashSet::new();

        for (def_idx, inst) in body_snapshot.iter().enumerate() {
            let op = inst.opcode();
            let ops = inst.ops();
            if !matches!(op, OP_CONVERT_U_TO_PTR | OP_BITCAST)
                || ops.len() != 3
                || !target_sites.contains(&ops[1])
            {
                continue;
            }
            let ptr_ty = ops[0];
            let ptr_id = ops[1];
            let addr_id = ops[2];
            let addr_ty = *val_types.get(&addr_id)?;
            if addr_ty != self.ty_v2u32 && Some(addr_ty) != self.ty_u64 {
                return None;
            }
            seen_sites.insert(ptr_id);

            // Track derived pointers: map `id -> (const_byte_offset, ptr_ty, def_inst_idx_opt)`.
            let mut ptr_info: HashMap<u32, (u32, u32, Option<usize>)> = HashMap::new();
            ptr_info.insert(ptr_id, (0, ptr_ty, None));
            let mut has_access_chain = false;
            let mut alias_changed = true;
            while alias_changed {
                alias_changed = false;
                for (i, uinst) in body_snapshot.iter().enumerate() {
                    let uop = uinst.opcode();
                    let uops = uinst.ops();
                    match uop {
                        OP_COPY_OBJECT if uops.len() == 3 && ptr_info.contains_key(&uops[2]) => {
                            let (off, pty, _) = ptr_info[&uops[2]];
                            if !ptr_info.contains_key(&uops[1]) {
                                ptr_info.insert(uops[1], (off, pty, Some(i)));
                                alias_changed = true;
                            }
                        }
                        OP_BITCAST
                            if uops.len() == 3
                                && self.psb_ptr_types.contains(&uops[0])
                                && ptr_info.contains_key(&uops[2]) =>
                        {
                            let (off, _, _) = ptr_info[&uops[2]];
                            if !ptr_info.contains_key(&uops[1]) {
                                ptr_info.insert(uops[1], (off, uops[0], Some(i)));
                                alias_changed = true;
                            }
                        }
                        OP_ACCESS_CHAIN
                        | OP_IN_BOUNDS_ACCESS_CHAIN
                        | OP_PTR_ACCESS_CHAIN
                        | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                            if uops.len() >= 4 && ptr_info.contains_key(&uops[2]) =>
                        {
                            if !ptr_info.contains_key(&uops[1]) {
                                let (base_off, base_pty, _) = ptr_info[&uops[2]];
                                let (rel_off, _leaf_ty) =
                                    self.resolve_const_access_chain(uop, base_pty, &uops[3..])?;
                                let tot = base_off.checked_add(rel_off)?;
                                ptr_info.insert(uops[1], (tot, uops[0], Some(i)));
                                has_access_chain = true;
                                alias_changed = true;
                            }
                        }
                        _ => {}
                    }
                }
            }

            // Collect all non-alias consumer instructions referencing any ID in `ptr_info`.
            let mut load_uses: Vec<(usize, u32, u32)> = Vec::new(); // (idx, off, ptr_ty)
            let mut store_uses: Vec<(usize, u32, u32)> = Vec::new();
            let mut atomic_uses: Vec<(usize, u32, u32)> = Vec::new(); // (idx, op, ptr_ty)
            for (i, uinst) in body_snapshot.iter().enumerate() {
                if i == def_idx {
                    continue;
                }
                let uop = uinst.opcode();
                let uops = uinst.ops();
                let operand_slice = if inst_has_result_id(uop) && uops.len() >= 2 {
                    &uops[2..]
                } else {
                    uops
                };
                if !operand_slice.iter().any(|id| ptr_info.contains_key(id)) {
                    continue;
                }
                match uop {
                    OP_COPY_OBJECT
                    | OP_BITCAST
                    | OP_ACCESS_CHAIN
                    | OP_IN_BOUNDS_ACCESS_CHAIN
                    | OP_PTR_ACCESS_CHAIN
                    | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                        if uops.len() >= 3 && ptr_info.contains_key(&uops[1]) => {}
                    OP_LOAD if uops.len() >= 3 && ptr_info.contains_key(&uops[2]) => {
                        if self.psb_ptr_types.contains(&uops[0]) {
                            return None; // loading PSB pointer type directly -> fail closed
                        }
                        let (off, pty, _) = ptr_info[&uops[2]];
                        load_uses.push((i, off, pty));
                    }
                    OP_STORE
                        if uops.len() >= 2
                            && ptr_info.contains_key(&uops[0])
                            && !ptr_info.contains_key(&uops[1]) =>
                    {
                        let (off, pty, _) = ptr_info[&uops[0]];
                        store_uses.push((i, off, pty));
                    }
                    OP_ATOMIC_STORE | OP_ATOMIC_FLAG_CLEAR
                        if !uops.is_empty()
                            && ptr_info.contains_key(&uops[0])
                            && !uops[1..].iter().any(|id| ptr_info.contains_key(id)) =>
                    {
                        let (off, pty, _) = ptr_info[&uops[0]];
                        if off != 0 {
                            return None;
                        }
                        atomic_uses.push((i, uop, pty));
                    }
                    op if is_atomic_op(op)
                        && uops.len() >= 3
                        && ptr_info.contains_key(&uops[2])
                        && !uops[3..].iter().any(|id| ptr_info.contains_key(id)) =>
                    {
                        let (off, pty, _) = ptr_info[&uops[2]];
                        if off != 0 {
                            return None;
                        }
                        atomic_uses.push((i, uop, pty));
                    }
                    OP_CONVERT_PTR_TO_U | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED => return None,
                    _ => return None, // escaping or unhandled consumer -> fail closed!
                }
            }

            if load_uses.is_empty() && store_uses.is_empty() && atomic_uses.is_empty() {
                return None; // unused unrooted conversion -> fail closed
            }

            if has_access_chain {
                if !atomic_uses.is_empty() {
                    return None;
                }
                let mut leaves = HashMap::new();
                for (li, off, pty) in &load_uses {
                    let bytes = self.psb_ptr_elem_bytes(*pty)?;
                    leaves.insert(*li, (*pty, *off, bytes, false));
                }
                for (si, off, pty) in &store_uses {
                    let bytes = self.psb_ptr_elem_bytes(*pty)?;
                    leaves.insert(*si, (*pty, *off, bytes, true));
                }
                let dead_insts: HashSet<usize> =
                    ptr_info.values().filter_map(|&(_, _, idx)| idx).collect();
                site_plans.insert(
                    def_idx,
                    SitePlan::AccessChainLeaves {
                        addr_id,
                        addr_ty,
                        dead_insts,
                        leaves,
                    },
                );
            } else if !load_uses.is_empty() && store_uses.is_empty() && atomic_uses.is_empty() {
                let mut max_bytes = self.psb_ptr_elem_bytes(ptr_ty)?;
                for &(_, _, pty) in &load_uses {
                    max_bytes = max_bytes.max(self.psb_ptr_elem_bytes(pty)?);
                }
                site_plans.insert(
                    def_idx,
                    SitePlan::DirectLoad {
                        ptr_ty,
                        addr_id,
                        addr_ty,
                        access_bytes: max_bytes,
                    },
                );
            } else if !store_uses.is_empty() && load_uses.is_empty() && atomic_uses.is_empty() {
                let mut max_bytes = self.psb_ptr_elem_bytes(ptr_ty)?;
                for &(_, _, pty) in &store_uses {
                    max_bytes = max_bytes.max(self.psb_ptr_elem_bytes(pty)?);
                }
                site_plans.insert(
                    def_idx,
                    SitePlan::DirectStore {
                        ptr_ty,
                        addr_id,
                        addr_ty,
                        access_bytes: max_bytes,
                    },
                );
            } else if atomic_uses.len() == 1
                && load_uses.is_empty()
                && store_uses.is_empty()
                && ptr_info.len() == 1
                && block_of_inst[atomic_uses[0].0] == block_of_inst[def_idx]
            {
                let access_bytes = self.psb_ptr_elem_bytes(ptr_ty)?;
                site_plans.insert(
                    def_idx,
                    SitePlan::SingleBlockAtomic {
                        ptr_ty,
                        ptr_id,
                        addr_id,
                        addr_ty,
                        access_bytes,
                        atomic_inst_idx: atomic_uses[0].0,
                    },
                );
            } else if atomic_uses.len() == 2
                && load_uses.is_empty()
                && store_uses.is_empty()
                && ptr_info.len() == 1
                && atomic_uses[0].1 == OP_ATOMIC_LOAD
                && atomic_uses[1].1 == OP_ATOMIC_COMPARE_EXCHANGE
                && block_of_inst[atomic_uses[0].0] == block_of_inst[def_idx]
            {
                // Check `subword_store_helper::emit_cas_rmw` shape:
                // block B ends right after `OpAtomicLoad` with `OpBranch %hdr`;
                // `%hdr` has `OpLoopMerge %loop_merge %cont` and contains `OpAtomicCompareExchange`;
                // no value defined in `{load_idx .. loop_merge}` escapes past `%loop_merge`.
                let load_idx = atomic_uses[0].0;
                let cas_idx = atomic_uses[1].0;
                let br_inst = body_snapshot.get(load_idx + 1)?;
                if br_inst.opcode() != OP_BRANCH || br_inst.ops().len() != 1 {
                    return None;
                }
                let hdr_lbl = br_inst.ops()[0];
                if block_of_inst[cas_idx] != hdr_lbl {
                    return None;
                }
                let mut loop_merge_lbl = None;
                for (i, uinst) in body_snapshot.iter().enumerate() {
                    if block_of_inst[i] == hdr_lbl
                        && uinst.opcode() == OP_LOOP_MERGE
                        && uinst.ops().len() >= 2
                    {
                        loop_merge_lbl = Some(uinst.ops()[0]);
                        break;
                    }
                }
                let loop_merge_lbl = loop_merge_lbl?;
                let access_bytes = self.psb_ptr_elem_bytes(ptr_ty)?;
                site_plans.insert(
                    def_idx,
                    SitePlan::CasRmwLoop {
                        ptr_ty,
                        ptr_id,
                        addr_id,
                        addr_ty,
                        access_bytes,
                        load_inst_idx: load_idx,
                        hdr_lbl,
                        loop_merge_lbl,
                    },
                );
            } else {
                return None; // mixed or unsupported consumer pattern -> fail closed
            }
        }

        if seen_sites.len() != target_sites.len() {
            return None;
        }

        // Index auxiliary lookup tables for single-pass body reconstruction.
        let mut dead_insts: HashSet<usize> = HashSet::new();
        let mut leaf_rewrites: HashMap<usize, (u32, u32, u32, u32, u32, bool)> = HashMap::new();
        let mut atomic_rewrites: HashMap<usize, (u32, u32, u32, u32, u32)> = HashMap::new();
        let mut cas_load_rewrites: HashMap<usize, (u32, u32, u32, u32, u32, u32, u32, u32, u32)> =
            HashMap::new();
        // Map `orig_loop_merge_lbl -> (new_cas_loop_merge_lbl, sel_merge_lbl)`
        let mut cas_merge_splits: HashMap<u32, (u32, u32)> = HashMap::new();
        // Map `(hdr_lbl, orig_pre_lbl) -> new_cas_pre_lbl` for updating CAS loop header `OpPhi`
        let mut cas_phi_remaps: HashMap<(u32, u32), u32> = HashMap::new();

        for (&def_idx, plan) in &site_plans {
            match plan {
                SitePlan::AccessChainLeaves {
                    addr_id,
                    addr_ty,
                    dead_insts: ac_dead,
                    leaves,
                } => {
                    dead_insts.insert(def_idx);
                    dead_insts.extend(ac_dead.iter().copied());
                    for (&li, &(leaf_ptr_ty, off, bytes, is_write)) in leaves {
                        leaf_rewrites
                            .insert(li, (*addr_id, *addr_ty, leaf_ptr_ty, off, bytes, is_write));
                    }
                }
                SitePlan::SingleBlockAtomic {
                    ptr_ty,
                    ptr_id,
                    addr_id,
                    addr_ty,
                    access_bytes,
                    atomic_inst_idx,
                } => {
                    dead_insts.insert(def_idx);
                    atomic_rewrites.insert(
                        *atomic_inst_idx,
                        (*ptr_ty, *ptr_id, *addr_id, *addr_ty, *access_bytes),
                    );
                }
                SitePlan::CasRmwLoop {
                    ptr_ty,
                    ptr_id,
                    addr_id,
                    addr_ty,
                    access_bytes,
                    load_inst_idx,
                    hdr_lbl,
                    loop_merge_lbl,
                } => {
                    dead_insts.insert(def_idx);
                    let sel_merge_lbl = self.alloc();
                    let cas_pre_lbl = self.alloc();
                    let cas_loop_merge_lbl = self.alloc();
                    let orig_b_lbl = block_of_inst[*load_inst_idx];
                    cas_load_rewrites.insert(
                        *load_inst_idx,
                        (
                            *ptr_ty,
                            *ptr_id,
                            *addr_id,
                            *addr_ty,
                            *access_bytes,
                            sel_merge_lbl,
                            cas_pre_lbl,
                            *hdr_lbl,
                            *loop_merge_lbl,
                        ),
                    );
                    if cas_merge_splits
                        .insert(*loop_merge_lbl, (cas_loop_merge_lbl, sel_merge_lbl))
                        .is_some()
                    {
                        return None;
                    }
                    cas_phi_remaps.insert((*hdr_lbl, orig_b_lbl), cas_pre_lbl);
                }
                SitePlan::DirectLoad { .. } | SitePlan::DirectStore { .. } => {}
            }
        }

        // Reconstruct function body, tracking original block -> final tail block label for `OpPhi`.
        let mut new_body: Vec<RawInst> = Vec::with_capacity(body_snapshot.len() + 64);
        let mut fresh_phi_indices: HashSet<usize> = HashSet::new();
        let mut orig_block_tail: HashMap<u32, u32> = HashMap::new();
        let mut cur_orig_lbl = 0u32;
        let mut cur_emitted_lbl = 0u32;

        for (i, inst) in body_snapshot.iter().enumerate() {
            let op = inst.opcode();
            let ops = inst.ops();

            if op == OP_LABEL && ops.len() == 1 {
                let lbl = ops[0];
                cur_orig_lbl = lbl;
                if let Some(&(cas_loop_merge_lbl, sel_merge_lbl)) = cas_merge_splits.get(&lbl) {
                    new_body.push(RawInst::fresh(OP_LABEL, &[cas_loop_merge_lbl]));
                    new_body.push(RawInst::fresh(OP_BRANCH, &[sel_merge_lbl]));
                    new_body.push(RawInst::fresh(OP_LABEL, &[sel_merge_lbl]));
                    cur_emitted_lbl = sel_merge_lbl;
                    orig_block_tail.insert(lbl, sel_merge_lbl);
                } else {
                    new_body.push(inst.clone());
                    cur_emitted_lbl = lbl;
                }
                continue;
            }

            if dead_insts.contains(&i) {
                continue;
            }

            if let Some(SitePlan::DirectLoad {
                ptr_ty,
                addr_id,
                addr_ty,
                access_bytes,
            }) = site_plans.get(&i)
            {
                let ptr_id = ops[1];
                let va_v2 = self.emit_addr_to_uvec2(&mut new_body, *addr_id, *addr_ty, 0)?;
                let c_bytes = self.get_u32_const(*access_bytes);
                let call_res = self.alloc();
                let bda = self.alloc();
                new_body.push(RawInst::fresh(
                    OP_FUNCTION_CALL,
                    &[
                        self.ty_va_result,
                        call_res,
                        va_fn_id,
                        va_v2,
                        c_bytes,
                        self.c_bool_false,
                    ],
                ));
                new_body.push(RawInst::fresh(
                    OP_COMPOSITE_EXTRACT,
                    &[self.ty_v2u32, bda, call_res, 0],
                ));
                new_body.push(RawInst::fresh(OP_BITCAST, &[*ptr_ty, ptr_id, bda]));
                stats.rewritten_load_sites += 1;
                continue;
            }

            if let Some(SitePlan::DirectStore {
                ptr_ty,
                addr_id,
                addr_ty,
                access_bytes,
            }) = site_plans.get(&i)
            {
                let ptr_id = ops[1];
                let va_v2 = self.emit_addr_to_uvec2(&mut new_body, *addr_id, *addr_ty, 0)?;
                let c_bytes = self.get_u32_const(*access_bytes);
                let call_res = self.alloc();
                let bda = self.alloc();
                new_body.push(RawInst::fresh(
                    OP_FUNCTION_CALL,
                    &[
                        self.ty_va_result,
                        call_res,
                        va_fn_id,
                        va_v2,
                        c_bytes,
                        self.c_bool_true,
                    ],
                ));
                new_body.push(RawInst::fresh(
                    OP_COMPOSITE_EXTRACT,
                    &[self.ty_v2u32, bda, call_res, 0],
                ));
                new_body.push(RawInst::fresh(OP_BITCAST, &[*ptr_ty, ptr_id, bda]));
                stats.rewritten_store_sites += 1;
                continue;
            }

            if let Some(&(addr_id, addr_ty, leaf_ptr_ty, off, bytes, is_write)) =
                leaf_rewrites.get(&i)
            {
                let va_v2 = self.emit_addr_to_uvec2(&mut new_body, addr_id, addr_ty, off)?;
                let c_bytes = self.get_u32_const(bytes);
                let write_c = if is_write {
                    self.c_bool_true
                } else {
                    self.c_bool_false
                };
                let call_res = self.alloc();
                let bda = self.alloc();
                let leaf_ptr = self.alloc();
                new_body.push(RawInst::fresh(
                    OP_FUNCTION_CALL,
                    &[
                        self.ty_va_result,
                        call_res,
                        va_fn_id,
                        va_v2,
                        c_bytes,
                        write_c,
                    ],
                ));
                new_body.push(RawInst::fresh(
                    OP_COMPOSITE_EXTRACT,
                    &[self.ty_v2u32, bda, call_res, 0],
                ));
                new_body.push(RawInst::fresh(OP_BITCAST, &[leaf_ptr_ty, leaf_ptr, bda]));
                let mut patched = inst.clone();
                if is_write {
                    patched.ops_mut()[0] = leaf_ptr;
                    stats.rewritten_store_sites += 1;
                } else {
                    patched.ops_mut()[2] = leaf_ptr;
                    stats.rewritten_load_sites += 1;
                }
                new_body.push(patched);
                continue;
            }

            if let Some(&(ptr_ty, ptr_id, addr_id, addr_ty, access_bytes)) = atomic_rewrites.get(&i)
            {
                let va_v2 = self.emit_addr_to_uvec2(&mut new_body, addr_id, addr_ty, 0)?;
                let c_bytes = self.get_u32_const(access_bytes);
                let call_res = self.alloc();
                let bda = self.alloc();
                let valid = self.alloc();
                let atomic_lbl = self.alloc();
                let miss_lbl = self.alloc();
                let merge_lbl = self.alloc();

                new_body.push(RawInst::fresh(
                    OP_FUNCTION_CALL,
                    &[
                        self.ty_va_result,
                        call_res,
                        va_fn_id,
                        va_v2,
                        c_bytes,
                        self.c_bool_true,
                    ],
                ));
                new_body.push(RawInst::fresh(
                    OP_COMPOSITE_EXTRACT,
                    &[self.ty_v2u32, bda, call_res, 0],
                ));
                new_body.push(RawInst::fresh(
                    OP_COMPOSITE_EXTRACT,
                    &[self.ty_bool, valid, call_res, 1],
                ));
                new_body.push(RawInst::fresh(OP_SELECTION_MERGE, &[merge_lbl, 0]));
                new_body.push(RawInst::fresh(
                    OP_BRANCH_CONDITIONAL,
                    &[valid, atomic_lbl, miss_lbl],
                ));

                new_body.push(RawInst::fresh(OP_LABEL, &[atomic_lbl]));
                new_body.push(RawInst::fresh(OP_BITCAST, &[ptr_ty, ptr_id, bda]));
                if is_void_atomic_op(op) {
                    new_body.push(inst.clone());
                    new_body.push(RawInst::fresh(OP_BRANCH, &[merge_lbl]));
                    new_body.push(RawInst::fresh(OP_LABEL, &[miss_lbl]));
                    new_body.push(RawInst::fresh(OP_BRANCH, &[merge_lbl]));
                    new_body.push(RawInst::fresh(OP_LABEL, &[merge_lbl]));
                } else {
                    let res_ty = ops[0];
                    let orig_res_id = ops[1];
                    let atomic_tmp = self.alloc();
                    let mut atomic_inst = inst.clone();
                    atomic_inst.ops_mut()[1] = atomic_tmp;
                    new_body.push(atomic_inst);
                    new_body.push(RawInst::fresh(OP_BRANCH, &[merge_lbl]));
                    new_body.push(RawInst::fresh(OP_LABEL, &[miss_lbl]));
                    new_body.push(RawInst::fresh(OP_BRANCH, &[merge_lbl]));
                    new_body.push(RawInst::fresh(OP_LABEL, &[merge_lbl]));
                    let zero_c = self.get_zero_const_for_type(res_ty);
                    fresh_phi_indices.insert(new_body.len());
                    new_body.push(RawInst::fresh(
                        OP_PHI,
                        &[
                            res_ty,
                            orig_res_id,
                            atomic_tmp,
                            atomic_lbl,
                            zero_c,
                            miss_lbl,
                        ],
                    ));
                }
                cur_emitted_lbl = merge_lbl;
                orig_block_tail.insert(cur_orig_lbl, merge_lbl);
                stats.rewritten_atomic_sites += 1;
                continue;
            }

            if let Some(&(
                ptr_ty,
                ptr_id,
                addr_id,
                addr_ty,
                access_bytes,
                sel_merge_lbl,
                cas_pre_lbl,
                _hdr_lbl,
                _loop_merge_lbl,
            )) = cas_load_rewrites.get(&i)
            {
                let va_v2 = self.emit_addr_to_uvec2(&mut new_body, addr_id, addr_ty, 0)?;
                let c_bytes = self.get_u32_const(access_bytes);
                let call_res = self.alloc();
                let bda = self.alloc();
                let valid = self.alloc();
                new_body.push(RawInst::fresh(
                    OP_FUNCTION_CALL,
                    &[
                        self.ty_va_result,
                        call_res,
                        va_fn_id,
                        va_v2,
                        c_bytes,
                        self.c_bool_true,
                    ],
                ));
                new_body.push(RawInst::fresh(
                    OP_COMPOSITE_EXTRACT,
                    &[self.ty_v2u32, bda, call_res, 0],
                ));
                new_body.push(RawInst::fresh(
                    OP_COMPOSITE_EXTRACT,
                    &[self.ty_bool, valid, call_res, 1],
                ));
                new_body.push(RawInst::fresh(OP_SELECTION_MERGE, &[sel_merge_lbl, 0]));
                new_body.push(RawInst::fresh(
                    OP_BRANCH_CONDITIONAL,
                    &[valid, cas_pre_lbl, sel_merge_lbl],
                ));
                new_body.push(RawInst::fresh(OP_LABEL, &[cas_pre_lbl]));
                new_body.push(RawInst::fresh(OP_BITCAST, &[ptr_ty, ptr_id, bda]));
                new_body.push(inst.clone());
                cur_emitted_lbl = cas_pre_lbl;
                stats.rewritten_atomic_sites += 1;
                continue;
            }

            // Patch `OpLoopMerge` / `OpBranchConditional` inside CAS loops to target
            // `cas_loop_merge_lbl` instead of `orig_loop_merge_lbl`.
            let mut out_inst = inst.clone();
            if op == OP_LOOP_MERGE
                && ops.len() >= 2
                && let Some(&(cas_loop_merge_lbl, _)) = cas_merge_splits.get(&ops[0])
            {
                out_inst.ops_mut()[0] = cas_loop_merge_lbl;
            } else if op == OP_BRANCH_CONDITIONAL && ops.len() >= 3 {
                if let Some(&(cas_loop_merge_lbl, _)) = cas_merge_splits.get(&ops[1]) {
                    out_inst.ops_mut()[1] = cas_loop_merge_lbl;
                }
                if let Some(&(cas_loop_merge_lbl, _)) = cas_merge_splits.get(&ops[2]) {
                    out_inst.ops_mut()[2] = cas_loop_merge_lbl;
                }
            }
            if is_terminator_op(op) && cur_emitted_lbl != cur_orig_lbl {
                orig_block_tail.insert(cur_orig_lbl, cur_emitted_lbl);
            }
            new_body.push(out_inst);
        }

        // Update incoming block labels on pre-existing `OpPhi` instructions (in both original and
        // cloned functions) after block splits, skipping newly synthesized atomic-miss `OpPhi`s.
        let mut active_lbl = 0u32;
        for (new_idx, inst) in new_body.iter_mut().enumerate() {
            if inst.opcode() == OP_LABEL && inst.ops().len() == 1 {
                active_lbl = inst.ops()[0];
                continue;
            }
            if inst.opcode() == OP_PHI && !fresh_phi_indices.contains(&new_idx) {
                let ops = inst.ops_mut();
                let mut k = 3;
                while k < ops.len() {
                    let pred = ops[k];
                    if let Some(&new_pred) = cas_phi_remaps.get(&(active_lbl, pred)) {
                        ops[k] = new_pred;
                    } else if let Some(&tail) = orig_block_tail.get(&pred) {
                        ops[k] = tail;
                    }
                    k += 2;
                }
            }
        }

        self.funcs[f_idx].body = new_body;
        Some(())
    }

    fn finish(self) -> Option<Vec<u32>> {
        if self.id_overflow || self.next_id > SPIRV_MAX_ID_BOUND {
            return None;
        }
        let mut out = Vec::with_capacity(
            SPIRV_HEADER_WORDS
                + self.pre_annot.len() * 4
                + self.annots.len() * 4
                + self.types_consts_vars.len() * 4
                + self.funcs.len() * 128,
        );
        out.push(self.header[0]);
        out.push(self.header[1]);
        out.push(self.header[2]);
        out.push(self.next_id.max(self.header[3]));
        out.push(self.header[4]);
        for inst in self
            .pre_annot
            .into_iter()
            .chain(self.annots)
            .chain(self.types_consts_vars)
        {
            out.extend_from_slice(&inst.words);
        }
        for func in self.funcs {
            out.extend_from_slice(&func.header.words);
            for p in func.params {
                out.extend_from_slice(&p.words);
            }
            for inst in func.body {
                out.extend_from_slice(&inst.words);
            }
            out.extend_from_slice(&func.end.words);
        }
        Some(out)
    }
}

/// Run the `#935` post-emission SPIR-V Guest-VA -> Host-BDA & `gantry_bvh_translate_va`
/// translation pass on a compiled FSSM compute SPIR-V module.
///
/// - Already-rooted compute shaders without `gantry_bvh_translate_va` return
///   [`FssmVaRewriteOutcome::NoOp`] (byte-identical zero-overhead fast path).
/// - Unrooted compute shaders and/or shaders containing Gantry BV4's `gantry_bvh_translate_va`
///   hook are rewritten to route every unrooted `PhysicalStorageBuffer` access and BVH node
///   translation through one shared `DontInline` VA->BDA helper backed by `#934`'s 8-dword
///   private `PushConstant` VA-table header.
/// - Any unsupported, ambiguous, or escaping pointer consumer fails closed and returns
///   [`FssmVaRewriteOutcome::LeftUnrewritten`] so `psb_analysis` refuses the dispatch safely.
#[must_use]
pub fn rewrite_fssm_compute_va_table(
    words: &[u32],
    root_params: &[RootParamMeta],
) -> FssmVaRewriteOutcome {
    rewrite_fssm_compute_va_table_tagged(words, root_params, None)
}

/// Run the `#935` post-emission SPIR-V Guest-VA -> Host-BDA & `gantry_bvh_translate_va`
/// translation pass on a compiled FSSM compute SPIR-V module, with opt-in `#1067` `F_va`
/// miss/write-protect telemetry counter increments (`NYXIA_RT_BVH_TELEMETRY=1`). Miss samples
/// carry tag `0`; the shader compiler passes the real one.
///
/// When `bvh_telemetry` is `false`, output is 100% byte-identical to
/// [`rewrite_fssm_compute_va_table`] (zero extra SPIR-V words).
#[must_use]
pub fn rewrite_fssm_compute_va_table_with_telemetry(
    words: &[u32],
    root_params: &[RootParamMeta],
    bvh_telemetry: bool,
) -> FssmVaRewriteOutcome {
    rewrite_fssm_compute_va_table_tagged(words, root_params, bvh_telemetry.then_some(0))
}

/// The rewrite itself: `telemetry_tag` is `None` with telemetry off, else the
/// [`crate::rt_control::shader_sample_tag`] this module's miss samples carry.
#[must_use]
pub(crate) fn rewrite_fssm_compute_va_table_tagged(
    words: &[u32],
    root_params: &[RootParamMeta],
    telemetry_tag: Option<u32>,
) -> FssmVaRewriteOutcome {
    let outcome = rewrite_compute_module(words, root_params, telemetry_tag);
    // A refused traversal module takes its rays and its effects with it: say so.
    if matches!(outcome, FssmVaRewriteOutcome::LeftUnrewritten)
        && parse_spirv_module_for_meta(words)
            .is_some_and(|m| m.op_names.values().any(|n| n == BVH_TRANSLATE_VA_NAME))
    {
        crate::rt_control::note_unrewritten_bvh_module(telemetry_tag);
    }
    outcome
}

fn rewrite_compute_module(
    words: &[u32],
    root_params: &[RootParamMeta],
    telemetry_tag: Option<u32>,
) -> FssmVaRewriteOutcome {
    let bvh_telemetry = telemetry_tag.is_some();
    let Some(parsed) = parse_spirv_module_for_meta(words) else {
        return FssmVaRewriteOutcome::NoOp;
    };
    let Some(main_entry_id) = parsed
        .main_entries
        .iter()
        .find_map(|&(model, id)| (model == EXEC_MODEL_GL_COMPUTE).then_some(id))
    else {
        return FssmVaRewriteOutcome::NoOp;
    };

    let (flags, site_plan) = analyze_psb_with_site_plan(
        words,
        &[main_entry_id],
        &parsed.funcs,
        &parsed.bool_types,
        &parsed.int_types,
        &parsed.int32_types,
        &parsed.int64_types,
        &parsed.float_types,
        &parsed.float32_types,
        &parsed.vec_types,
        &parsed.struct_members,
        &parsed.member_offsets,
        &parsed.ptr_types,
        &parsed.psb_ptr_types,
        &parsed.pc_vars,
        &parsed.const_u32_words,
        &parsed.const_u64_words,
        &parsed.const_ids,
        &parsed.const_zero_ids,
        &parsed.const_true_ids,
        &parsed.const_false_ids,
        &parsed.undef_ids,
        Some(root_params),
    );

    let bvh_hook_fn_id =
        find_default_bvh_va_hook(words, &parsed, main_entry_id, &site_plan.reachable_fns);

    if site_plan.foreign_recorder_address {
        return FssmVaRewriteOutcome::LeftUnrewritten;
    }

    // 100% no-op fast path for all already-rooted FSSM shaders without `gantry_bvh_translate_va`.
    if !flags.uses_unrooted_bda && bvh_hook_fn_id.is_none() {
        return FssmVaRewriteOutcome::NoOp;
    }

    // Must have an unambiguous single `PushConstant` block matching `root_params`.
    if parsed.pc_vars.len() != 1 {
        return FssmVaRewriteOutcome::LeftUnrewritten;
    }
    let (&pc_var, &push_type) = parsed.pc_vars.iter().next().expect("checked len == 1");
    let va_base = count_guest_root_block_members(root_params);
    let Some(va_base_byte_offset) = compute_guest_root_block_byte_end(root_params) else {
        return FssmVaRewriteOutcome::LeftUnrewritten;
    };

    // Exclude `bvh_helper`'s `bvh_hook`-derived `OpConvertUToPtr` sites from direct per-load
    // rewriting (they are translated once per node by the replaced `gantry_bvh_translate_va` hook).
    let mut bvh_excluded_sites: HashMap<u32, HashSet<u32>> = HashMap::new();
    if let Some(hook_id) = bvh_hook_fn_id {
        for f in &parsed.funcs {
            if !site_plan.reachable_fns.contains(&f.id) || f.id == hook_id {
                continue;
            }
            let derived = collect_bvh_hook_derived_converts(words, f, &parsed, hook_id);
            if !derived.is_empty() {
                bvh_excluded_sites.insert(f.id, derived);
            }
        }
    }

    // Collect direct unrooted sites and direct param-dependent sink sites per function
    // (excluding `bvh_helper`'s `bvh_hook`-derived `OpConvertUToPtr` sites).
    let mut direct_unrooted_by_fn: HashMap<u32, HashSet<u32>> = HashMap::new();
    for (&fn_id, sites) in &site_plan.direct_unrooted_sites {
        let excluded = bvh_excluded_sites.get(&fn_id);
        let filtered: HashSet<u32> = sites
            .iter()
            .copied()
            .filter(|id| excluded.is_none_or(|ex| !ex.contains(id)))
            .collect();
        if !filtered.is_empty() {
            direct_unrooted_by_fn.insert(fn_id, filtered);
        }
    }

    let mut direct_param_sinks_by_fn: HashMap<u32, Vec<(u32, ClauseSet)>> = HashMap::new();
    for (&fn_id, sinks) in &site_plan.param_sink_sites {
        let excluded = bvh_excluded_sites.get(&fn_id);
        let filtered: Vec<(u32, ClauseSet)> = sinks
            .iter()
            .copied()
            .filter(|(id, _)| excluded.is_none_or(|ex| !ex.contains(id)))
            .collect();
        if !filtered.is_empty() {
            if fn_id == main_entry_id || filtered.iter().any(|(_, cond)| cond.has_overflow()) {
                // Entry point cannot have unresolved parameter-dependent sinks, and an overflowed
                // DNF `ClauseSet` may have dropped a rooted disjunct -> fail closed.
                return FssmVaRewriteOutcome::LeftUnrewritten;
            }
            direct_param_sinks_by_fn.insert(fn_id, filtered);
        }
    }

    // 1. Build the reachable helper call DAG and compute deterministic topological order
    //    (callers before callees). Fail closed on any cycle or unknown callee.
    let mut reachable_sorted: Vec<u32> = site_plan.reachable_fns.iter().copied().collect();
    reachable_sorted.sort_unstable();
    let mut dag_adj: HashMap<u32, Vec<u32>> = HashMap::with_capacity(reachable_sorted.len());
    let mut in_degree: HashMap<u32, usize> = HashMap::with_capacity(reachable_sorted.len());
    for &fn_id in &reachable_sorted {
        dag_adj.insert(fn_id, Vec::new());
        in_degree.insert(fn_id, 0);
    }
    for &caller_id in &reachable_sorted {
        let Some(calls) = site_plan.call_sites.get(&caller_id) else {
            continue;
        };
        let mut unique_callees: Vec<u32> = Vec::new();
        for &(_, callee_id, _) in calls {
            if !site_plan.reachable_fns.contains(&callee_id) {
                return FssmVaRewriteOutcome::LeftUnrewritten;
            }
            if !unique_callees.contains(&callee_id) {
                unique_callees.push(callee_id);
            }
        }
        unique_callees.sort_unstable();
        for &callee_id in &unique_callees {
            *in_degree.get_mut(&callee_id).expect("reachable") += 1;
        }
        dag_adj.insert(caller_id, unique_callees);
    }
    let mut ready: BinaryHeap<Reverse<u32>> = BinaryHeap::new();
    for &fn_id in &reachable_sorted {
        if in_degree[&fn_id] == 0 {
            ready.push(Reverse(fn_id));
        }
    }
    let mut topo_order: Vec<u32> = Vec::with_capacity(reachable_sorted.len());
    while let Some(Reverse(fn_id)) = ready.pop() {
        topo_order.push(fn_id);
        for &callee_id in &dag_adj[&fn_id] {
            let deg = in_degree.get_mut(&callee_id).expect("reachable");
            *deg -= 1;
            if *deg == 0 {
                ready.push(Reverse(callee_id));
            }
        }
    }
    if topo_order.len() != reachable_sorted.len() {
        // Cyclic helper call graph (recursive helpers cannot be specialized soundly) -> fail closed.
        return FssmVaRewriteOutcome::LeftUnrewritten;
    }

    // 2. Bottom-up pass (reverse topological order): compute `effective_param_sinks(H)` combining
    //    `H`'s direct `param_sink_sites` with every parameter-dependent condition propagated from
    //    `H`'s outgoing sub-calls (`callee_cond.instantiate(arg_origins)`).
    let mut effective_param_sinks: HashMap<u32, Vec<ClauseSet>> = HashMap::new();
    for &fn_id in topo_order.iter().rev() {
        if fn_id == main_entry_id {
            continue;
        }
        let mut eff: Vec<ClauseSet> = Vec::new();
        if let Some(sinks) = direct_param_sinks_by_fn.get(&fn_id) {
            for &(_, cond) in sinks {
                if !cond.is_true() && !cond.is_empty() && !eff.contains(&cond) {
                    eff.push(cond);
                }
            }
        }
        if let Some(calls) = site_plan.call_sites.get(&fn_id) {
            for (_, callee_id, arg_origins) in calls {
                let Some(callee_sinks) = effective_param_sinks.get(callee_id) else {
                    continue;
                };
                for &callee_cond in callee_sinks {
                    let inst = callee_cond.instantiate(arg_origins);
                    if inst.has_overflow() {
                        return FssmVaRewriteOutcome::LeftUnrewritten;
                    }
                    if !inst.is_true() && !inst.is_empty() && !eff.contains(&inst) {
                        eff.push(inst);
                    }
                }
            }
        }
        if !eff.is_empty() {
            effective_param_sinks.insert(fn_id, eff);
        }
    }

    // 3. Top-down pass from `main_entry_id` (topological order): classify every live incoming call
    //    edge across all helper levels into:
    //    - `Untouched` (no param sinks, or all live incoming edges are rooted),
    //    - `InPlaceVa` (all live incoming edges are unrooted -> rewrite in place),
    //    - `SplitClone` (both rooted and unrooted live incoming edges -> clone `H -> H_va`).
    //    Fail closed if any grounded condition remains partial or if a single call edge has mixed
    //    rooted and unrooted sinks inside the same callee.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum HelperMode {
        Untouched,
        InPlaceVa,
        SplitClone,
    }
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum CallerVariant {
        Orig(u32),
        VaClone(u32),
    }

    let mut helper_mode: HashMap<u32, HelperMode> = HashMap::new();
    let mut incoming_rooted: HashMap<u32, bool> = HashMap::new();
    let mut incoming_unrooted: HashMap<u32, bool> = HashMap::new();
    // Map `callee_id -> Vec<(caller_variant, call_ordinal_in_caller, call_orig_start)>` for
    // unrooted incoming edges that must target `callee_id`'s VA variant.
    let mut incoming_unrooted_edges: HashMap<u32, Vec<(CallerVariant, usize, usize)>> =
        HashMap::new();

    for &fn_id in &topo_order {
        let mode = if fn_id == main_entry_id || !effective_param_sinks.contains_key(&fn_id) {
            HelperMode::Untouched
        } else {
            let has_r = incoming_rooted.get(&fn_id).copied().unwrap_or(false);
            let has_u = incoming_unrooted.get(&fn_id).copied().unwrap_or(false);
            match (has_r, has_u) {
                (true, false) => HelperMode::Untouched,
                (false, true) => HelperMode::InPlaceVa,
                (true, true) => HelperMode::SplitClone,
                (false, false) => return FssmVaRewriteOutcome::LeftUnrewritten,
            }
        };
        if fn_id != main_entry_id {
            helper_mode.insert(fn_id, mode);
        }

        let live_variants: [(Option<(CallerVariant, bool)>, usize); 2] = match mode {
            HelperMode::Untouched => [(Some((CallerVariant::Orig(fn_id), false)), 0), (None, 1)],
            HelperMode::InPlaceVa => [(Some((CallerVariant::Orig(fn_id), true)), 0), (None, 1)],
            HelperMode::SplitClone => [
                (Some((CallerVariant::Orig(fn_id), false)), 0),
                (Some((CallerVariant::VaClone(fn_id), true)), 1),
            ],
        };

        let Some(calls) = site_plan.call_sites.get(&fn_id) else {
            continue;
        };
        let caller_eff_sinks = effective_param_sinks.get(&fn_id);
        for (variant_opt, _) in live_variants {
            let Some((caller_variant, params_unrooted)) = variant_opt else {
                continue;
            };
            for (call_ordinal, (call_orig_start, callee_id, arg_origins)) in
                calls.iter().enumerate()
            {
                let Some(callee_sinks) = effective_param_sinks.get(callee_id) else {
                    continue;
                };
                let mut edge_has_rooted = false;
                let mut edge_has_unrooted = false;
                for &callee_cond in callee_sinks {
                    let inst = callee_cond.instantiate(arg_origins);
                    if inst.has_overflow() {
                        // Overflowed DNF `ClauseSet` may have dropped a rooted disjunct -> fail closed.
                        return FssmVaRewriteOutcome::LeftUnrewritten;
                    }
                    if inst.is_true() {
                        edge_has_rooted = true;
                    } else if inst.is_empty() {
                        edge_has_unrooted = true;
                    } else {
                        if fn_id == main_entry_id
                            || caller_eff_sinks.is_none_or(|s| !s.contains(&inst))
                        {
                            // Unresolved parameter condition -> fail closed.
                            return FssmVaRewriteOutcome::LeftUnrewritten;
                        }
                        if params_unrooted {
                            edge_has_unrooted = true;
                        } else {
                            edge_has_rooted = true;
                        }
                    }
                }
                if edge_has_rooted && edge_has_unrooted {
                    // Single call edge mixes rooted and unrooted sinks in the same callee -> fail closed.
                    return FssmVaRewriteOutcome::LeftUnrewritten;
                }
                if edge_has_unrooted {
                    incoming_unrooted.insert(*callee_id, true);
                    incoming_unrooted_edges
                        .entry(*callee_id)
                        .or_default()
                        .push((caller_variant, call_ordinal, *call_orig_start));
                } else {
                    incoming_rooted.insert(*callee_id, true);
                }
            }
        }
    }

    let Some(mut editor) = SpirvEditor::from_words(words, &parsed) else {
        return FssmVaRewriteOutcome::LeftUnrewritten;
    };

    let Some(telem_lo_opt) = editor.augment_push_constant_block(
        pc_var,
        push_type,
        va_base,
        va_base_byte_offset,
        bvh_telemetry,
    ) else {
        return FssmVaRewriteOutcome::LeftUnrewritten;
    };

    let fva_telem = if let Some(shader_tag) = telemetry_tag {
        let Some(telem_lo) = telem_lo_opt else {
            return FssmVaRewriteOutcome::LeftUnrewritten;
        };
        let existing_atomic_fn = find_verified_telem_atomic_fns(
            words,
            &parsed.funcs,
            &[main_entry_id],
            &parsed.bool_types,
            &parsed.int32_types,
            &parsed.int64_types,
            &parsed.psb_ptr_types,
            &parsed.const_u32_words,
        )
        .into_iter()
        // A shader's own guarded atomic add has the same shape. If its address is to be
        // translated, counting through it would make the translate helper call itself.
        .filter(|id| {
            !direct_unrooted_by_fn.contains_key(id) && !direct_param_sinks_by_fn.contains_key(id)
        })
        .min();
        let atomic_fn = existing_atomic_fn.unwrap_or_else(|| editor.emit_telem_atomic_helper_fn());
        Some(FssmFvaTelemetry {
            telem_lo,
            atomic_fn,
            shader_tag,
        })
    } else {
        None
    };

    let Some((va_fn_id, helper_words)) =
        editor.emit_va_translate_helper_fn(pc_var, va_base, fva_telem)
    else {
        return FssmVaRewriteOutcome::LeftUnrewritten;
    };

    let mut stats = FssmVaRewriteStats {
        helper_words,
        original_words: words.len(),
        ..FssmVaRewriteStats::default()
    };

    // 4. Materialize specializations before any site rewriting so `OpFunctionCall` ordinals match
    //    `site_plan.call_sites` 1-to-1 in BOTH original and cloned function bodies.
    let mut fn_sites_to_rewrite: HashMap<u32, HashSet<u32>> = direct_unrooted_by_fn;
    let mut clone_id_of: HashMap<u32, u32> = HashMap::new();
    let mut cloned_fn_sites: Vec<(u32, HashSet<u32>)> = Vec::new();

    for &fn_id in &topo_order {
        if fn_id == main_entry_id {
            continue;
        }
        let mode = helper_mode
            .get(&fn_id)
            .copied()
            .unwrap_or(HelperMode::Untouched);
        let param_site_ids: Vec<u32> = direct_param_sinks_by_fn
            .get(&fn_id)
            .map(|sinks| sinks.iter().map(|&(id, _)| id).collect())
            .unwrap_or_default();
        match mode {
            HelperMode::Untouched => {}
            HelperMode::InPlaceVa => {
                if !param_site_ids.is_empty() {
                    fn_sites_to_rewrite
                        .entry(fn_id)
                        .or_default()
                        .extend(param_site_ids);
                }
            }
            HelperMode::SplitClone => {
                let Some((cloned_id, remap)) = editor.clone_function(fn_id) else {
                    return FssmVaRewriteOutcome::LeftUnrewritten;
                };
                stats.cloned_helpers += 1;
                clone_id_of.insert(fn_id, cloned_id);

                let mut remapped_sites: HashSet<u32> = HashSet::new();
                for id in param_site_ids {
                    let Some(&mapped) = remap.get(&id) else {
                        return FssmVaRewriteOutcome::LeftUnrewritten;
                    };
                    remapped_sites.insert(mapped);
                }
                if let Some(direct) = fn_sites_to_rewrite.get(&fn_id) {
                    for &id in direct {
                        let Some(&mapped) = remap.get(&id) else {
                            return FssmVaRewriteOutcome::LeftUnrewritten;
                        };
                        remapped_sites.insert(mapped);
                    }
                }
                if !remapped_sites.is_empty() {
                    cloned_fn_sites.push((cloned_id, remapped_sites));
                }
            }
        }
    }

    // Retarget all unrooted incoming call edges targeting each `SplitClone` helper to its clone.
    // Match by `call_ordinal` (and `orig_start` for original functions) because `clone_function`
    // clears `orig_start` to `usize::MAX`.
    for &callee_id in &topo_order {
        let Some(&cloned_callee_id) = clone_id_of.get(&callee_id) else {
            continue;
        };
        let Some(edges) = incoming_unrooted_edges.get(&callee_id) else {
            continue;
        };
        for &(caller_variant, call_ordinal, call_orig_start) in edges {
            let (target_caller_id, check_orig_start) = match caller_variant {
                CallerVariant::Orig(cid) => (cid, true),
                CallerVariant::VaClone(cid) => {
                    let Some(&cloned_caller) = clone_id_of.get(&cid) else {
                        return FssmVaRewriteOutcome::LeftUnrewritten;
                    };
                    (cloned_caller, false)
                }
            };
            let Some(f) = editor.funcs.iter_mut().find(|f| f.id() == target_caller_id) else {
                return FssmVaRewriteOutcome::LeftUnrewritten;
            };
            let Some(call_inst) = f
                .body
                .iter_mut()
                .filter(|inst| inst.opcode() == OP_FUNCTION_CALL)
                .nth(call_ordinal)
            else {
                return FssmVaRewriteOutcome::LeftUnrewritten;
            };
            if (check_orig_start && call_inst.orig_start != call_orig_start)
                || call_inst.ops().get(2) != Some(&callee_id)
            {
                return FssmVaRewriteOutcome::LeftUnrewritten;
            }
            call_inst.ops_mut()[2] = cloned_callee_id;
        }
    }

    // Replace `gantry_bvh_translate_va` hook body if present.
    if let Some(hook_id) = bvh_hook_fn_id {
        if editor.replace_bvh_va_hook_body(hook_id, va_fn_id).is_none() {
            return FssmVaRewriteOutcome::LeftUnrewritten;
        }
        stats.bvh_hook_replaced = true;
    }

    // Rewrite all collected unrooted sites in original and cloned functions.
    let mut all_targets: Vec<(u32, HashSet<u32>)> = fn_sites_to_rewrite.into_iter().collect();
    all_targets.extend(cloned_fn_sites);
    all_targets.sort_by_key(|(fn_id, _)| *fn_id);
    for (fn_id, sites) in all_targets {
        if editor
            .rewrite_unrooted_sites_in_func(fn_id, &sites, va_fn_id, &mut stats)
            .is_none()
        {
            return FssmVaRewriteOutcome::LeftUnrewritten;
        }
    }

    let sites = telemetry_tag.map(|_| editor.number_va_sites(va_fn_id, bvh_hook_fn_id));

    let Some(out_words) = editor.finish() else {
        return FssmVaRewriteOutcome::LeftUnrewritten;
    };
    stats.rewritten_words = out_words.len();

    // Fail-closed self-verification through the independent structural verifier (`va_table_guard`
    // + `psb_analysis`): NEVER emit a module that would fail admission or remain unrooted!
    let verified = parse_compute_spirv_meta_with_roots(&out_words, Some(root_params));
    if verified.uses_unrooted_bda
        || verified.uses_unguarded_psb_bitcast
        || !verified.uses_va_translated_bda
        || (bvh_hook_fn_id.is_some() && !verified.uses_bvh_software_traversal)
        || (bvh_telemetry && verified.bvh_telemetry_root_param.is_none())
    {
        return FssmVaRewriteOutcome::LeftUnrewritten;
    }

    if let (Some(shader_tag), Some((count, listed))) = (telemetry_tag, sites) {
        for line in va_site_lines(FvaSamplePath::Fssm, shader_tag, count, &listed) {
            eprintln!("{line}");
        }
    }

    FssmVaRewriteOutcome::Rewritten {
        words: out_words,
        stats,
    }
}
