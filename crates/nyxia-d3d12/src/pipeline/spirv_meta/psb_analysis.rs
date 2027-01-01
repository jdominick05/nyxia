use std::collections::{HashMap, HashSet};

use super::bounds_guard::has_unguarded_psb_bitcast;
use super::parse::SpirvFunc;
use super::provenance::{AddrOrigin, ClauseSet, RootTier};
use super::va_table_guard::{
    collect_va_guarded_bitcasts_in_caller, find_bvh_telemetry_pc_members,
    find_va_table_pc_member_base, is_verified_bvh_va_hook, is_verified_va_translate_helper,
};
use crate::root_sig::RootParamMeta;

/// Map `RootParamMeta` entries to `PushConstant` `RootBlock` member indices that hold
/// `RootParamMeta::ResourceHeap` or `RootParamMeta::SamplerHeap` (`uvec4`, `TableRooted`).
///
/// Mirrors Gantry's `RootBlock::members()` layout:
/// - `Constants { dword_count }` -> `dword_count` `u32` members
/// - `Cbv` / `Srv` / `Uav` / `ResourceHeap` / `SamplerHeap` -> 1 `uvec4` member
/// - `Table { ranges }` -> `coalesce_host_table_ranges(ranges).len()` `uvec2` members
/// - Optional trailing static sampler table -> 1 `uvec2` member (always `TableRooted` by type)
fn collect_heap_uvec4_members(
    root_params: Option<&[RootParamMeta]>,
) -> std::collections::HashSet<usize> {
    let mut heap_members = std::collections::HashSet::new();
    let Some(params) = root_params else {
        return heap_members;
    };
    let mut cursor: usize = 0;
    for param in params {
        match param {
            RootParamMeta::Constants { dword_count, .. } => {
                cursor = cursor.saturating_add(*dword_count as usize);
            }
            RootParamMeta::Cbv { .. } | RootParamMeta::Srv { .. } | RootParamMeta::Uav { .. } => {
                cursor = cursor.saturating_add(1);
            }
            RootParamMeta::ResourceHeap | RootParamMeta::SamplerHeap => {
                heap_members.insert(cursor);
                cursor = cursor.saturating_add(1);
            }
            RootParamMeta::Table { ranges, .. } => {
                let host_ranges = crate::root_sig::coalesce_host_table_ranges(ranges);
                cursor = cursor.saturating_add(host_ranges.len());
            }
        }
    }
    heap_members
}

/// Map `PushConstant` `RootBlock` `uvec4` member indices belonging to root descriptors
/// (`Cbv` / `Srv` / `Uav`) to their `RootParamMeta` parameter index.
///
/// Mirrors [`collect_heap_uvec4_members`]'s exact `RootBlock::members()` cursor layout.
/// Non-descriptor members (`Constants`, `Table`, `ResourceHeap`, `SamplerHeap`, static sampler
/// table) and all members when `root_params` is `None` are omitted so loads from them fail closed
/// to `unknown = true`. Parameter indices `>= 64` are retained so `RootParamSet::root` explicitly
/// poisons `unknown = true`.
fn collect_root_desc_uvec4_members(root_params: Option<&[RootParamMeta]>) -> HashMap<usize, u32> {
    let mut desc_members = HashMap::new();
    let Some(params) = root_params else {
        return desc_members;
    };
    let mut cursor: usize = 0;
    for (param_idx, param) in params.iter().enumerate() {
        match param {
            RootParamMeta::Constants { dword_count, .. } => {
                cursor = cursor.saturating_add(*dword_count as usize);
            }
            RootParamMeta::Cbv { .. } | RootParamMeta::Srv { .. } | RootParamMeta::Uav { .. } => {
                desc_members.insert(cursor, u32::try_from(param_idx).unwrap_or(u32::MAX));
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
    desc_members
}

/// Collect `PushConstant` `RootBlock` scalar `u32` member indices belonging to declared guest
/// `RootParamMeta::Constants` entries.
///
/// Mirrors [`collect_heap_uvec4_members`] and [`collect_root_desc_uvec4_members`]'s exact
/// `RootBlock::members()` cursor layout. Non-constant members (`Cbv`, `Srv`, `Uav`,
/// `ResourceHeap`, `SamplerHeap`, `Table`), appended private members strictly past `cursor`
/// (8-dword VA-table header, 2-dword BVH telemetry BDA, optional trailing static sampler table),
/// and all members when `root_params` is `None` are omitted so loads from them fail closed to
/// `unknown = true`.
fn collect_root_const_scalar_members(root_params: Option<&[RootParamMeta]>) -> HashSet<usize> {
    let mut const_members = HashSet::new();
    let Some(params) = root_params else {
        return const_members;
    };
    let mut cursor: usize = 0;
    for param in params {
        match param {
            RootParamMeta::Constants { dword_count, .. } => {
                let end = cursor.saturating_add(*dword_count as usize);
                const_members.extend(cursor..end);
                cursor = end;
            }
            RootParamMeta::Cbv { .. } | RootParamMeta::Srv { .. } | RootParamMeta::Uav { .. } => {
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
    const_members
}

/// Combined result of the entry-reachable SPIR-V `PhysicalStorageBuffer` analysis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in super::super) struct SpirvPsbFlags {
    pub(in super::super) uses_unrooted_bda: bool,
    pub(in super::super) uses_va_translated_bda: bool,
    pub(in super::super) uses_bvh_software_traversal: bool,
    pub(in super::super) uses_bvh_telemetry: bool,
    pub(in super::super) uses_unguarded_psb_bitcast: bool,
    pub(in super::super) uses_guarded_mutating_psb_bitcast: bool,
    pub(in super::super) uses_unbounded_psb_bitcast: bool,
    /// Bitmask of guest root descriptor parameters (`0..64`) that may flow into a mutating PSB
    /// sink (`OpStore` dest, `OpCopyMemory*` dest, or mutating `OpAtomic*`).
    pub(in super::super) mutating_root_param_mask: u64,
    /// `true` when any mutating PSB sink may derive from an unknown/untracked/table/heap/1-hop/
    /// `param_index >= 64`/non-converged source (or `root_params == None`).
    pub(in super::super) mutating_unknown_root: bool,
    /// `true` when any mutating PSB sink may derive from a verified `#935` VA-table helper call
    /// (`va_guarded_ids` / `va_guarded_convert_ids`). Tracked separately from
    /// [`Self::mutating_unknown_root`] so diagnostic `shadow_arena` mode can bind a shadow-safe
    /// VA table that excludes unshadowed host-imported UMA slabs (`#1036`).
    pub(in super::super) mutating_va_translated: bool,
}

/// Per-function unrooted PSB conversion and call-site provenance plan produced by
/// [`analyze_psb_with_site_plan`] for the `#935` FSSM SPIR-V VA->BDA rewriter.
#[derive(Debug, Default)]
pub(super) struct PsbSitePlan {
    /// Entry-reachable function IDs.
    pub(super) reachable_fns: HashSet<u32>,
    /// Directly unrooted `OpConvertUToPtr` / non-PSB `OpBitcast` result IDs per function.
    pub(super) direct_unrooted_sites: HashMap<u32, HashSet<u32>>,
    /// Parameter-dependent `OpConvertUToPtr` / non-PSB `OpBitcast` sites `(res_id, cond)` per function.
    pub(super) param_sink_sites: HashMap<u32, Vec<(u32, ClauseSet)>>,
    /// Outgoing `OpFunctionCall` instructions `(inst_start_word, callee_id, arg_origins)` per function.
    pub(super) call_sites: HashMap<u32, Vec<(usize, u32, Vec<AddrOrigin>)>>,
}

/// Interprocedural 2-tier SSA provenance and reachability check over SPIR-V functions determining:
/// - `uses_unrooted_bda`: whether any target entry point in `entry_ids` (directly or through
///   helper `OpFunctionCall`s) converts an unrooted address to a `PhysicalStorageBuffer` pointer
///   type (`OpConvertUToPtr` or `OpBitcast`).
/// - `uses_unguarded_psb_bitcast`: whether any function reachable from `entry_ids` executes
///   `OpBitcast` from a non-`PhysicalStorageBuffer` value to a `PhysicalStorageBuffer` pointer
///   type that is not function-locally guarded by an exact `#715` overflow-safe V# byte-size
///   bounds check correlated to the bitcast address, OR whose derived pointer reaches an
///   untracked consumer (non-memory / pointer-escaping / unknown-callee / unhandled opcode), OR
///   whose taint propagation fails to converge. Always fails closed on Xbox.
/// - `uses_guarded_mutating_psb_bitcast`: `!uses_unguarded_psb_bitcast` AND a reachable
///   `#715`-guarded bitcast-derived pointer reaches a proven mutating memory operation (`OpStore`
///   destination, `OpCopyMemory*` destination, or mutating `OpAtomic*` pointer). Safe on Xbox
///   when every bound root descriptor is logically bounded (no unclamped UMA slab remainder).
/// - `uses_unbounded_psb_bitcast`: legacy OR
///   (`uses_unguarded_psb_bitcast || uses_guarded_mutating_psb_bitcast`).
#[allow(clippy::too_many_arguments)]
pub(super) fn analyze_psb_in_entries(
    words: &[u32],
    entry_ids: &[u32],
    funcs: &[SpirvFunc],
    bool_types: &HashSet<u32>,
    int_types: &HashMap<u32, (u32, u32)>,
    int32_types: &HashMap<u32, u32>,
    int64_types: &HashMap<u32, u32>,
    float_types: &HashMap<u32, u32>,
    float32_types: &std::collections::HashSet<u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    struct_members: &HashMap<u32, Vec<u32>>,
    member_offsets: &HashMap<(u32, u32), u32>,
    ptr_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &std::collections::HashSet<u32>,
    pc_vars: &HashMap<u32, u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
    const_u64_words: &HashMap<u32, (u32, u64)>,
    const_ids: &std::collections::HashSet<u32>,
    const_zero_ids: &std::collections::HashSet<u32>,
    const_true_ids: &HashSet<u32>,
    const_false_ids: &HashSet<u32>,
    undef_ids: &std::collections::HashSet<u32>,
    root_params: Option<&[RootParamMeta]>,
) -> SpirvPsbFlags {
    analyze_psb_core(
        words,
        entry_ids,
        funcs,
        bool_types,
        int_types,
        int32_types,
        int64_types,
        float_types,
        float32_types,
        vec_types,
        struct_members,
        member_offsets,
        ptr_types,
        psb_ptr_types,
        pc_vars,
        const_u32_words,
        const_u64_words,
        const_ids,
        const_zero_ids,
        const_true_ids,
        const_false_ids,
        undef_ids,
        root_params,
        false,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
pub(super) fn analyze_psb_with_site_plan(
    words: &[u32],
    entry_ids: &[u32],
    funcs: &[SpirvFunc],
    bool_types: &HashSet<u32>,
    int_types: &HashMap<u32, (u32, u32)>,
    int32_types: &HashMap<u32, u32>,
    int64_types: &HashMap<u32, u32>,
    float_types: &HashMap<u32, u32>,
    float32_types: &std::collections::HashSet<u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    struct_members: &HashMap<u32, Vec<u32>>,
    member_offsets: &HashMap<(u32, u32), u32>,
    ptr_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &std::collections::HashSet<u32>,
    pc_vars: &HashMap<u32, u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
    const_u64_words: &HashMap<u32, (u32, u64)>,
    const_ids: &std::collections::HashSet<u32>,
    const_zero_ids: &std::collections::HashSet<u32>,
    const_true_ids: &HashSet<u32>,
    const_false_ids: &HashSet<u32>,
    undef_ids: &std::collections::HashSet<u32>,
    root_params: Option<&[RootParamMeta]>,
) -> (SpirvPsbFlags, PsbSitePlan) {
    let (flags, plan) = analyze_psb_core(
        words,
        entry_ids,
        funcs,
        bool_types,
        int_types,
        int32_types,
        int64_types,
        float_types,
        float32_types,
        vec_types,
        struct_members,
        member_offsets,
        ptr_types,
        psb_ptr_types,
        pc_vars,
        const_u32_words,
        const_u64_words,
        const_ids,
        const_zero_ids,
        const_true_ids,
        const_false_ids,
        undef_ids,
        root_params,
        true,
    );
    (flags, plan.unwrap_or_default())
}

#[allow(clippy::too_many_arguments)]
fn analyze_psb_core(
    words: &[u32],
    entry_ids: &[u32],
    funcs: &[SpirvFunc],
    bool_types: &HashSet<u32>,
    int_types: &HashMap<u32, (u32, u32)>,
    int32_types: &HashMap<u32, u32>,
    int64_types: &HashMap<u32, u32>,
    float_types: &HashMap<u32, u32>,
    float32_types: &std::collections::HashSet<u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    struct_members: &HashMap<u32, Vec<u32>>,
    member_offsets: &HashMap<(u32, u32), u32>,
    ptr_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &std::collections::HashSet<u32>,
    pc_vars: &HashMap<u32, u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
    const_u64_words: &HashMap<u32, (u32, u64)>,
    const_ids: &std::collections::HashSet<u32>,
    const_zero_ids: &std::collections::HashSet<u32>,
    const_true_ids: &HashSet<u32>,
    const_false_ids: &HashSet<u32>,
    undef_ids: &std::collections::HashSet<u32>,
    root_params: Option<&[RootParamMeta]>,
    build_site_plan: bool,
) -> (SpirvPsbFlags, Option<PsbSitePlan>) {
    const OP_UNDEF: u32 = 1;
    const OP_EXT_INST: u32 = 12;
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
    const OP_VECTOR_SHUFFLE: u32 = 79;
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_COMPOSITE_INSERT: u32 = 82;
    const OP_COPY_OBJECT: u32 = 83;
    const OP_LINE: u32 = 8;
    const OP_NOP: u32 = 0;
    const OP_NO_LINE: u32 = 317;
    const OP_U_CONVERT: u32 = 113;
    const OP_S_CONVERT: u32 = 114;
    const OP_CONVERT_PTR_TO_U: u32 = 117;
    const OP_CONVERT_U_TO_PTR: u32 = 120;
    const OP_BITCAST: u32 = 124;
    const OP_I_ADD: u32 = 128;
    const OP_I_SUB: u32 = 130;
    const OP_I_ADD_CARRY: u32 = 149;
    const OP_I_SUB_BORROW: u32 = 150;
    const OP_SELECT: u32 = 169;
    const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
    const OP_SHIFT_RIGHT_ARITHMETIC: u32 = 195;
    const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
    const OP_BITWISE_OR: u32 = 197;
    const OP_BITWISE_XOR: u32 = 198;
    const OP_BITWISE_AND: u32 = 199;
    const OP_NOT: u32 = 200;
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
    const OP_GROUP_NON_UNIFORM_BROADCAST: u32 = 337;
    const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u32 = 338;
    const OP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 345;
    const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u32 = 346;
    const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u32 = 347;
    const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u32 = 348;
    const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u32 = 365;
    const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u32 = 366;
    const OP_TERMINATE_INVOCATION: u32 = 4416;
    const OP_EXT_INST_WITH_FORWARD_REFS_KHR: u32 = 4433;
    const OP_ATOMIC_F_MIN_EXT: u32 = 5614;
    const OP_ATOMIC_F_MAX_EXT: u32 = 5615;
    const OP_ATOMIC_F_ADD_EXT: u32 = 6035;
    const STORAGE_CLASS_FUNCTION: u32 = 7;

    if psb_ptr_types.is_empty() || funcs.is_empty() || entry_ids.is_empty() {
        return (
            SpirvPsbFlags::default(),
            build_site_plan.then(PsbSitePlan::default),
        );
    }

    let heap_uvec4_members = collect_heap_uvec4_members(root_params);
    let root_desc_uvec4_members = collect_root_desc_uvec4_members(root_params);
    let root_const_scalar_members = collect_root_const_scalar_members(root_params);
    let mut bvh_telemetry = find_bvh_telemetry_pc_members(
        words,
        funcs,
        entry_ids,
        root_params,
        pc_vars,
        struct_members,
        bool_types,
        int32_types,
        int64_types,
        vec_types,
        psb_ptr_types,
        const_u32_words,
        const_u64_words,
    );

    // Structurally verify any `#934`/`#935` VA->BDA translation helper anchored exclusively to the
    // 8 appended private `PushConstant` VA-table header dwords past all guest `root_params`
    // (optionally emitting `#1067` `F_va` telemetry increments at `{64, 68, 72, 76}` and `#1140`
    // bounded miss samples when verified).
    let entry_id_set: HashSet<u32> = entry_ids.iter().copied().collect();
    let mut va_helper_ids: HashSet<u32> = if let Some((pc_var, va_base)) =
        find_va_table_pc_member_base(root_params, pc_vars, struct_members, int32_types, vec_types)
    {
        let telem_for_va = bvh_telemetry
            .as_ref()
            .filter(|t| t.pc_var == pc_var)
            .map(|t| (t.telem_lo, &t.atomic_fns, &t.sample_fns));
        funcs
            .iter()
            .filter(|f| !entry_id_set.contains(&f.id))
            .filter(|f| {
                is_verified_va_translate_helper(
                    words,
                    f,
                    pc_var,
                    va_base,
                    telem_for_va,
                    bool_types,
                    int32_types,
                    int64_types,
                    vec_types,
                    struct_members,
                    ptr_types,
                    psb_ptr_types,
                    const_u32_words,
                    const_u64_words,
                    const_false_ids,
                )
            })
            .map(|f| f.id)
            .collect()
    } else {
        HashSet::new()
    };
    // Fail-closed: if any non-`F_va` function tried to directly use `{64, 68, 72}` telemetry,
    // reject both telemetry verification and any `F_va` helper that relied on it.
    if let Some(ref telem) = bvh_telemetry
        && !telem.fva_direct_telem_fns.is_subset(&va_helper_ids)
    {
        va_helper_ids.retain(|id| !telem.fva_direct_telem_fns.contains(id));
        bvh_telemetry = None;
    }
    let bvh_telemetry_pc_pair = bvh_telemetry.as_ref().map(|t| (t.pc_var, t.telem_lo));
    let bvh_va_hook_ids: HashSet<u32> = if !va_helper_ids.is_empty() {
        funcs
            .iter()
            .filter(|f| !entry_id_set.contains(&f.id) && !va_helper_ids.contains(&f.id))
            .filter(|f| {
                is_verified_bvh_va_hook(
                    words,
                    f,
                    &va_helper_ids,
                    int32_types,
                    int64_types,
                    vec_types,
                    psb_ptr_types,
                    const_u64_words,
                    const_false_ids,
                )
            })
            .map(|f| f.id)
            .collect()
    } else {
        HashSet::new()
    };

    let pc_member_tier = |member_idx: u32, member_ty: u32| -> Option<RootTier> {
        let &(elem, count) = vec_types.get(&member_ty)?;
        if !int32_types.contains_key(&elem) {
            return None;
        }
        match count {
            2 => Some(RootTier::Table),
            4 => Some(if heap_uvec4_members.contains(&(member_idx as usize)) {
                RootTier::Table
            } else {
                RootTier::Buffer
            }),
            _ => None,
        }
    };
    let const_u32_val = |id: u32| -> Option<u32> {
        let &(ty, raw) = const_u32_words.get(&id)?;
        int32_types.get(&ty)?;
        Some(raw)
    };
    let const_shift_amount = |id: u32| -> Option<u64> {
        if let Some(v) = const_u32_val(id) {
            return Some(u64::from(v));
        }
        let &(ty, raw) = const_u64_words.get(&id)?;
        int64_types.get(&ty)?;
        Some(raw)
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ConstInt {
        U32(u32),
        U64(u64),
    }

    impl ConstInt {
        #[inline]
        fn as_u64(self) -> u64 {
            match self {
                Self::U32(v) => u64::from(v),
                Self::U64(v) => v,
            }
        }
    }

    let lookup_const_int = |fn_vals: &HashMap<u32, ConstInt>, id: u32| -> Option<ConstInt> {
        if let Some(&v) = fn_vals.get(&id) {
            return Some(v);
        }
        if let Some(&(ty, raw)) = const_u32_words.get(&id)
            && int32_types.contains_key(&ty)
        {
            return Some(ConstInt::U32(raw));
        }
        if let Some(&(ty, raw)) = const_u64_words.get(&id)
            && int64_types.contains_key(&ty)
        {
            return Some(ConstInt::U64(raw));
        }
        None
    };

    // Return `true` only when `mask_id` folds to a known integer constant that preserves
    // significant bits of a canonical 48-bit host BDA (failing closed on unknown values,
    // spec constants, out-of-range shifts, or narrowing masks such as `hi & 0xFF`).
    let is_rooted_and_mask =
        |res_ty: u32, mask_id: u32, fn_vals: &HashMap<u32, ConstInt>| -> bool {
            let Some(val) = lookup_const_int(fn_vals, mask_id) else {
                return false;
            };
            if int32_types.contains_key(&res_ty) {
                let ConstInt::U32(m) = val else {
                    return false;
                };
                // High-word BDA / V# metadata mask: preserves all 16 bits [15:0] (covering
                // BDA bits [47:32], e.g. `0x0000_FFFF`, `~(1 << 16)`, `0xFFFF_FFFF`).
                let preserves_hi16 = (m & 0x0000_FFFF) == 0x0000_FFFF;
                // Low-word alignment mask: clears only a contiguous suffix within the low
                // 12 bits (4 KiB page), e.g. `0xFFFF_FFFC`, `0xFFFF_FF00`, `0xFFFF_F000`.
                let cleared = !m;
                let low_page_align = cleared <= 0xFFF && (cleared & cleared.wrapping_add(1)) == 0;
                preserves_hi16 || low_page_align
            } else if int64_types.contains_key(&res_ty) {
                let ConstInt::U64(m) = val else {
                    return false;
                };
                // 64-bit canonical/alignment mask: preserves bits [46:12] and clears only a
                // contiguous suffix within the low 12 bits (4 KiB page).
                let cleared_low = (!m) & 0xFFF;
                (m & 0x0000_7FFF_FFFF_F000) == 0x0000_7FFF_FFFF_F000
                    && (cleared_low & cleared_low.wrapping_add(1)) == 0
            } else {
                false
            }
        };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct ParamSink {
        /// DNF condition over callee parameters that must hold for the converted
        /// address to be at least `Buffer`-rooted.
        cond: ClauseSet,
    }

    /// Provenance of a value derived from a non-PSB -> `PhysicalStorageBuffer` `OpBitcast`
    /// or a function parameter that might receive one.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct PsbTaint {
        bitcast: bool,
        params: u64,
        overflow: bool,
    }

    impl PsbTaint {
        const EMPTY: Self = Self {
            bitcast: false,
            params: 0,
            overflow: false,
        };
        const BITCAST: Self = Self {
            bitcast: true,
            params: 0,
            overflow: false,
        };

        #[inline]
        fn param(idx: usize) -> Self {
            if idx < 64 {
                Self {
                    bitcast: false,
                    params: 1u64 << idx,
                    overflow: false,
                }
            } else {
                Self {
                    bitcast: false,
                    params: 0,
                    overflow: true,
                }
            }
        }

        #[inline]
        fn is_empty(self) -> bool {
            !self.bitcast && self.params == 0 && !self.overflow
        }

        #[inline]
        fn union(self, other: Self) -> Self {
            Self {
                bitcast: self.bitcast || other.bitcast,
                params: self.params | other.params,
                overflow: self.overflow || other.overflow,
            }
        }

        fn instantiate(self, arg_taints: &[Self]) -> Self {
            let mut out = if self.bitcast {
                Self::BITCAST
            } else {
                Self::EMPTY
            };
            let mut mask = self.params;
            while mask != 0 {
                let p = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if let Some(&at) = arg_taints.get(p) {
                    out = out.union(at);
                }
            }
            if self.overflow {
                for &at in arg_taints.iter().skip(64) {
                    out = out.union(at);
                }
            }
            out
        }
    }

    /// May-analysis provenance of guest root descriptor parameters (`0..64`) and/or formal callee
    /// parameters (`0..64`) that an address or PSB pointer value may derive from.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct RootParamSet {
        root_mask: u64,
        unknown: bool,
        va_translated: bool,
        fn_params: u64,
        fn_params_overflow: bool,
    }

    impl RootParamSet {
        const EMPTY: Self = Self {
            root_mask: 0,
            unknown: false,
            va_translated: false,
            fn_params: 0,
            fn_params_overflow: false,
        };
        const UNKNOWN: Self = Self {
            root_mask: 0,
            unknown: true,
            va_translated: false,
            fn_params: 0,
            fn_params_overflow: false,
        };
        const VA_TRANSLATED: Self = Self {
            root_mask: 0,
            unknown: false,
            va_translated: true,
            fn_params: 0,
            fn_params_overflow: false,
        };

        #[inline]
        fn root(param_idx: u32) -> Self {
            if param_idx < 64 {
                Self {
                    root_mask: 1u64 << param_idx,
                    unknown: false,
                    va_translated: false,
                    fn_params: 0,
                    fn_params_overflow: false,
                }
            } else {
                Self::UNKNOWN
            }
        }

        #[inline]
        fn fn_param(idx: usize) -> Self {
            if idx < 64 {
                Self {
                    root_mask: 0,
                    unknown: false,
                    va_translated: false,
                    fn_params: 1u64 << idx,
                    fn_params_overflow: false,
                }
            } else {
                Self {
                    root_mask: 0,
                    unknown: false,
                    va_translated: false,
                    fn_params: 0,
                    fn_params_overflow: true,
                }
            }
        }

        #[inline]
        fn is_empty(self) -> bool {
            self.root_mask == 0
                && !self.unknown
                && !self.va_translated
                && self.fn_params == 0
                && !self.fn_params_overflow
        }

        #[inline]
        fn union(self, other: Self) -> Self {
            Self {
                root_mask: self.root_mask | other.root_mask,
                unknown: self.unknown || other.unknown,
                va_translated: self.va_translated || other.va_translated,
                fn_params: self.fn_params | other.fn_params,
                fn_params_overflow: self.fn_params_overflow || other.fn_params_overflow,
            }
        }

        fn instantiate(self, arg_rps: &[Self]) -> Self {
            let mut out = Self {
                root_mask: self.root_mask,
                unknown: self.unknown,
                va_translated: self.va_translated,
                fn_params: 0,
                fn_params_overflow: false,
            };
            let mut mask = self.fn_params;
            while mask != 0 {
                let p = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                match arg_rps.get(p).copied() {
                    Some(arp) if !arp.is_empty() => out = out.union(arp),
                    _ => out.unknown = true,
                }
            }
            if self.fn_params_overflow {
                for &arp in arg_rps.iter().skip(64) {
                    if arp.is_empty() {
                        out.unknown = true;
                    } else {
                        out = out.union(arp);
                    }
                }
            }
            out
        }
    }

    const MAX_MUTATING_RP_SINKS: usize = 64;
    let merge_rp_sink = |sinks: &mut Vec<(PsbTaint, RootParamSet)>,
                         overflow: &mut bool,
                         taint: PsbTaint,
                         rp: RootParamSet|
     -> bool {
        if taint.is_empty() {
            return false;
        }
        let eff_rp = if rp.is_empty() {
            RootParamSet::UNKNOWN
        } else {
            rp
        };
        if let Some(entry) = sinks.iter_mut().find(|(t, _)| *t == taint) {
            let next = entry.1.union(eff_rp);
            if next != entry.1 {
                entry.1 = next;
                true
            } else {
                false
            }
        } else if sinks.len() < MAX_MUTATING_RP_SINKS {
            sinks.push((taint, eff_rp));
            true
        } else if !*overflow {
            *overflow = true;
            true
        } else {
            false
        }
    };

    // Per-function summary computed to fixed-point over return origins, then propagated across
    // `OpFunctionCall` sinks:
    // - `unrooted`: function performs a direct unrooted PSB conversion.
    // - `unguarded_psb_bitcast`: function performs a non-PSB -> PSB `OpBitcast` not guarded by
    //   an exact `#715` bounds check.
    // - `mutating_sink`: bitcast/param taint reaching a proven mutating memory op (`OpStore` dest,
    //   `OpCopyMemory*` dest, or mutating `OpAtomic*` pointer).
    // - `mutating_rp_sinks`: `(taint, root_param_set)` pairs for each mutating PSB sink so
    //   interprocedural calls only attribute root params of arguments that actually carry taint.
    // - `mutating_rp_overflow`: `true` if `mutating_rp_sinks` exceeded its cap or failed to
    //   converge (fails closed to `mutating_unknown_root = true`).
    // - `untracked_sink`: bitcast/param taint reaching an untracked/escaping consumer or failing
    //   convergence (always fails closed under `uses_unguarded_psb_bitcast`).
    // - `psb_taint_calls`: `(callee_id, arg_taints, arg_rps)` for interprocedural sink propagation.
    // - `param_sinks`: each sink requires caller arguments satisfying `cond`.
    // - `calls`: `(callee_id, arg_origins)` for interprocedural sink propagation.
    #[derive(Default)]
    struct FuncSummary {
        unrooted: bool,
        has_va_guarded_bitcast: bool,
        has_va_guarded_bvh_hook: bool,
        has_va_mutating_sink: bool,
        unguarded_psb_bitcast: bool,
        mutating_sink: PsbTaint,
        mutating_rp_sinks: Vec<(PsbTaint, RootParamSet)>,
        mutating_rp_overflow: bool,
        untracked_sink: PsbTaint,
        psb_taint_calls: Vec<(u32, Vec<PsbTaint>, Vec<RootParamSet>)>,
        param_sinks: Vec<ParamSink>,
        calls: Vec<(u32, Vec<AddrOrigin>)>,
        direct_unrooted_sites: HashSet<u32>,
        param_sink_sites: Vec<(u32, ClauseSet)>,
        call_sites: Vec<(usize, u32, Vec<AddrOrigin>)>,
    }

    let mut fn_index: HashMap<u32, usize> = HashMap::with_capacity(funcs.len());
    for (idx, func) in funcs.iter().enumerate() {
        fn_index.insert(func.id, idx);
    }

    let mut func_return_origins: Vec<AddrOrigin> = vec![AddrOrigin::UNROOTED; funcs.len()];
    let mut can_be_rooted_by_fn: Vec<Option<HashSet<u32>>> = vec![None; funcs.len()];
    let mut psb_ptr_vals_by_fn: Vec<std::collections::HashSet<u32>> = (0..funcs.len())
        .map(|_| std::collections::HashSet::new())
        .collect();
    let mut va_guarded_by_fn: Vec<HashSet<u32>> =
        (0..funcs.len()).map(|_| HashSet::new()).collect();
    let mut va_guarded_convert_by_fn: Vec<HashSet<u32>> =
        (0..funcs.len()).map(|_| HashSet::new()).collect();
    let mut local_vars_by_fn: Vec<std::collections::HashSet<u32>> = (0..funcs.len())
        .map(|_| std::collections::HashSet::new())
        .collect();
    let mut pc_desc_ptr_params_by_fn: Vec<HashMap<u32, u32>> =
        (0..funcs.len()).map(|_| HashMap::new()).collect();
    let mut pc_const_scalar_ptrs_by_fn: Vec<HashSet<u32>> =
        (0..funcs.len()).map(|_| HashSet::new()).collect();
    let mut pc_all_ptr_ids_by_fn: Vec<HashSet<u32>> =
        (0..funcs.len()).map(|_| HashSet::new()).collect();
    let mut val_types_by_fn: Vec<HashMap<u32, u32>> =
        (0..funcs.len()).map(|_| HashMap::new()).collect();
    let mut carry_struct_vals_by_fn: Vec<HashSet<u32>> =
        (0..funcs.len()).map(|_| HashSet::new()).collect();
    let mut shl16_u64_src_by_fn: Vec<HashMap<u32, u32>> =
        (0..funcs.len()).map(|_| HashMap::new()).collect();
    let mut fn_undef_ids_by_fn: Vec<HashSet<u32>> =
        (0..funcs.len()).map(|_| HashSet::new()).collect();
    let mut fn_const_ids_by_fn: Vec<HashSet<u32>> =
        (0..funcs.len()).map(|_| HashSet::new()).collect();
    let mut fn_const_vals_by_fn: Vec<HashMap<u32, ConstInt>> =
        (0..funcs.len()).map(|_| HashMap::new()).collect();
    let mut summaries: Vec<FuncSummary> =
        (0..funcs.len()).map(|_| FuncSummary::default()).collect();

    let origin_of = |origins: &HashMap<u32, AddrOrigin>, id: u32| -> AddrOrigin {
        origins.get(&id).copied().unwrap_or(AddrOrigin::UNROOTED)
    };

    // Bounded outer fixed-point over helper return provenances (e.g. `guarded_load` /
    // `smem_heap_load_dword` returning a 1-hop load from a `TableRooted` address parameter).
    let max_return_iters = funcs.len().min(16) + 2;
    for _ in 0..max_return_iters {
        let mut return_changed = false;

        for (idx, func) in funcs.iter().enumerate() {
            if va_helper_ids.contains(&func.id) || bvh_va_hook_ids.contains(&func.id) {
                // Structurally verified read-only VA->BDA translation helper or BVH VA hook
                // anchored to the private `table_bda` push constants. Keep
                // `func_return_origins[idx] = UNROOTED` so any caller that misuses the returned
                // BDA without passing `collect_va_guarded_bitcasts_in_caller` still fails closed.
                summaries[idx] = FuncSummary::default();
                continue;
            }
            let mut origins: HashMap<u32, AddrOrigin> = HashMap::new();
            let mut psb_ptr_origins: HashMap<u32, AddrOrigin> = HashMap::new();
            let mut psb_ptr_vals: std::collections::HashSet<u32> = std::collections::HashSet::new();
            let mut val_types: HashMap<u32, u32> = HashMap::new();
            let mut carry_struct_vals: std::collections::HashSet<u32> =
                std::collections::HashSet::new();
            let mut pc_ptr_tiers: HashMap<u32, RootTier> = HashMap::new();
            let mut pc_vec_ptr_tiers: HashMap<u32, RootTier> = HashMap::new();
            let mut pc_desc_ptr_params: HashMap<u32, u32> = HashMap::new();
            let mut pc_desc_vec_ptr_params: HashMap<u32, u32> = HashMap::new();
            let mut pc_const_scalar_ptrs: HashSet<u32> = HashSet::new();
            let mut pc_all_ptr_ids: HashSet<u32> = HashSet::new();
            let mut local_vars: HashMap<u32, Option<u32>> = HashMap::new();
            let mut local_stores: HashMap<u32, Vec<u32>> = HashMap::new();
            let mut fn_undef_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
            let mut fn_const_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
            let mut fn_const_vals: HashMap<u32, ConstInt> = HashMap::new();
            // Map `res_id -> src_id` for 64-bit `OpShiftLeftLogical(src, 16)` instructions so
            // `OpShiftRightArithmetic(res_id, 16)` recognizes `gfx10-spv`'s exact canonical 48-bit
            // sign-extension idiom `((addr << 16) >>a 16)` while keeping standalone `<< 16` and
            // arbitrary arithmetic right shifts unrooted.
            let mut shl16_u64_src: HashMap<u32, u32> = HashMap::new();

            for (p_idx, &(p_ty, p_id)) in func.params.iter().enumerate() {
                val_types.insert(p_id, p_ty);
                let origin = AddrOrigin::param(p_idx);
                if psb_ptr_types.contains(&p_ty) {
                    psb_ptr_vals.insert(p_id);
                    psb_ptr_origins.insert(p_id, origin);
                } else {
                    origins.insert(p_id, origin);
                }
            }

            // First scan: classify PushConstant access chains, PSB pointer values, local Function
            // vars/stores, and record SSA IDs whose initial lattice origin is gated on
            // `can_be_rooted`.
            let mut init_origin_ids: Vec<u32> = Vec::new();
            let mut init_psb_ids: Vec<u32> = Vec::new();
            for inst in &func.insts {
                let ops = inst.ops(words);
                match inst.opcode {
                    OP_UNDEF => {
                        if ops.len() == 2 {
                            fn_undef_ids.insert(ops[1]);
                        }
                    }
                    OP_VARIABLE => {
                        if ops.len() >= 3 && ops[2] == STORAGE_CLASS_FUNCTION {
                            let init = ops.get(3).copied();
                            local_vars.insert(ops[1], init);
                        }
                    }
                    OP_STORE => {
                        if ops.len() >= 2 && local_vars.contains_key(&ops[0]) {
                            local_stores.entry(ops[0]).or_default().push(ops[1]);
                        }
                    }
                    OP_ACCESS_CHAIN
                    | OP_IN_BOUNDS_ACCESS_CHAIN
                    | OP_PTR_ACCESS_CHAIN
                    | OP_IN_BOUNDS_PTR_ACCESS_CHAIN => {
                        if ops.len() >= 3 {
                            let res_ty = ops[0];
                            let res_id = ops[1];
                            let base = ops[2];
                            val_types.insert(res_id, res_ty);
                            if psb_ptr_types.contains(&res_ty) {
                                psb_ptr_vals.insert(res_id);
                                init_psb_ids.push(res_id);
                            } else if matches!(
                                inst.opcode,
                                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN
                            ) && ops.len() >= 4
                            {
                                if let Some(&st_ty) = pc_vars.get(&base)
                                    && let Some(member_idx) = const_u32_val(ops[3])
                                    && let Some(&member_ty) = struct_members
                                        .get(&st_ty)
                                        .and_then(|m| m.get(member_idx as usize))
                                {
                                    pc_all_ptr_ids.insert(res_id);
                                    if let Some((telem_pc, telem_lo)) = bvh_telemetry_pc_pair
                                        && base == telem_pc
                                        && (member_idx as usize == telem_lo
                                            || member_idx as usize == telem_lo + 1)
                                        && ops.len() == 4
                                        && int32_types.get(&member_ty) == Some(&0)
                                    {
                                        // Host-injected trailing 2-dword BvhTelemetry counter BDA
                                        // (`NYXIA_RT_BVH_TELEMETRY=1`, `#1019`).
                                        pc_ptr_tiers.insert(res_id, RootTier::Buffer);
                                    } else if let Some(tier) = pc_member_tier(member_idx, member_ty)
                                    {
                                        if ops.len() == 4 {
                                            pc_ptr_tiers.insert(res_id, tier);
                                            pc_vec_ptr_tiers.insert(res_id, tier);
                                        } else if ops.len() == 5
                                            && const_u32_val(ops[4]).is_some_and(|lane| lane <= 1)
                                        {
                                            pc_ptr_tiers.insert(res_id, tier);
                                        }
                                    } else if root_const_scalar_members
                                        .contains(&(member_idx as usize))
                                        && ops.len() == 4
                                        && int32_types.contains_key(&member_ty)
                                    {
                                        // Declared 32-bit scalar guest `RootParamMeta::Constants`
                                        // dword. Keep in `pc_all_ptr_ids` so any chained/nested
                                        // access through this pointer still fails closed.
                                        pc_const_scalar_ptrs.insert(res_id);
                                    }
                                    if let Some(&param_idx) =
                                        root_desc_uvec4_members.get(&(member_idx as usize))
                                        && vec_types.get(&member_ty).is_some_and(
                                            |&(elem, count)| {
                                                count == 4 && int32_types.contains_key(&elem)
                                            },
                                        )
                                    {
                                        if ops.len() == 4 {
                                            pc_desc_ptr_params.insert(res_id, param_idx);
                                            pc_desc_vec_ptr_params.insert(res_id, param_idx);
                                        } else if ops.len() == 5
                                            && const_u32_val(ops[4]).is_some_and(|lane| lane <= 1)
                                        {
                                            pc_desc_ptr_params.insert(res_id, param_idx);
                                        }
                                    }
                                } else if pc_vars.contains_key(&base) {
                                    pc_all_ptr_ids.insert(res_id);
                                } else if pc_all_ptr_ids.contains(&base) {
                                    pc_all_ptr_ids.insert(res_id);
                                    if let Some(&tier) = pc_vec_ptr_tiers.get(&base)
                                        && ops.len() == 4
                                        && const_u32_val(ops[3]).is_some_and(|lane| lane <= 1)
                                    {
                                        pc_ptr_tiers.insert(res_id, tier);
                                    }
                                    if let Some(&param_idx) = pc_desc_vec_ptr_params.get(&base)
                                        && ops.len() == 4
                                        && const_u32_val(ops[3]).is_some_and(|lane| lane <= 1)
                                    {
                                        pc_desc_ptr_params.insert(res_id, param_idx);
                                    }
                                }
                            } else if pc_vars.contains_key(&base) || pc_all_ptr_ids.contains(&base)
                            {
                                pc_all_ptr_ids.insert(res_id);
                            }
                        }
                    }
                    OP_CONVERT_U_TO_PTR => {
                        if ops.len() == 3 {
                            val_types.insert(ops[1], ops[0]);
                            if psb_ptr_types.contains(&ops[0]) {
                                psb_ptr_vals.insert(ops[1]);
                                init_psb_ids.push(ops[1]);
                            }
                        }
                    }
                    OP_PHI => {
                        if ops.len() >= 4 {
                            val_types.insert(ops[1], ops[0]);
                            if psb_ptr_types.contains(&ops[0]) {
                                psb_ptr_vals.insert(ops[1]);
                                init_psb_ids.push(ops[1]);
                            } else {
                                init_origin_ids.push(ops[1]);
                            }
                        }
                    }
                    OP_LOAD
                    | OP_COPY_OBJECT
                    | OP_U_CONVERT
                    | OP_S_CONVERT
                    | OP_CONVERT_PTR_TO_U
                    | OP_BITCAST
                    | OP_I_ADD
                    | OP_I_SUB
                    | OP_I_ADD_CARRY
                    | OP_I_SUB_BORROW
                    | OP_SELECT
                    | OP_SHIFT_LEFT_LOGICAL
                    | OP_SHIFT_RIGHT_LOGICAL
                    | OP_SHIFT_RIGHT_ARITHMETIC
                    | OP_BITWISE_AND
                    | OP_BITWISE_OR
                    | OP_COMPOSITE_CONSTRUCT
                    | OP_COMPOSITE_EXTRACT
                    | OP_VECTOR_SHUFFLE
                    | OP_FUNCTION_CALL
                    | OP_GROUP_NON_UNIFORM_BROADCAST
                    | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
                    | OP_GROUP_NON_UNIFORM_SHUFFLE
                    | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
                    | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
                    | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
                    | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
                    | OP_GROUP_NON_UNIFORM_QUAD_SWAP => {
                        if ops.len() >= 2 {
                            let res_ty = ops[0];
                            let res_id = ops[1];
                            val_types.insert(res_id, res_ty);
                            if inst.opcode == OP_COPY_OBJECT && ops.len() == 3 {
                                if let Some(&tier) = pc_ptr_tiers.get(&ops[2]) {
                                    pc_ptr_tiers.insert(res_id, tier);
                                }
                                if let Some(&tier) = pc_vec_ptr_tiers.get(&ops[2]) {
                                    pc_vec_ptr_tiers.insert(res_id, tier);
                                }
                                if let Some(&param_idx) = pc_desc_ptr_params.get(&ops[2]) {
                                    pc_desc_ptr_params.insert(res_id, param_idx);
                                }
                                if let Some(&param_idx) = pc_desc_vec_ptr_params.get(&ops[2]) {
                                    pc_desc_vec_ptr_params.insert(res_id, param_idx);
                                }
                                if pc_const_scalar_ptrs.contains(&ops[2]) {
                                    pc_const_scalar_ptrs.insert(res_id);
                                }
                                if pc_all_ptr_ids.contains(&ops[2]) {
                                    pc_all_ptr_ids.insert(res_id);
                                }
                            }
                            if psb_ptr_types.contains(&res_ty) {
                                psb_ptr_vals.insert(res_id);
                                init_psb_ids.push(res_id);
                            } else {
                                init_origin_ids.push(res_id);
                            }
                        }
                        if matches!(inst.opcode, OP_I_ADD_CARRY | OP_I_SUB_BORROW) && ops.len() >= 2
                        {
                            carry_struct_vals.insert(ops[1]);
                        }
                        if inst.opcode == OP_SHIFT_LEFT_LOGICAL
                            && ops.len() == 4
                            && int64_types.contains_key(&ops[0])
                            && const_shift_amount(ops[3]) == Some(16)
                        {
                            shl16_u64_src.insert(ops[1], ops[2]);
                        }
                    }
                    _ => {}
                }
            }

            // Derive pure constant expressions inside the function (never including `OpUndef`).
            for _ in 0..16 {
                let mut const_changed = false;
                for inst in &func.insts {
                    let ops = inst.ops(words);
                    let derived_id = match inst.opcode {
                        OP_COPY_OBJECT | OP_U_CONVERT | OP_S_CONVERT | OP_BITCAST | OP_NOT
                            if ops.len() == 3
                                && !psb_ptr_types.contains(&ops[0])
                                && (const_ids.contains(&ops[2])
                                    || fn_const_ids.contains(&ops[2])) =>
                        {
                            Some(ops[1])
                        }
                        OP_I_ADD
                        | OP_I_SUB
                        | OP_SHIFT_RIGHT_LOGICAL
                        | OP_SHIFT_RIGHT_ARITHMETIC
                        | OP_SHIFT_LEFT_LOGICAL
                        | OP_BITWISE_OR
                        | OP_BITWISE_XOR
                        | OP_BITWISE_AND
                            if ops.len() == 4
                                && (const_ids.contains(&ops[2])
                                    || fn_const_ids.contains(&ops[2]))
                                && (const_ids.contains(&ops[3])
                                    || fn_const_ids.contains(&ops[3])) =>
                        {
                            Some(ops[1])
                        }
                        _ => None,
                    };
                    if let Some(id) = derived_id
                        && fn_const_ids.insert(id)
                    {
                        const_changed = true;
                    }
                    let derived_val: Option<ConstInt> = match inst.opcode {
                        OP_COPY_OBJECT if ops.len() == 3 && !psb_ptr_types.contains(&ops[0]) => {
                            match lookup_const_int(&fn_const_vals, ops[2]) {
                                Some(v @ ConstInt::U32(_)) if int32_types.contains_key(&ops[0]) => {
                                    Some(v)
                                }
                                Some(v @ ConstInt::U64(_)) if int64_types.contains_key(&ops[0]) => {
                                    Some(v)
                                }
                                _ => None,
                            }
                        }
                        OP_U_CONVERT if ops.len() == 3 => {
                            match lookup_const_int(&fn_const_vals, ops[2]) {
                                Some(src) if int32_types.contains_key(&ops[0]) => {
                                    Some(ConstInt::U32(src.as_u64() as u32))
                                }
                                Some(src) if int64_types.contains_key(&ops[0]) => {
                                    Some(ConstInt::U64(src.as_u64()))
                                }
                                _ => None,
                            }
                        }
                        OP_S_CONVERT if ops.len() == 3 => {
                            match lookup_const_int(&fn_const_vals, ops[2]) {
                                Some(src) if int32_types.contains_key(&ops[0]) => {
                                    Some(ConstInt::U32(src.as_u64() as u32))
                                }
                                Some(ConstInt::U32(v)) if int64_types.contains_key(&ops[0]) => {
                                    Some(ConstInt::U64((v as i32) as i64 as u64))
                                }
                                Some(ConstInt::U64(v)) if int64_types.contains_key(&ops[0]) => {
                                    Some(ConstInt::U64(v))
                                }
                                _ => None,
                            }
                        }
                        OP_BITCAST if ops.len() == 3 && !psb_ptr_types.contains(&ops[0]) => {
                            match lookup_const_int(&fn_const_vals, ops[2]) {
                                Some(v @ ConstInt::U32(_)) if int32_types.contains_key(&ops[0]) => {
                                    Some(v)
                                }
                                Some(v @ ConstInt::U64(_)) if int64_types.contains_key(&ops[0]) => {
                                    Some(v)
                                }
                                _ => None,
                            }
                        }
                        OP_NOT if ops.len() == 3 => {
                            match lookup_const_int(&fn_const_vals, ops[2]) {
                                Some(ConstInt::U32(v)) if int32_types.contains_key(&ops[0]) => {
                                    Some(ConstInt::U32(!v))
                                }
                                Some(ConstInt::U64(v)) if int64_types.contains_key(&ops[0]) => {
                                    Some(ConstInt::U64(!v))
                                }
                                _ => None,
                            }
                        }
                        OP_SHIFT_RIGHT_LOGICAL
                        | OP_SHIFT_RIGHT_ARITHMETIC
                        | OP_SHIFT_LEFT_LOGICAL
                            if ops.len() == 4 =>
                        {
                            if let (Some(a), Some(b)) = (
                                lookup_const_int(&fn_const_vals, ops[2]),
                                lookup_const_int(&fn_const_vals, ops[3]),
                            ) {
                                let shift_amt = b.as_u64();
                                match a {
                                    ConstInt::U32(av)
                                        if int32_types.contains_key(&ops[0]) && shift_amt < 32 =>
                                    {
                                        let sh = shift_amt as u32;
                                        let v = match inst.opcode {
                                            OP_SHIFT_LEFT_LOGICAL => av << sh,
                                            OP_SHIFT_RIGHT_LOGICAL => av >> sh,
                                            OP_SHIFT_RIGHT_ARITHMETIC => ((av as i32) >> sh) as u32,
                                            _ => unreachable!(),
                                        };
                                        Some(ConstInt::U32(v))
                                    }
                                    ConstInt::U64(av)
                                        if int64_types.contains_key(&ops[0]) && shift_amt < 64 =>
                                    {
                                        let sh = shift_amt as u32;
                                        let v = match inst.opcode {
                                            OP_SHIFT_LEFT_LOGICAL => av << sh,
                                            OP_SHIFT_RIGHT_LOGICAL => av >> sh,
                                            OP_SHIFT_RIGHT_ARITHMETIC => ((av as i64) >> sh) as u64,
                                            _ => unreachable!(),
                                        };
                                        Some(ConstInt::U64(v))
                                    }
                                    _ => None,
                                }
                            } else {
                                None
                            }
                        }
                        OP_I_ADD | OP_I_SUB | OP_BITWISE_OR | OP_BITWISE_XOR | OP_BITWISE_AND
                            if ops.len() == 4 =>
                        {
                            match (
                                lookup_const_int(&fn_const_vals, ops[2]),
                                lookup_const_int(&fn_const_vals, ops[3]),
                            ) {
                                (Some(ConstInt::U32(av)), Some(ConstInt::U32(bv)))
                                    if int32_types.contains_key(&ops[0]) =>
                                {
                                    let v = match inst.opcode {
                                        OP_I_ADD => av.wrapping_add(bv),
                                        OP_I_SUB => av.wrapping_sub(bv),
                                        OP_BITWISE_OR => av | bv,
                                        OP_BITWISE_XOR => av ^ bv,
                                        OP_BITWISE_AND => av & bv,
                                        _ => unreachable!(),
                                    };
                                    Some(ConstInt::U32(v))
                                }
                                (Some(ConstInt::U64(av)), Some(ConstInt::U64(bv)))
                                    if int64_types.contains_key(&ops[0]) =>
                                {
                                    let v = match inst.opcode {
                                        OP_I_ADD => av.wrapping_add(bv),
                                        OP_I_SUB => av.wrapping_sub(bv),
                                        OP_BITWISE_OR => av | bv,
                                        OP_BITWISE_XOR => av ^ bv,
                                        OP_BITWISE_AND => av & bv,
                                        _ => unreachable!(),
                                    };
                                    Some(ConstInt::U64(v))
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    };
                    if let Some(val) = derived_val
                        && fn_const_vals.insert(ops[1], val).is_none()
                    {
                        const_changed = true;
                    }
                }
                if !const_changed {
                    break;
                }
            }

            // Heuristic matching untaken-predecessor SSA arms emitted by `gfx10-spv`:
            // `OpUndef` is ignored alongside `const_zero_ids` only in `OpPhi`/`OpSelect`
            // (without proving branch unreachability) and stays excluded from `const_ids` /
            // `fn_const_ids` so bitwise ops with undef remain unrooted.
            let is_zero_or_undef = |id: u32| -> bool {
                const_zero_ids.contains(&id)
                    || undef_ids.contains(&id)
                    || fn_undef_ids.contains(&id)
            };
            let is_const_expr =
                |id: u32| -> bool { const_ids.contains(&id) || fn_const_ids.contains(&id) };

            // Compute a conservative syntactic over-approximation of SSA values that can possibly
            // derive from rooted sources (`func.params`, PushConstant root pointers, or defined
            // `OpFunctionCall` returns) once per function. Only those values start at optimistic
            // `AddrOrigin::TOP`; pure integer loop counters (`i = OpPhi(0, i + 1)`) and offsets
            // derived solely from constants/counters start at `AddrOrigin::UNROOTED` so they cannot
            // poison `OpIAdd(BufferRooted, offset)` to `TOP -> UNROOTED`.
            //
            // Track `can_be_table` separately from `can_be_rooted` so a 1-hop `OpLoad` from a
            // `BufferRooted` (non-`TableRooted`) address cannot enter `can_be_rooted` and form a
            // `TOP` cycle through a data-dependent stride (`i_next = i + load(base + i)`).
            let can_be_rooted = can_be_rooted_by_fn[idx].get_or_insert_with(|| {
                let mut can_be_table: HashSet<u32> = HashSet::new();
                let mut can_be_rooted: HashSet<u32> = HashSet::new();
                let mut can_be_table_locals: HashSet<u32> = HashSet::new();
                let mut can_be_rooted_locals: HashSet<u32> = HashSet::new();

                for &(_, p_id) in &func.params {
                    can_be_table.insert(p_id);
                    can_be_rooted.insert(p_id);
                }
                for inst in &func.insts {
                    let ops = inst.ops(words);
                    match inst.opcode {
                        OP_LOAD if ops.len() >= 3 => {
                            if let Some(&tier) = pc_ptr_tiers.get(&ops[2]) {
                                can_be_rooted.insert(ops[1]);
                                if tier == RootTier::Table {
                                    can_be_table.insert(ops[1]);
                                }
                            }
                        }
                        OP_FUNCTION_CALL if ops.len() >= 3 => {
                            if fn_index.contains_key(&ops[2]) {
                                can_be_table.insert(ops[1]);
                                can_be_rooted.insert(ops[1]);
                            }
                        }
                        _ => {}
                    }
                }

                let prop_from = |src: u32,
                                 dst: u32,
                                 table: &mut HashSet<u32>,
                                 rooted: &mut HashSet<u32>,
                                 changed: &mut bool| {
                    if table.contains(&src) && table.insert(dst) {
                        *changed = true;
                    }
                    if rooted.contains(&src) && rooted.insert(dst) {
                        *changed = true;
                    }
                };

                loop {
                    let mut changed = false;
                    for (&var_id, &init_opt) in &local_vars {
                        if let Some(init) = init_opt
                            && !const_zero_ids.contains(&init)
                        {
                            if can_be_table.contains(&init) && can_be_table_locals.insert(var_id) {
                                changed = true;
                            }
                            if can_be_rooted.contains(&init) && can_be_rooted_locals.insert(var_id)
                            {
                                changed = true;
                            }
                        }
                        if let Some(vals) = local_stores.get(&var_id) {
                            for &v in vals {
                                if const_zero_ids.contains(&v) {
                                    continue;
                                }
                                if can_be_table.contains(&v) && can_be_table_locals.insert(var_id) {
                                    changed = true;
                                }
                                if can_be_rooted.contains(&v) && can_be_rooted_locals.insert(var_id)
                                {
                                    changed = true;
                                }
                            }
                        }
                    }
                    for inst in &func.insts {
                        let ops = inst.ops(words);
                        match inst.opcode {
                            OP_LOAD if ops.len() >= 3 => {
                                let ptr = ops[2];
                                if local_vars.contains_key(&ptr) {
                                    if can_be_table_locals.contains(&ptr)
                                        && can_be_table.insert(ops[1])
                                    {
                                        changed = true;
                                    }
                                    if can_be_rooted_locals.contains(&ptr)
                                        && can_be_rooted.insert(ops[1])
                                    {
                                        changed = true;
                                    }
                                } else if psb_ptr_vals.contains(&ptr)
                                    && can_be_table.contains(&ptr)
                                    && can_be_rooted.insert(ops[1])
                                {
                                    // `demote_load()` can only produce `BufferRooted` from a
                                    // `TableRooted` pointer, never `TableRooted`.
                                    changed = true;
                                }
                            }
                            OP_CONVERT_U_TO_PTR
                                if ops.len() == 3 && psb_ptr_types.contains(&ops[0]) =>
                            {
                                prop_from(
                                    ops[2],
                                    ops[1],
                                    &mut can_be_table,
                                    &mut can_be_rooted,
                                    &mut changed,
                                );
                            }
                            OP_CONVERT_PTR_TO_U if ops.len() == 3 => {
                                prop_from(
                                    ops[2],
                                    ops[1],
                                    &mut can_be_table,
                                    &mut can_be_rooted,
                                    &mut changed,
                                );
                            }
                            OP_ACCESS_CHAIN
                            | OP_IN_BOUNDS_ACCESS_CHAIN
                            | OP_PTR_ACCESS_CHAIN
                            | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                                if ops.len() >= 3 && psb_ptr_types.contains(&ops[0]) =>
                            {
                                prop_from(
                                    ops[2],
                                    ops[1],
                                    &mut can_be_table,
                                    &mut can_be_rooted,
                                    &mut changed,
                                );
                            }
                            OP_COPY_OBJECT | OP_U_CONVERT | OP_S_CONVERT if ops.len() == 3 => {
                                prop_from(
                                    ops[2],
                                    ops[1],
                                    &mut can_be_table,
                                    &mut can_be_rooted,
                                    &mut changed,
                                );
                            }
                            OP_GROUP_NON_UNIFORM_BROADCAST
                            | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
                            | OP_GROUP_NON_UNIFORM_SHUFFLE
                            | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
                            | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
                            | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
                            | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
                            | OP_GROUP_NON_UNIFORM_QUAD_SWAP
                                if ops.len() >= 4 =>
                            {
                                prop_from(
                                    ops[3],
                                    ops[1],
                                    &mut can_be_table,
                                    &mut can_be_rooted,
                                    &mut changed,
                                );
                            }
                            OP_BITCAST if ops.len() == 3 => {
                                let src_is_vec4 = val_types
                                    .get(&ops[2])
                                    .and_then(|ty| vec_types.get(ty))
                                    .is_some_and(|&(_, count)| count == 4);
                                let dst_is_vec4 =
                                    vec_types.get(&ops[0]).is_some_and(|&(_, count)| count == 4);
                                if !(src_is_vec4 && !dst_is_vec4) {
                                    prop_from(
                                        ops[2],
                                        ops[1],
                                        &mut can_be_table,
                                        &mut can_be_rooted,
                                        &mut changed,
                                    );
                                }
                            }
                            OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL if ops.len() == 4 => {
                                let shift = const_shift_amount(ops[3]);
                                if shift == Some(0)
                                    || (shift == Some(32) && int64_types.contains_key(&ops[0]))
                                {
                                    prop_from(
                                        ops[2],
                                        ops[1],
                                        &mut can_be_table,
                                        &mut can_be_rooted,
                                        &mut changed,
                                    );
                                }
                            }
                            OP_SHIFT_RIGHT_ARITHMETIC if ops.len() == 4 => {
                                if const_shift_amount(ops[3]) == Some(0) {
                                    prop_from(
                                        ops[2],
                                        ops[1],
                                        &mut can_be_table,
                                        &mut can_be_rooted,
                                        &mut changed,
                                    );
                                } else if int64_types.contains_key(&ops[0])
                                    && const_shift_amount(ops[3]) == Some(16)
                                    && let Some(&src) = shl16_u64_src.get(&ops[2])
                                {
                                    prop_from(
                                        src,
                                        ops[1],
                                        &mut can_be_table,
                                        &mut can_be_rooted,
                                        &mut changed,
                                    );
                                }
                            }
                            OP_I_ADD | OP_I_SUB | OP_I_ADD_CARRY | OP_I_SUB_BORROW
                            | OP_BITWISE_OR | OP_BITWISE_AND
                                if ops.len() == 4 =>
                            {
                                prop_from(
                                    ops[2],
                                    ops[1],
                                    &mut can_be_table,
                                    &mut can_be_rooted,
                                    &mut changed,
                                );
                                prop_from(
                                    ops[3],
                                    ops[1],
                                    &mut can_be_table,
                                    &mut can_be_rooted,
                                    &mut changed,
                                );
                            }
                            OP_COMPOSITE_EXTRACT if ops.len() >= 4 => {
                                let comp = ops[2];
                                let idx0 = ops[3];
                                let skip = (carry_struct_vals.contains(&comp) && idx0 != 0)
                                    || (val_types
                                        .get(&comp)
                                        .and_then(|ty| vec_types.get(ty))
                                        .is_some_and(|&(_, count)| count == 4)
                                        && idx0 > 1);
                                if !skip {
                                    prop_from(
                                        comp,
                                        ops[1],
                                        &mut can_be_table,
                                        &mut can_be_rooted,
                                        &mut changed,
                                    );
                                }
                            }
                            OP_VECTOR_SHUFFLE if ops.len() >= 5 => {
                                let v1 = ops[2];
                                let v2 = ops[3];
                                let v1_len = val_types
                                    .get(&v1)
                                    .and_then(|ty| vec_types.get(ty))
                                    .map(|&(_, n)| n)
                                    .unwrap_or(0);
                                let v2_is_vec4 = val_types
                                    .get(&v2)
                                    .and_then(|ty| vec_types.get(ty))
                                    .is_some_and(|&(_, n)| n == 4);
                                for &sel in &ops[4..] {
                                    if sel < v1_len {
                                        if !(v1_len == 4 && sel > 1) {
                                            prop_from(
                                                v1,
                                                ops[1],
                                                &mut can_be_table,
                                                &mut can_be_rooted,
                                                &mut changed,
                                            );
                                        }
                                    } else if v1_len > 0 && sel != u32::MAX {
                                        let lane = sel - v1_len;
                                        if !(v2_is_vec4 && lane > 1) {
                                            prop_from(
                                                v2,
                                                ops[1],
                                                &mut can_be_table,
                                                &mut can_be_rooted,
                                                &mut changed,
                                            );
                                        }
                                    }
                                }
                            }
                            OP_COMPOSITE_CONSTRUCT if ops.len() >= 3 => {
                                let is_vec4_scalars = ops.len() == 6
                                    && vec_types.get(&ops[0]).is_some_and(|&(_, count)| count == 4);
                                let elems = if is_vec4_scalars {
                                    &ops[2..4]
                                } else {
                                    &ops[2..]
                                };
                                for &elem in elems {
                                    prop_from(
                                        elem,
                                        ops[1],
                                        &mut can_be_table,
                                        &mut can_be_rooted,
                                        &mut changed,
                                    );
                                }
                            }
                            OP_SELECT if ops.len() == 5 => {
                                if !is_zero_or_undef(ops[3]) {
                                    prop_from(
                                        ops[3],
                                        ops[1],
                                        &mut can_be_table,
                                        &mut can_be_rooted,
                                        &mut changed,
                                    );
                                }
                                if !is_zero_or_undef(ops[4]) {
                                    prop_from(
                                        ops[4],
                                        ops[1],
                                        &mut can_be_table,
                                        &mut can_be_rooted,
                                        &mut changed,
                                    );
                                }
                            }
                            OP_PHI if ops.len() >= 4 => {
                                let mut i = 2;
                                while i + 1 < ops.len() {
                                    let val_id = ops[i];
                                    if !is_zero_or_undef(val_id) {
                                        prop_from(
                                            val_id,
                                            ops[1],
                                            &mut can_be_table,
                                            &mut can_be_rooted,
                                            &mut changed,
                                        );
                                    }
                                    i += 2;
                                }
                            }
                            _ => {}
                        }
                    }
                    if !changed {
                        break;
                    }
                }
                can_be_rooted
            });

            let init_origin = |id: u32| -> AddrOrigin {
                if can_be_rooted.contains(&id) {
                    AddrOrigin::TOP
                } else {
                    AddrOrigin::UNROOTED
                }
            };
            for id in init_origin_ids {
                origins.entry(id).or_insert_with(|| init_origin(id));
            }
            for id in init_psb_ids {
                psb_ptr_origins.entry(id).or_insert_with(|| init_origin(id));
            }

            // Fixed-point provenance propagation inside the function (bounded iterations).
            for _ in 0..16 {
                let mut changed = false;
                for inst in &func.insts {
                    let ops = inst.ops(words);
                    let mut next_val: Option<(u32, AddrOrigin)> = None;
                    let mut next_psb: Option<(u32, AddrOrigin)> = None;

                    match inst.opcode {
                        OP_LOAD if ops.len() >= 3 => {
                            let ptr = ops[2];
                            let o = if let Some(&tier) = pc_ptr_tiers.get(&ptr) {
                                AddrOrigin::from_tier(tier)
                            } else if let Some(&init_opt) = local_vars.get(&ptr) {
                                let stores = local_stores.get(&ptr);
                                let mut acc: Option<AddrOrigin> = None;
                                if let Some(init) = init_opt
                                    && !const_zero_ids.contains(&init)
                                {
                                    acc = Some(origin_of(&origins, init));
                                }
                                if let Some(vals) = stores {
                                    for &v in vals {
                                        if const_zero_ids.contains(&v) {
                                            continue;
                                        }
                                        let vo = origin_of(&origins, v);
                                        acc = Some(match acc {
                                            Some(cur) => cur.intersect(vo),
                                            None => vo,
                                        });
                                    }
                                }
                                acc.unwrap_or(AddrOrigin::UNROOTED)
                            } else if psb_ptr_vals.contains(&ptr) {
                                origin_of(&psb_ptr_origins, ptr).demote_load()
                            } else {
                                AddrOrigin::UNROOTED
                            };
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], o));
                            } else {
                                next_val = Some((ops[1], o));
                            }
                        }
                        OP_CONVERT_U_TO_PTR
                            if ops.len() == 3 && psb_ptr_types.contains(&ops[0]) =>
                        {
                            next_psb = Some((ops[1], origin_of(&origins, ops[2])));
                        }
                        OP_CONVERT_PTR_TO_U if ops.len() == 3 => {
                            let o = if psb_ptr_vals.contains(&ops[2]) {
                                origin_of(&psb_ptr_origins, ops[2])
                            } else {
                                origin_of(&origins, ops[2])
                            };
                            next_val = Some((ops[1], o));
                        }
                        OP_ACCESS_CHAIN
                        | OP_IN_BOUNDS_ACCESS_CHAIN
                        | OP_PTR_ACCESS_CHAIN
                        | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                            if ops.len() >= 3 && psb_ptr_types.contains(&ops[0]) =>
                        {
                            next_psb = Some((ops[1], origin_of(&psb_ptr_origins, ops[2])));
                        }
                        OP_COPY_OBJECT if ops.len() == 3 => {
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], origin_of(&psb_ptr_origins, ops[2])));
                            } else {
                                next_val = Some((ops[1], origin_of(&origins, ops[2])));
                            }
                        }
                        OP_GROUP_NON_UNIFORM_BROADCAST
                        | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
                        | OP_GROUP_NON_UNIFORM_SHUFFLE
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
                        | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
                        | OP_GROUP_NON_UNIFORM_QUAD_SWAP
                            if ops.len() >= 4 =>
                        {
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], origin_of(&psb_ptr_origins, ops[3])));
                            } else {
                                next_val = Some((ops[1], origin_of(&origins, ops[3])));
                            }
                        }
                        OP_U_CONVERT | OP_S_CONVERT if ops.len() == 3 => {
                            next_val = Some((ops[1], origin_of(&origins, ops[2])));
                        }
                        OP_BITCAST if ops.len() == 3 => {
                            let src_is_vec4 = val_types
                                .get(&ops[2])
                                .and_then(|ty| vec_types.get(ty))
                                .is_some_and(|&(_, count)| count == 4);
                            let dst_is_vec4 =
                                vec_types.get(&ops[0]).is_some_and(|&(_, count)| count == 4);
                            let src_o = if src_is_vec4 && !dst_is_vec4 {
                                // Reinterpreting a 4-lane vector (whose lanes 2..=3 hold unrooted
                                // metadata) into a non-vec4 shape breaks the `lane <= 1` guard in
                                // `OpCompositeExtract` / `OpVectorShuffle` (e.g. `uvec4 -> u64vec2`
                                // lane 1). Fail closed to `UNROOTED`.
                                AddrOrigin::UNROOTED
                            } else if psb_ptr_vals.contains(&ops[2]) {
                                origin_of(&psb_ptr_origins, ops[2])
                            } else {
                                origin_of(&origins, ops[2])
                            };
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], src_o));
                            } else {
                                next_val = Some((ops[1], src_o));
                            }
                        }
                        OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL if ops.len() == 4 => {
                            let shift = const_shift_amount(ops[3]);
                            let o = if shift == Some(0)
                                || (shift == Some(32) && int64_types.contains_key(&ops[0]))
                            {
                                origin_of(&origins, ops[2])
                            } else {
                                AddrOrigin::UNROOTED
                            };
                            next_val = Some((ops[1], o));
                        }
                        OP_SHIFT_RIGHT_ARITHMETIC if ops.len() == 4 => {
                            let o = if const_shift_amount(ops[3]) == Some(0) {
                                origin_of(&origins, ops[2])
                            } else if int64_types.contains_key(&ops[0])
                                && const_shift_amount(ops[3]) == Some(16)
                                && let Some(&src) = shl16_u64_src.get(&ops[2])
                            {
                                // Preserve provenance across the exact 48-bit canonical
                                // sign-extension pair `((addr << 16) >>a 16)` emitted by
                                // `gfx10-spv` for V# buffer and heap base addresses.
                                origin_of(&origins, src)
                            } else {
                                AddrOrigin::UNROOTED
                            };
                            next_val = Some((ops[1], o));
                        }
                        OP_I_ADD | OP_I_SUB | OP_I_ADD_CARRY | OP_I_SUB_BORROW
                            if ops.len() == 4 =>
                        {
                            let o = origin_of(&origins, ops[2]).union(origin_of(&origins, ops[3]));
                            next_val = Some((ops[1], o));
                        }
                        OP_BITWISE_OR if ops.len() == 4 => {
                            let a = ops[2];
                            let b = ops[3];
                            let o = if is_const_expr(b) {
                                origin_of(&origins, a)
                            } else if is_const_expr(a) {
                                origin_of(&origins, b)
                            } else {
                                origin_of(&origins, a).intersect(origin_of(&origins, b))
                            };
                            next_val = Some((ops[1], o));
                        }
                        OP_BITWISE_AND if ops.len() == 4 => {
                            let a = ops[2];
                            let b = ops[3];
                            let o = if is_const_expr(b) && is_const_expr(a) {
                                AddrOrigin::UNROOTED
                            } else if is_const_expr(b) {
                                if is_rooted_and_mask(ops[0], b, &fn_const_vals) {
                                    origin_of(&origins, a)
                                } else {
                                    AddrOrigin::UNROOTED
                                }
                            } else if is_const_expr(a) {
                                if is_rooted_and_mask(ops[0], a, &fn_const_vals) {
                                    origin_of(&origins, b)
                                } else {
                                    AddrOrigin::UNROOTED
                                }
                            } else {
                                origin_of(&origins, a).intersect(origin_of(&origins, b))
                            };
                            next_val = Some((ops[1], o));
                        }
                        OP_COMPOSITE_EXTRACT if ops.len() >= 4 => {
                            let comp = ops[2];
                            let idx0 = ops[3];
                            let o = if carry_struct_vals.contains(&comp) {
                                if idx0 == 0 {
                                    origin_of(&origins, comp)
                                } else {
                                    AddrOrigin::UNROOTED
                                }
                            } else if val_types
                                .get(&comp)
                                .and_then(|ty| vec_types.get(ty))
                                .is_some_and(|&(_, count)| count == 4)
                            {
                                if idx0 <= 1 {
                                    origin_of(&origins, comp)
                                } else {
                                    AddrOrigin::UNROOTED
                                }
                            } else {
                                origin_of(&origins, comp)
                            };
                            next_val = Some((ops[1], o));
                        }
                        OP_VECTOR_SHUFFLE if ops.len() >= 5 => {
                            let v1 = ops[2];
                            let v2 = ops[3];
                            let v1_len = val_types
                                .get(&v1)
                                .and_then(|ty| vec_types.get(ty))
                                .map(|&(_, n)| n)
                                .unwrap_or(0);
                            let v2_is_vec4 = val_types
                                .get(&v2)
                                .and_then(|ty| vec_types.get(ty))
                                .is_some_and(|&(_, n)| n == 4);
                            let mut acc: Option<AddrOrigin> = None;
                            for &sel in &ops[4..] {
                                let lane_o = if sel < v1_len {
                                    if v1_len == 4 && sel > 1 {
                                        AddrOrigin::UNROOTED
                                    } else {
                                        origin_of(&origins, v1)
                                    }
                                } else if v1_len > 0 && sel != u32::MAX {
                                    let lane = sel - v1_len;
                                    if v2_is_vec4 && lane > 1 {
                                        AddrOrigin::UNROOTED
                                    } else {
                                        origin_of(&origins, v2)
                                    }
                                } else {
                                    AddrOrigin::UNROOTED
                                };
                                acc = Some(match acc {
                                    Some(cur) => cur.intersect(lane_o),
                                    None => lane_o,
                                });
                            }
                            next_val = Some((ops[1], acc.unwrap_or(AddrOrigin::UNROOTED)));
                        }
                        OP_COMPOSITE_CONSTRUCT if ops.len() >= 3 => {
                            let is_vec4_scalars = ops.len() == 6
                                && vec_types.get(&ops[0]).is_some_and(|&(_, count)| count == 4);
                            let elems = if is_vec4_scalars {
                                &ops[2..4]
                            } else {
                                &ops[2..]
                            };
                            let mut acc = origin_of(&origins, elems[0]);
                            for &elem in &elems[1..] {
                                acc = acc.intersect(origin_of(&origins, elem));
                            }
                            next_val = Some((ops[1], acc));
                        }
                        OP_SELECT if ops.len() == 5 => {
                            let a = ops[3];
                            let b = ops[4];
                            let is_psb = psb_ptr_types.contains(&ops[0]);
                            let map = if is_psb { &psb_ptr_origins } else { &origins };
                            let a_ignored = is_zero_or_undef(a);
                            let b_ignored = is_zero_or_undef(b);
                            let o = match (a_ignored, b_ignored) {
                                (true, true) => AddrOrigin::UNROOTED,
                                (true, false) => origin_of(map, b),
                                (false, true) => origin_of(map, a),
                                (false, false) => origin_of(map, a).intersect(origin_of(map, b)),
                            };
                            if is_psb {
                                next_psb = Some((ops[1], o));
                            } else {
                                next_val = Some((ops[1], o));
                            }
                        }
                        OP_PHI if ops.len() >= 4 => {
                            let is_psb = psb_ptr_types.contains(&ops[0]);
                            let map = if is_psb { &psb_ptr_origins } else { &origins };
                            let mut acc: Option<AddrOrigin> = None;
                            let mut i = 2;
                            while i + 1 < ops.len() {
                                let val_id = ops[i];
                                if !is_zero_or_undef(val_id) {
                                    let vo = origin_of(map, val_id);
                                    acc = Some(match acc {
                                        Some(cur) => cur.intersect(vo),
                                        None => vo,
                                    });
                                }
                                i += 2;
                            }
                            let o = acc.unwrap_or(AddrOrigin::UNROOTED);
                            if is_psb {
                                next_psb = Some((ops[1], o));
                            } else {
                                next_val = Some((ops[1], o));
                            }
                        }
                        OP_FUNCTION_CALL if ops.len() >= 3 => {
                            let callee = ops[2];
                            let o = if let Some(&c_idx) = fn_index.get(&callee) {
                                let callee_ret = func_return_origins[c_idx];
                                if callee_ret == AddrOrigin::UNROOTED {
                                    AddrOrigin::UNROOTED
                                } else {
                                    let arg_origins: Vec<AddrOrigin> = ops[3..]
                                        .iter()
                                        .map(|&a| {
                                            if psb_ptr_vals.contains(&a) {
                                                origin_of(&psb_ptr_origins, a)
                                            } else {
                                                origin_of(&origins, a)
                                            }
                                        })
                                        .collect();
                                    callee_ret.instantiate(&arg_origins)
                                }
                            } else {
                                AddrOrigin::UNROOTED
                            };
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], o));
                            } else {
                                next_val = Some((ops[1], o));
                            }
                        }
                        _ => {}
                    }

                    if let Some((res_id, new_origin)) = next_val
                        && origins.get(&res_id).copied() != Some(new_origin)
                    {
                        origins.insert(res_id, new_origin);
                        changed = true;
                    }
                    if let Some((res_id, new_origin)) = next_psb
                        && psb_ptr_origins.get(&res_id).copied() != Some(new_origin)
                    {
                        psb_ptr_origins.insert(res_id, new_origin);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }

            // Clamp any unreachable self-referential values still at TOP back to UNROOTED.
            for origin in origins.values_mut() {
                if origin.top {
                    *origin = AddrOrigin::UNROOTED;
                }
            }
            for origin in psb_ptr_origins.values_mut() {
                if origin.top {
                    *origin = AddrOrigin::UNROOTED;
                }
            }

            // Collect direct PSB conversion sites, outgoing function calls, and return provenance.
            let va_guarded = collect_va_guarded_bitcasts_in_caller(
                words,
                func,
                &va_helper_ids,
                &bvh_va_hook_ids,
                int_types,
                int32_types,
                int64_types,
                float_types,
                vec_types,
                struct_members,
                member_offsets,
                ptr_types,
                psb_ptr_types,
                &psb_ptr_vals,
                const_u32_words,
                const_u64_words,
                const_true_ids,
                const_false_ids,
            );
            let va_guarded_ids = va_guarded.guarded_bitcast_ids;
            let va_guarded_convert_ids = va_guarded.guarded_convert_u_to_ptr_ids;
            let mut unrooted = false;
            let mut has_va_guarded_bitcast = false;
            let mut has_va_guarded_bvh_hook = false;
            let mut has_non_psb_bitcast = false;
            let mut param_sinks: Vec<ParamSink> = Vec::new();
            let mut calls: Vec<(u32, Vec<AddrOrigin>)> = Vec::new();
            let mut direct_unrooted_sites: HashSet<u32> = HashSet::new();
            let mut param_sink_sites: Vec<(u32, ClauseSet)> = Vec::new();
            let mut call_sites: Vec<(usize, u32, Vec<AddrOrigin>)> = Vec::new();
            let mut ret_acc: Option<AddrOrigin> = None;

            for inst in &func.insts {
                let ops = inst.ops(words);
                match inst.opcode {
                    OP_CONVERT_U_TO_PTR if ops.len() == 3 && psb_ptr_types.contains(&ops[0]) => {
                        if va_guarded_convert_ids.contains(&ops[1]) {
                            has_va_guarded_bitcast = true;
                            has_va_guarded_bvh_hook = true;
                        } else {
                            let addr_origin = origin_of(&origins, ops[2]);
                            if !addr_origin.is_concretely_rooted() {
                                if addr_origin.buf_cond.is_empty()
                                    && !addr_origin.buf_cond.has_overflow()
                                {
                                    unrooted = true;
                                    if build_site_plan {
                                        direct_unrooted_sites.insert(ops[1]);
                                    }
                                } else {
                                    if addr_origin.buf_cond.is_empty() {
                                        // Overflowed DNF with zero surviving clauses: conservatively
                                        // flag unrooted for analysis while recording in
                                        // `param_sink_sites` so `fssm_va_rewrite` sees
                                        // `has_overflow()` and fails closed.
                                        unrooted = true;
                                    }
                                    let sink = ParamSink {
                                        cond: addr_origin.buf_cond,
                                    };
                                    if !param_sinks.contains(&sink) {
                                        param_sinks.push(sink);
                                    }
                                    if build_site_plan {
                                        param_sink_sites.push((ops[1], addr_origin.buf_cond));
                                    }
                                }
                            }
                        }
                    }
                    OP_BITCAST
                        if ops.len() == 3
                            && psb_ptr_types.contains(&ops[0])
                            && !psb_ptr_vals.contains(&ops[2]) =>
                    {
                        if va_guarded_ids.contains(&ops[1]) {
                            has_va_guarded_bitcast = true;
                        } else {
                            has_non_psb_bitcast = true;
                            let addr_origin = origin_of(&origins, ops[2]);
                            if !addr_origin.is_concretely_rooted() {
                                if addr_origin.buf_cond.is_empty()
                                    && !addr_origin.buf_cond.has_overflow()
                                {
                                    unrooted = true;
                                    if build_site_plan {
                                        direct_unrooted_sites.insert(ops[1]);
                                    }
                                } else {
                                    if addr_origin.buf_cond.is_empty() {
                                        // Overflowed DNF with zero surviving clauses: conservatively
                                        // flag unrooted for analysis while recording in
                                        // `param_sink_sites` so `fssm_va_rewrite` sees
                                        // `has_overflow()` and fails closed.
                                        unrooted = true;
                                    }
                                    let sink = ParamSink {
                                        cond: addr_origin.buf_cond,
                                    };
                                    if !param_sinks.contains(&sink) {
                                        param_sinks.push(sink);
                                    }
                                    if build_site_plan {
                                        param_sink_sites.push((ops[1], addr_origin.buf_cond));
                                    }
                                }
                            }
                        }
                    }
                    OP_FUNCTION_CALL if ops.len() >= 3 => {
                        let callee = ops[2];
                        let arg_origins: Vec<AddrOrigin> = ops[3..]
                            .iter()
                            .map(|&a| {
                                if psb_ptr_vals.contains(&a) {
                                    origin_of(&psb_ptr_origins, a)
                                } else {
                                    origin_of(&origins, a)
                                }
                            })
                            .collect();
                        if build_site_plan {
                            call_sites.push((inst.start, callee, arg_origins.clone()));
                        }
                        calls.push((callee, arg_origins));
                    }
                    OP_RETURN_VALUE if ops.len() == 1 => {
                        let ret_id = ops[0];
                        if !const_zero_ids.contains(&ret_id) {
                            let ro = if psb_ptr_vals.contains(&ret_id) {
                                origin_of(&psb_ptr_origins, ret_id)
                            } else {
                                origin_of(&origins, ret_id)
                            };
                            ret_acc = Some(match ret_acc {
                                Some(cur) => cur.intersect(ro),
                                None => ro,
                            });
                        }
                    }
                    _ => {}
                }
            }

            let unguarded_psb_bitcast = has_non_psb_bitcast
                && has_unguarded_psb_bitcast(
                    words,
                    func,
                    int32_types,
                    float32_types,
                    vec_types,
                    ptr_types,
                    psb_ptr_types,
                    &psb_ptr_vals,
                    const_u32_words,
                    &va_guarded_ids,
                );
            psb_ptr_vals_by_fn[idx] = psb_ptr_vals;
            va_guarded_by_fn[idx] = va_guarded_ids;
            va_guarded_convert_by_fn[idx] = va_guarded_convert_ids;
            local_vars_by_fn[idx] = local_vars.into_keys().collect();
            pc_desc_ptr_params_by_fn[idx] = pc_desc_ptr_params;
            pc_const_scalar_ptrs_by_fn[idx] = pc_const_scalar_ptrs;
            pc_all_ptr_ids_by_fn[idx] = pc_all_ptr_ids;
            val_types_by_fn[idx] = val_types;
            carry_struct_vals_by_fn[idx] = carry_struct_vals;
            shl16_u64_src_by_fn[idx] = shl16_u64_src;
            fn_undef_ids_by_fn[idx] = fn_undef_ids;
            fn_const_ids_by_fn[idx] = fn_const_ids;
            fn_const_vals_by_fn[idx] = fn_const_vals;
            let new_ret = ret_acc.unwrap_or(AddrOrigin::UNROOTED);
            if func_return_origins[idx] != new_ret {
                func_return_origins[idx] = new_ret;
                return_changed = true;
            }
            summaries[idx] = FuncSummary {
                unrooted,
                has_va_guarded_bitcast,
                has_va_guarded_bvh_hook,
                has_va_mutating_sink: false,
                unguarded_psb_bitcast,
                mutating_sink: PsbTaint::EMPTY,
                mutating_rp_sinks: Vec::new(),
                mutating_rp_overflow: false,
                untracked_sink: PsbTaint::EMPTY,
                psb_taint_calls: Vec::new(),
                param_sinks,
                calls,
                direct_unrooted_sites,
                param_sink_sites,
                call_sites,
            };
        }

        if !return_changed {
            break;
        }
    }

    // Interprocedural read-only PSB-bitcast taint analysis (#730):
    // Even when a non-PSB -> `PhysicalStorageBuffer` `OpBitcast` passes the exact `#715`
    // bounds check, fail closed unless every derived pointer is proven read-only (`OpLoad` /
    // `OpAtomicLoad`).
    let mut func_ret_taints: Vec<PsbTaint> = vec![PsbTaint::EMPTY; funcs.len()];
    let mut func_ret_rps: Vec<RootParamSet> = vec![RootParamSet::EMPTY; funcs.len()];
    let mut ret_taint_converged = false;
    let max_taint_ret_iters = funcs.len().min(64) + 2;
    for _ in 0..max_taint_ret_iters {
        let mut ret_taint_changed = false;
        for (idx, func) in funcs.iter().enumerate() {
            if va_helper_ids.contains(&func.id) || bvh_va_hook_ids.contains(&func.id) {
                continue;
            }
            let psb_ptr_vals = &psb_ptr_vals_by_fn[idx];
            let va_guarded_ids = &va_guarded_by_fn[idx];
            let va_guarded_convert_ids = &va_guarded_convert_by_fn[idx];
            let local_vars = &local_vars_by_fn[idx];
            let pc_desc_ptr_params = &pc_desc_ptr_params_by_fn[idx];
            let pc_const_scalar_ptrs = &pc_const_scalar_ptrs_by_fn[idx];
            let pc_all_ptr_ids = &pc_all_ptr_ids_by_fn[idx];
            let val_types = &val_types_by_fn[idx];
            let carry_struct_vals = &carry_struct_vals_by_fn[idx];
            let shl16_u64_src = &shl16_u64_src_by_fn[idx];
            let fn_undef_ids = &fn_undef_ids_by_fn[idx];
            let fn_const_ids = &fn_const_ids_by_fn[idx];
            let fn_const_vals = &fn_const_vals_by_fn[idx];
            let is_zero_or_undef = |id: u32| -> bool {
                const_zero_ids.contains(&id)
                    || undef_ids.contains(&id)
                    || fn_undef_ids.contains(&id)
            };
            let is_const_expr =
                |id: u32| -> bool { const_ids.contains(&id) || fn_const_ids.contains(&id) };

            let mut val_taints: HashMap<u32, PsbTaint> = HashMap::new();
            let mut local_var_taints: HashMap<u32, PsbTaint> = HashMap::new();
            let mut val_rps: HashMap<u32, RootParamSet> = HashMap::new();
            let mut local_var_rps: HashMap<u32, RootParamSet> = HashMap::new();
            let mut local_var_saw_empty_store: HashSet<u32> = HashSet::new();
            for (p_idx, &(_, p_id)) in func.params.iter().enumerate() {
                val_taints.insert(p_id, PsbTaint::param(p_idx));
                val_rps.insert(p_id, RootParamSet::fn_param(p_idx));
            }
            let get_taint =
                |vt: &HashMap<u32, PsbTaint>, lvt: &HashMap<u32, PsbTaint>, id: u32| -> PsbTaint {
                    vt.get(&id)
                        .copied()
                        .unwrap_or_else(|| lvt.get(&id).copied().unwrap_or(PsbTaint::EMPTY))
                };
            let merge_taint = |map: &mut HashMap<u32, PsbTaint>, id: u32, t: PsbTaint| -> bool {
                if t.is_empty() {
                    return false;
                }
                let prev = map.get(&id).copied().unwrap_or(PsbTaint::EMPTY);
                let next = prev.union(t);
                if next != prev {
                    map.insert(id, next);
                    true
                } else {
                    false
                }
            };
            let get_rp = |vr: &HashMap<u32, RootParamSet>,
                          lvr: &HashMap<u32, RootParamSet>,
                          id: u32|
             -> RootParamSet {
                vr.get(&id)
                    .copied()
                    .unwrap_or_else(|| lvr.get(&id).copied().unwrap_or(RootParamSet::EMPTY))
            };
            let merge_rp =
                |map: &mut HashMap<u32, RootParamSet>, id: u32, rp: RootParamSet| -> bool {
                    if rp.is_empty() {
                        return false;
                    }
                    let prev = map.get(&id).copied().unwrap_or(RootParamSet::EMPTY);
                    let next = prev.union(rp);
                    if next != prev {
                        map.insert(id, next);
                        true
                    } else {
                        false
                    }
                };
            let union_arm_rp = |acc: RootParamSet,
                                saw_empty: &mut bool,
                                arm_id: u32,
                                vr: &HashMap<u32, RootParamSet>,
                                lvr: &HashMap<u32, RootParamSet>|
             -> RootParamSet {
                if is_zero_or_undef(arm_id) {
                    return acc;
                }
                let arm_rp = get_rp(vr, lvr, arm_id);
                if arm_rp.is_empty() {
                    *saw_empty = true;
                    acc
                } else {
                    acc.union(arm_rp)
                }
            };

            let mut intra_converged = false;
            // Phase 1: monotone union propagation of known root/param/unknown provenances without
            // prematurely poisoning loop-carried `OpPhi` back-edges or `local_var`s whose other
            // arms/stores have not been visited yet.
            // Phase 2: once Phase 1 stabilizes, poison any non-empty/PSB `OpPhi`/`OpSelect`,
            // `OpBitwiseAnd`/`OpBitwiseOr`, `OpBitcast`/`OpConvertUToPtr`, or `local_var` that
            // mixes with a non-zero/non-undef `EMPTY` operand, and propagate `UNKNOWN` to closure.
            let mut poison_phase = false;
            for _ in 0..64 {
                let mut changed = false;
                for inst in &func.insts {
                    let ops = inst.ops(words);
                    match inst.opcode {
                        OP_VARIABLE => {
                            if ops.len() >= 4 && local_vars.contains(&ops[1]) {
                                let t = get_taint(&val_taints, &local_var_taints, ops[3]);
                                changed |= merge_taint(&mut local_var_taints, ops[1], t);
                                if !is_zero_or_undef(ops[3]) {
                                    let rp = get_rp(&val_rps, &local_var_rps, ops[3]);
                                    if rp.is_empty() {
                                        local_var_saw_empty_store.insert(ops[1]);
                                    } else {
                                        changed |= merge_rp(&mut local_var_rps, ops[1], rp);
                                    }
                                }
                            }
                        }
                        OP_LOAD if ops.len() >= 3 => {
                            let ptr = ops[2];
                            if local_vars.contains(&ptr) {
                                let t = local_var_taints
                                    .get(&ptr)
                                    .copied()
                                    .unwrap_or(PsbTaint::EMPTY);
                                changed |= merge_taint(&mut val_taints, ops[1], t);
                                let mut rp = local_var_rps
                                    .get(&ptr)
                                    .copied()
                                    .unwrap_or(RootParamSet::EMPTY);
                                if poison_phase
                                    && !rp.is_empty()
                                    && local_var_saw_empty_store.contains(&ptr)
                                {
                                    rp = RootParamSet::UNKNOWN;
                                }
                                changed |= merge_rp(&mut val_rps, ops[1], rp);
                            } else if let Some(&param_idx) = pc_desc_ptr_params.get(&ptr) {
                                changed |=
                                    merge_rp(&mut val_rps, ops[1], RootParamSet::root(param_idx));
                            } else if pc_const_scalar_ptrs.contains(&ptr)
                                && int32_types.contains_key(&ops[0])
                                && !psb_ptr_types.contains(&ops[0])
                            {
                                // Declared 32-bit scalar guest `RootParamMeta::Constants` dword:
                                // non-pointer scalar offset (identical to scalar loads from
                                // SSBO/UBO or `GlobalInvocationId`), leaving
                                // `RootParamSet::EMPTY`. Standalone root-constant pointers,
                                // `OpPhi`/`OpSelect` mixes, and non-const bitwise mixes still
                                // poison to `RootParamSet::UNKNOWN` in `poison_phase`.
                            } else if pc_all_ptr_ids.contains(&ptr) || pc_vars.contains_key(&ptr) {
                                // Untracked/non-scalar root constant, descriptor table, heap,
                                // static sampler table, VA-table header, or descriptor vec4
                                // lane > 1.
                                changed |= merge_rp(&mut val_rps, ops[1], RootParamSet::UNKNOWN);
                            } else if psb_ptr_vals.contains(&ptr) && psb_ptr_types.contains(&ops[0])
                            {
                                // 1-hop PSB pointer load (second-order pointer chase).
                                changed |= merge_rp(&mut val_rps, ops[1], RootParamSet::UNKNOWN);
                            }
                        }
                        OP_STORE if ops.len() >= 2 => {
                            if local_vars.contains(&ops[0]) {
                                let t = get_taint(&val_taints, &local_var_taints, ops[1]);
                                changed |= merge_taint(&mut local_var_taints, ops[0], t);
                                if !is_zero_or_undef(ops[1]) {
                                    let rp = get_rp(&val_rps, &local_var_rps, ops[1]);
                                    if rp.is_empty() {
                                        local_var_saw_empty_store.insert(ops[0]);
                                    } else {
                                        changed |= merge_rp(&mut local_var_rps, ops[0], rp);
                                    }
                                }
                            }
                        }
                        OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED if ops.len() >= 2 => {
                            if local_vars.contains(&ops[0]) && local_vars.contains(&ops[1]) {
                                let t = local_var_taints
                                    .get(&ops[1])
                                    .copied()
                                    .unwrap_or(PsbTaint::EMPTY);
                                changed |= merge_taint(&mut local_var_taints, ops[0], t);
                                let mut rp = local_var_rps
                                    .get(&ops[1])
                                    .copied()
                                    .unwrap_or(RootParamSet::EMPTY);
                                if poison_phase
                                    && !rp.is_empty()
                                    && local_var_saw_empty_store.contains(&ops[1])
                                {
                                    rp = RootParamSet::UNKNOWN;
                                }
                                changed |= merge_rp(&mut local_var_rps, ops[0], rp);
                                if local_var_saw_empty_store.contains(&ops[1]) {
                                    local_var_saw_empty_store.insert(ops[0]);
                                }
                            }
                        }
                        OP_ACCESS_CHAIN
                        | OP_IN_BOUNDS_ACCESS_CHAIN
                        | OP_PTR_ACCESS_CHAIN
                        | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                            if ops.len() >= 3 =>
                        {
                            let t = get_taint(&val_taints, &local_var_taints, ops[2]);
                            changed |= merge_taint(&mut val_taints, ops[1], t);
                            let rp = get_rp(&val_rps, &local_var_rps, ops[2]);
                            changed |= merge_rp(&mut val_rps, ops[1], rp);
                        }
                        OP_COPY_OBJECT if ops.len() == 3 => {
                            let t = get_taint(&val_taints, &local_var_taints, ops[2]);
                            changed |= merge_taint(&mut val_taints, ops[1], t);
                            let rp = get_rp(&val_rps, &local_var_rps, ops[2]);
                            changed |= merge_rp(&mut val_rps, ops[1], rp);
                        }
                        OP_U_CONVERT | OP_S_CONVERT | OP_CONVERT_PTR_TO_U if ops.len() == 3 => {
                            let rp = get_rp(&val_rps, &local_var_rps, ops[2]);
                            changed |= merge_rp(&mut val_rps, ops[1], rp);
                        }
                        OP_CONVERT_U_TO_PTR
                            if ops.len() == 3 && psb_ptr_types.contains(&ops[0]) =>
                        {
                            let rp = if va_guarded_convert_ids.contains(&ops[1]) {
                                RootParamSet::VA_TRANSLATED
                            } else {
                                let src = get_rp(&val_rps, &local_var_rps, ops[2]);
                                if src.is_empty() && poison_phase {
                                    RootParamSet::UNKNOWN
                                } else {
                                    src
                                }
                            };
                            changed |= merge_rp(&mut val_rps, ops[1], rp);
                        }
                        OP_BITCAST if ops.len() == 3 => {
                            let src_is_vec4 = val_types
                                .get(&ops[2])
                                .and_then(|ty| vec_types.get(ty))
                                .is_some_and(|&(_, count)| count == 4);
                            let dst_is_vec4 =
                                vec_types.get(&ops[0]).is_some_and(|&(_, count)| count == 4);
                            if psb_ptr_types.contains(&ops[0]) {
                                let t = if va_guarded_ids.contains(&ops[1]) {
                                    PsbTaint::EMPTY
                                } else if !psb_ptr_vals.contains(&ops[2]) {
                                    PsbTaint::BITCAST
                                } else {
                                    get_taint(&val_taints, &local_var_taints, ops[2])
                                };
                                changed |= merge_taint(&mut val_taints, ops[1], t);
                                let rp = if va_guarded_ids.contains(&ops[1]) {
                                    // Track verified `#935` VA-table helper provenance separately
                                    // from `RootParamSet::UNKNOWN`; never attribute VA-translated
                                    // sinks to the appended private VA-table parameter.
                                    RootParamSet::VA_TRANSLATED
                                } else if src_is_vec4 && !dst_is_vec4 {
                                    RootParamSet::UNKNOWN
                                } else if !psb_ptr_vals.contains(&ops[2]) {
                                    let src = get_rp(&val_rps, &local_var_rps, ops[2]);
                                    if src.is_empty() && poison_phase {
                                        RootParamSet::UNKNOWN
                                    } else {
                                        src
                                    }
                                } else {
                                    get_rp(&val_rps, &local_var_rps, ops[2])
                                };
                                changed |= merge_rp(&mut val_rps, ops[1], rp);
                            } else if src_is_vec4 && !dst_is_vec4 {
                                let src = get_rp(&val_rps, &local_var_rps, ops[2]);
                                if !src.is_empty() {
                                    changed |=
                                        merge_rp(&mut val_rps, ops[1], RootParamSet::UNKNOWN);
                                }
                            } else {
                                let rp = get_rp(&val_rps, &local_var_rps, ops[2]);
                                changed |= merge_rp(&mut val_rps, ops[1], rp);
                            }
                        }
                        OP_GROUP_NON_UNIFORM_BROADCAST
                        | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
                        | OP_GROUP_NON_UNIFORM_SHUFFLE
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
                        | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
                        | OP_GROUP_NON_UNIFORM_QUAD_SWAP
                            if ops.len() >= 4 =>
                        {
                            let t = get_taint(&val_taints, &local_var_taints, ops[3]);
                            changed |= merge_taint(&mut val_taints, ops[1], t);
                            let rp = get_rp(&val_rps, &local_var_rps, ops[3]);
                            changed |= merge_rp(&mut val_rps, ops[1], rp);
                        }
                        OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL if ops.len() == 4 => {
                            let shift = const_shift_amount(ops[3]);
                            let src = get_rp(&val_rps, &local_var_rps, ops[2]);
                            let rp = if shift == Some(0)
                                || (shift == Some(32) && int64_types.contains_key(&ops[0]))
                            {
                                src
                            } else if src.is_empty() {
                                RootParamSet::EMPTY
                            } else {
                                RootParamSet::UNKNOWN
                            };
                            changed |= merge_rp(&mut val_rps, ops[1], rp);
                        }
                        OP_SHIFT_RIGHT_ARITHMETIC if ops.len() == 4 => {
                            let rp = if const_shift_amount(ops[3]) == Some(0) {
                                get_rp(&val_rps, &local_var_rps, ops[2])
                            } else if int64_types.contains_key(&ops[0])
                                && const_shift_amount(ops[3]) == Some(16)
                                && let Some(&src_id) = shl16_u64_src.get(&ops[2])
                            {
                                get_rp(&val_rps, &local_var_rps, src_id)
                            } else if !get_rp(&val_rps, &local_var_rps, ops[2]).is_empty() {
                                RootParamSet::UNKNOWN
                            } else {
                                RootParamSet::EMPTY
                            };
                            changed |= merge_rp(&mut val_rps, ops[1], rp);
                        }
                        OP_I_ADD | OP_I_SUB | OP_I_ADD_CARRY | OP_I_SUB_BORROW
                            if ops.len() == 4 =>
                        {
                            let rp = get_rp(&val_rps, &local_var_rps, ops[2]).union(get_rp(
                                &val_rps,
                                &local_var_rps,
                                ops[3],
                            ));
                            changed |= merge_rp(&mut val_rps, ops[1], rp);
                        }
                        OP_BITWISE_OR if ops.len() == 4 => {
                            let a = ops[2];
                            let b = ops[3];
                            let rp = if is_const_expr(b) {
                                get_rp(&val_rps, &local_var_rps, a)
                            } else if is_const_expr(a) {
                                get_rp(&val_rps, &local_var_rps, b)
                            } else {
                                let ra = get_rp(&val_rps, &local_var_rps, a);
                                let rb = get_rp(&val_rps, &local_var_rps, b);
                                if ra.is_empty() && rb.is_empty() {
                                    RootParamSet::EMPTY
                                } else if ra.is_empty() || rb.is_empty() {
                                    if poison_phase {
                                        RootParamSet::UNKNOWN
                                    } else {
                                        ra.union(rb)
                                    }
                                } else {
                                    ra.union(rb)
                                }
                            };
                            changed |= merge_rp(&mut val_rps, ops[1], rp);
                        }
                        OP_BITWISE_AND if ops.len() == 4 => {
                            let a = ops[2];
                            let b = ops[3];
                            let rp = if is_const_expr(b) && is_const_expr(a) {
                                RootParamSet::EMPTY
                            } else if is_const_expr(b) {
                                let src = get_rp(&val_rps, &local_var_rps, a);
                                if is_rooted_and_mask(ops[0], b, fn_const_vals) {
                                    src
                                } else if src.is_empty() {
                                    RootParamSet::EMPTY
                                } else {
                                    RootParamSet::UNKNOWN
                                }
                            } else if is_const_expr(a) {
                                let src = get_rp(&val_rps, &local_var_rps, b);
                                if is_rooted_and_mask(ops[0], a, fn_const_vals) {
                                    src
                                } else if src.is_empty() {
                                    RootParamSet::EMPTY
                                } else {
                                    RootParamSet::UNKNOWN
                                }
                            } else {
                                let ra = get_rp(&val_rps, &local_var_rps, a);
                                let rb = get_rp(&val_rps, &local_var_rps, b);
                                if ra.is_empty() && rb.is_empty() {
                                    RootParamSet::EMPTY
                                } else if ra.is_empty() || rb.is_empty() {
                                    if poison_phase {
                                        RootParamSet::UNKNOWN
                                    } else {
                                        ra.union(rb)
                                    }
                                } else {
                                    ra.union(rb)
                                }
                            };
                            changed |= merge_rp(&mut val_rps, ops[1], rp);
                        }
                        OP_PHI if ops.len() >= 4 => {
                            let mut acc = PsbTaint::EMPTY;
                            let mut rp_acc = RootParamSet::EMPTY;
                            let mut saw_empty = false;
                            let mut i = 2;
                            while i + 1 < ops.len() {
                                acc = acc.union(get_taint(&val_taints, &local_var_taints, ops[i]));
                                rp_acc = union_arm_rp(
                                    rp_acc,
                                    &mut saw_empty,
                                    ops[i],
                                    &val_rps,
                                    &local_var_rps,
                                );
                                i += 2;
                            }
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                            if poison_phase
                                && saw_empty
                                && (!rp_acc.is_empty() || psb_ptr_types.contains(&ops[0]))
                            {
                                rp_acc = RootParamSet::UNKNOWN;
                            }
                            changed |= merge_rp(&mut val_rps, ops[1], rp_acc);
                        }
                        OP_SELECT if ops.len() == 5 => {
                            let acc = get_taint(&val_taints, &local_var_taints, ops[3])
                                .union(get_taint(&val_taints, &local_var_taints, ops[4]));
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                            let mut saw_empty = false;
                            let mut rp_acc = union_arm_rp(
                                RootParamSet::EMPTY,
                                &mut saw_empty,
                                ops[3],
                                &val_rps,
                                &local_var_rps,
                            );
                            rp_acc = union_arm_rp(
                                rp_acc,
                                &mut saw_empty,
                                ops[4],
                                &val_rps,
                                &local_var_rps,
                            );
                            if poison_phase
                                && saw_empty
                                && (!rp_acc.is_empty() || psb_ptr_types.contains(&ops[0]))
                            {
                                rp_acc = RootParamSet::UNKNOWN;
                            }
                            changed |= merge_rp(&mut val_rps, ops[1], rp_acc);
                        }
                        OP_COMPOSITE_CONSTRUCT if ops.len() >= 3 => {
                            let mut acc = PsbTaint::EMPTY;
                            for &elem in &ops[2..] {
                                acc = acc.union(get_taint(&val_taints, &local_var_taints, elem));
                            }
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                            let is_vec4_scalars = ops.len() == 6
                                && vec_types.get(&ops[0]).is_some_and(|&(_, count)| count == 4);
                            let elems = if is_vec4_scalars {
                                &ops[2..4]
                            } else {
                                &ops[2..]
                            };
                            let mut rp_acc = RootParamSet::EMPTY;
                            for &elem in elems {
                                rp_acc = rp_acc.union(get_rp(&val_rps, &local_var_rps, elem));
                            }
                            changed |= merge_rp(&mut val_rps, ops[1], rp_acc);
                        }
                        OP_COMPOSITE_INSERT if ops.len() >= 4 => {
                            let acc = get_taint(&val_taints, &local_var_taints, ops[2])
                                .union(get_taint(&val_taints, &local_var_taints, ops[3]));
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                            let rp_acc = get_rp(&val_rps, &local_var_rps, ops[2]).union(get_rp(
                                &val_rps,
                                &local_var_rps,
                                ops[3],
                            ));
                            changed |= merge_rp(&mut val_rps, ops[1], rp_acc);
                        }
                        OP_COMPOSITE_EXTRACT if ops.len() >= 4 => {
                            let comp = ops[2];
                            let idx0 = ops[3];
                            let t = get_taint(&val_taints, &local_var_taints, comp);
                            changed |= merge_taint(&mut val_taints, ops[1], t);
                            let src_rp = get_rp(&val_rps, &local_var_rps, comp);
                            let rp = if carry_struct_vals.contains(&comp) {
                                if idx0 == 0 {
                                    src_rp
                                } else {
                                    RootParamSet::EMPTY
                                }
                            } else if val_types
                                .get(&comp)
                                .and_then(|ty| vec_types.get(ty))
                                .is_some_and(|&(_, count)| count == 4)
                            {
                                if idx0 <= 1 {
                                    src_rp
                                } else if src_rp.is_empty() {
                                    RootParamSet::EMPTY
                                } else {
                                    RootParamSet::UNKNOWN
                                }
                            } else {
                                src_rp
                            };
                            changed |= merge_rp(&mut val_rps, ops[1], rp);
                        }
                        OP_VECTOR_SHUFFLE if ops.len() >= 5 => {
                            let v1 = ops[2];
                            let v2 = ops[3];
                            let acc = get_taint(&val_taints, &local_var_taints, v1)
                                .union(get_taint(&val_taints, &local_var_taints, v2));
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                            let v1_len = val_types
                                .get(&v1)
                                .and_then(|ty| vec_types.get(ty))
                                .map(|&(_, n)| n)
                                .unwrap_or(0);
                            let v2_is_vec4 = val_types
                                .get(&v2)
                                .and_then(|ty| vec_types.get(ty))
                                .is_some_and(|&(_, n)| n == 4);
                            let r1 = get_rp(&val_rps, &local_var_rps, v1);
                            let r2 = get_rp(&val_rps, &local_var_rps, v2);
                            let mut rp_acc = RootParamSet::EMPTY;
                            for &sel in &ops[4..] {
                                let lane_rp = if sel < v1_len {
                                    if v1_len == 4 && sel > 1 {
                                        if r1.is_empty() {
                                            RootParamSet::EMPTY
                                        } else {
                                            RootParamSet::UNKNOWN
                                        }
                                    } else {
                                        r1
                                    }
                                } else if v1_len > 0 && sel != u32::MAX {
                                    let lane = sel - v1_len;
                                    if v2_is_vec4 && lane > 1 {
                                        if r2.is_empty() {
                                            RootParamSet::EMPTY
                                        } else {
                                            RootParamSet::UNKNOWN
                                        }
                                    } else {
                                        r2
                                    }
                                } else if !r1.is_empty() || !r2.is_empty() {
                                    RootParamSet::UNKNOWN
                                } else {
                                    RootParamSet::EMPTY
                                };
                                rp_acc = rp_acc.union(lane_rp);
                            }
                            changed |= merge_rp(&mut val_rps, ops[1], rp_acc);
                        }
                        OP_FUNCTION_CALL if ops.len() >= 3 => {
                            if let Some(&c_idx) = fn_index.get(&ops[2]) {
                                let callee_ret = func_ret_taints[c_idx];
                                if !callee_ret.is_empty() {
                                    let arg_taints: Vec<PsbTaint> = ops[3..]
                                        .iter()
                                        .map(|&a| get_taint(&val_taints, &local_var_taints, a))
                                        .collect();
                                    let t = callee_ret.instantiate(&arg_taints);
                                    changed |= merge_taint(&mut val_taints, ops[1], t);
                                }
                                let callee_ret_rp = func_ret_rps[c_idx];
                                if !callee_ret_rp.is_empty() {
                                    let arg_rps: Vec<RootParamSet> = ops[3..]
                                        .iter()
                                        .map(|&a| get_rp(&val_rps, &local_var_rps, a))
                                        .collect();
                                    let rp = callee_ret_rp.instantiate(&arg_rps);
                                    changed |= merge_rp(&mut val_rps, ops[1], rp);
                                }
                            } else if psb_ptr_types.contains(&ops[0]) {
                                changed |= merge_rp(&mut val_rps, ops[1], RootParamSet::UNKNOWN);
                            }
                        }
                        _ => {}
                    }
                }
                if !changed {
                    if !poison_phase {
                        poison_phase = true;
                        continue;
                    }
                    intra_converged = true;
                    break;
                }
            }

            let mut mutating_sink = PsbTaint::EMPTY;
            let mut has_va_mutating_sink = false;
            let mut mutating_rp_sinks: Vec<(PsbTaint, RootParamSet)> = Vec::new();
            let mut mutating_rp_overflow = !intra_converged
                && (val_taints.values().any(|t| t.bitcast)
                    || local_var_taints.values().any(|t| t.bitcast));
            let mut untracked_sink = if !intra_converged {
                // Fail closed into `uses_unguarded_psb_bitcast` if intraprocedural taint
                // propagation did not converge.
                if val_taints.values().any(|t| t.bitcast)
                    || local_var_taints.values().any(|t| t.bitcast)
                {
                    PsbTaint::BITCAST
                } else {
                    PsbTaint::EMPTY
                }
            } else {
                PsbTaint::EMPTY
            };
            let mut taint_calls: Vec<(u32, Vec<PsbTaint>, Vec<RootParamSet>)> = Vec::new();
            let mut ret_taint = PsbTaint::EMPTY;
            let mut ret_rp = RootParamSet::EMPTY;
            let mut ret_saw_empty = false;

            for inst in &func.insts {
                let ops = inst.ops(words);
                match inst.opcode {
                    OP_NOP
                    | OP_UNDEF
                    | OP_LINE
                    | OP_NO_LINE
                    | OP_FUNCTION
                    | OP_FUNCTION_PARAMETER
                    | OP_FUNCTION_END
                    | OP_LABEL
                    | OP_LOOP_MERGE
                    | OP_SELECTION_MERGE
                    | OP_BRANCH
                    | OP_KILL
                    | OP_RETURN
                    | OP_UNREACHABLE
                    | OP_LIFETIME_START
                    | OP_LIFETIME_STOP
                    | OP_TERMINATE_INVOCATION => {}
                    OP_VARIABLE => {
                        if ops.len() >= 4 && !local_vars.contains(&ops[1]) {
                            untracked_sink = untracked_sink.union(get_taint(
                                &val_taints,
                                &local_var_taints,
                                ops[3],
                            ));
                        }
                    }
                    OP_LOAD if ops.len() >= 3 => {
                        if !local_vars.contains(&ops[2]) && psb_ptr_types.contains(&ops[0]) {
                            // Loading a PSB pointer value out of tainted PSB memory is untracked.
                            untracked_sink = untracked_sink.union(get_taint(
                                &val_taints,
                                &local_var_taints,
                                ops[2],
                            ));
                        }
                    }
                    OP_STORE if ops.len() >= 2 => {
                        if !local_vars.contains(&ops[0]) {
                            // Writing through a tainted PSB destination pointer is a proven
                            // mutating memory sink; storing a tainted PSB pointer *value* into
                            // non-local memory escapes the pointer to untracked storage.
                            let dst_taint = get_taint(&val_taints, &local_var_taints, ops[0]);
                            let dst_rp = get_rp(&val_rps, &local_var_rps, ops[0]);
                            if dst_rp.va_translated {
                                has_va_mutating_sink = true;
                            }
                            mutating_sink = mutating_sink.union(dst_taint);
                            merge_rp_sink(
                                &mut mutating_rp_sinks,
                                &mut mutating_rp_overflow,
                                dst_taint,
                                dst_rp,
                            );
                            untracked_sink = untracked_sink.union(get_taint(
                                &val_taints,
                                &local_var_taints,
                                ops[1],
                            ));
                        }
                    }
                    OP_COPY_MEMORY if ops.len() >= 2 => {
                        if !local_vars.contains(&ops[0]) {
                            let dst_taint = get_taint(&val_taints, &local_var_taints, ops[0]);
                            let dst_rp = get_rp(&val_rps, &local_var_rps, ops[0]);
                            if dst_rp.va_translated {
                                has_va_mutating_sink = true;
                            }
                            mutating_sink = mutating_sink.union(dst_taint);
                            merge_rp_sink(
                                &mut mutating_rp_sinks,
                                &mut mutating_rp_overflow,
                                dst_taint,
                                dst_rp,
                            );
                            if local_vars.contains(&ops[1]) {
                                untracked_sink = untracked_sink.union(
                                    local_var_taints
                                        .get(&ops[1])
                                        .copied()
                                        .unwrap_or(PsbTaint::EMPTY),
                                );
                            }
                        }
                    }
                    OP_COPY_MEMORY_SIZED if ops.len() >= 3 => {
                        if !local_vars.contains(&ops[0]) {
                            let dst_taint = get_taint(&val_taints, &local_var_taints, ops[0]);
                            let dst_rp = get_rp(&val_rps, &local_var_rps, ops[0]);
                            if dst_rp.va_translated {
                                has_va_mutating_sink = true;
                            }
                            mutating_sink = mutating_sink.union(dst_taint);
                            merge_rp_sink(
                                &mut mutating_rp_sinks,
                                &mut mutating_rp_overflow,
                                dst_taint,
                                dst_rp,
                            );
                            if local_vars.contains(&ops[1]) {
                                untracked_sink = untracked_sink.union(
                                    local_var_taints
                                        .get(&ops[1])
                                        .copied()
                                        .unwrap_or(PsbTaint::EMPTY),
                                );
                            }
                        }
                        untracked_sink =
                            untracked_sink.union(get_taint(&val_taints, &local_var_taints, ops[2]));
                    }
                    OP_ACCESS_CHAIN
                    | OP_IN_BOUNDS_ACCESS_CHAIN
                    | OP_PTR_ACCESS_CHAIN
                    | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                        if ops.len() >= 3 =>
                    {
                        for &idx_id in &ops[3..] {
                            untracked_sink = untracked_sink.union(get_taint(
                                &val_taints,
                                &local_var_taints,
                                idx_id,
                            ));
                        }
                    }
                    OP_COPY_OBJECT
                    | OP_COMPOSITE_CONSTRUCT
                    | OP_COMPOSITE_INSERT
                    | OP_COMPOSITE_EXTRACT
                    | OP_VECTOR_SHUFFLE => {}
                    OP_PHI => {}
                    OP_SELECT if ops.len() == 5 => {
                        untracked_sink =
                            untracked_sink.union(get_taint(&val_taints, &local_var_taints, ops[2]));
                    }
                    OP_BITCAST if ops.len() == 3 => {
                        if !psb_ptr_types.contains(&ops[0]) {
                            untracked_sink = untracked_sink.union(get_taint(
                                &val_taints,
                                &local_var_taints,
                                ops[2],
                            ));
                        }
                    }
                    OP_ATOMIC_LOAD if ops.len() >= 3 => {
                        if psb_ptr_types.contains(&ops[0]) {
                            untracked_sink = untracked_sink.union(get_taint(
                                &val_taints,
                                &local_var_taints,
                                ops[2],
                            ));
                        }
                        for &op_id in &ops[3..] {
                            untracked_sink = untracked_sink.union(get_taint(
                                &val_taints,
                                &local_var_taints,
                                op_id,
                            ));
                        }
                    }
                    OP_ATOMIC_STORE | OP_ATOMIC_FLAG_CLEAR => {
                        if let Some(&ptr_id) = ops.first() {
                            let dst_taint = get_taint(&val_taints, &local_var_taints, ptr_id);
                            let dst_rp = get_rp(&val_rps, &local_var_rps, ptr_id);
                            if dst_rp.va_translated {
                                has_va_mutating_sink = true;
                            }
                            mutating_sink = mutating_sink.union(dst_taint);
                            merge_rp_sink(
                                &mut mutating_rp_sinks,
                                &mut mutating_rp_overflow,
                                dst_taint,
                                dst_rp,
                            );
                        }
                        for &op_id in ops.iter().skip(1) {
                            untracked_sink = untracked_sink.union(get_taint(
                                &val_taints,
                                &local_var_taints,
                                op_id,
                            ));
                        }
                    }
                    OP_ATOMIC_EXCHANGE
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
                    | OP_ATOMIC_F_ADD_EXT => {
                        if let Some(&ptr_id) = ops.get(2) {
                            let dst_taint = get_taint(&val_taints, &local_var_taints, ptr_id);
                            let dst_rp = get_rp(&val_rps, &local_var_rps, ptr_id);
                            if dst_rp.va_translated {
                                has_va_mutating_sink = true;
                            }
                            mutating_sink = mutating_sink.union(dst_taint);
                            merge_rp_sink(
                                &mut mutating_rp_sinks,
                                &mut mutating_rp_overflow,
                                dst_taint,
                                dst_rp,
                            );
                        }
                        for &op_id in ops.iter().skip(3) {
                            untracked_sink = untracked_sink.union(get_taint(
                                &val_taints,
                                &local_var_taints,
                                op_id,
                            ));
                        }
                    }
                    OP_BRANCH_CONDITIONAL | OP_SWITCH if !ops.is_empty() => {
                        untracked_sink =
                            untracked_sink.union(get_taint(&val_taints, &local_var_taints, ops[0]));
                    }
                    OP_EXT_INST | OP_EXT_INST_WITH_FORWARD_REFS_KHR if ops.len() >= 4 => {
                        for &op_id in &ops[4..] {
                            untracked_sink = untracked_sink.union(get_taint(
                                &val_taints,
                                &local_var_taints,
                                op_id,
                            ));
                        }
                    }
                    OP_FUNCTION_CALL if ops.len() >= 3 => {
                        let callee = ops[2];
                        let arg_taints: Vec<PsbTaint> = ops[3..]
                            .iter()
                            .map(|&a| get_taint(&val_taints, &local_var_taints, a))
                            .collect();
                        let arg_rps: Vec<RootParamSet> = ops[3..]
                            .iter()
                            .map(|&a| get_rp(&val_rps, &local_var_rps, a))
                            .collect();
                        if fn_index.contains_key(&callee) {
                            taint_calls.push((callee, arg_taints, arg_rps));
                        } else {
                            // Fail closed when any tainted value is passed to an unknown callee.
                            for at in arg_taints {
                                untracked_sink = untracked_sink.union(at);
                            }
                        }
                    }
                    OP_RETURN_VALUE if ops.len() == 1 => {
                        ret_taint =
                            ret_taint.union(get_taint(&val_taints, &local_var_taints, ops[0]));
                        if !is_zero_or_undef(ops[0]) {
                            let arm_rp = get_rp(&val_rps, &local_var_rps, ops[0]);
                            if arm_rp.is_empty() {
                                ret_saw_empty = true;
                            } else {
                                ret_rp = ret_rp.union(arm_rp);
                            }
                        }
                    }
                    _ => {
                        // Any other/unhandled opcode consuming a tainted ID fails closed into
                        // `uses_unguarded_psb_bitcast`.
                        for &op_id in ops {
                            if let Some(&t) = val_taints.get(&op_id) {
                                untracked_sink = untracked_sink.union(t);
                            } else if let Some(&t) = local_var_taints.get(&op_id) {
                                untracked_sink = untracked_sink.union(t);
                            }
                        }
                    }
                }
            }

            if ret_saw_empty && !ret_rp.is_empty() {
                ret_rp = RootParamSet::UNKNOWN;
            }
            if func_ret_taints[idx] != ret_taint {
                func_ret_taints[idx] = ret_taint;
                ret_taint_changed = true;
            }
            if func_ret_rps[idx] != ret_rp {
                func_ret_rps[idx] = ret_rp;
                ret_taint_changed = true;
            }
            summaries[idx].mutating_sink = mutating_sink;
            summaries[idx].has_va_mutating_sink = has_va_mutating_sink;
            summaries[idx].mutating_rp_sinks = mutating_rp_sinks;
            summaries[idx].mutating_rp_overflow = mutating_rp_overflow;
            summaries[idx].untracked_sink = untracked_sink;
            summaries[idx].psb_taint_calls = taint_calls;
        }
        if !ret_taint_changed {
            ret_taint_converged = true;
            break;
        }
    }
    if !ret_taint_converged {
        for summary in &mut summaries {
            summary.untracked_sink.bitcast = true;
            summary.mutating_rp_overflow = true;
        }
    }

    // Interprocedural sink propagation across helper `OpFunctionCall`s (bounded fixed-point).
    let max_iters = summaries.len().min(64) + 1;
    let mut sinks_converged = false;
    for _ in 0..max_iters {
        let mut changed = false;
        for idx in 0..summaries.len() {
            let mut new_unrooted = summaries[idx].unrooted;
            let mut new_mutating_sink = summaries[idx].mutating_sink;
            let mut new_untracked_sink = summaries[idx].untracked_sink;
            let mut new_rp_overflow = summaries[idx].mutating_rp_overflow;
            let mut add_sinks: Vec<ParamSink> = Vec::new();
            let mut add_rp_sinks: Vec<(PsbTaint, RootParamSet)> = Vec::new();
            for (callee_id, arg_origins) in &summaries[idx].calls {
                let Some(&c_idx) = fn_index.get(callee_id) else {
                    continue;
                };
                if summaries[c_idx].unrooted {
                    new_unrooted = true;
                }
                for &sink in &summaries[c_idx].param_sinks {
                    let combined = sink.cond.instantiate(arg_origins);
                    if !combined.is_true() {
                        if combined.is_empty() {
                            new_unrooted = true;
                        } else {
                            let propagated = ParamSink { cond: combined };
                            if !summaries[idx].param_sinks.contains(&propagated)
                                && !add_sinks.contains(&propagated)
                            {
                                add_sinks.push(propagated);
                            }
                        }
                    }
                }
            }
            for (callee_id, arg_taints, arg_rps) in &summaries[idx].psb_taint_calls {
                let Some(&c_idx) = fn_index.get(callee_id) else {
                    continue;
                };
                let callee_mut = summaries[c_idx].mutating_sink;
                if !callee_mut.is_empty() {
                    let inst_mut = callee_mut.instantiate(arg_taints);
                    new_mutating_sink = new_mutating_sink.union(inst_mut);
                    if !inst_mut.is_empty() && summaries[c_idx].mutating_rp_overflow {
                        new_rp_overflow = true;
                    }
                }
                for &(sink_taint, sink_rp) in &summaries[c_idx].mutating_rp_sinks {
                    let inst_taint = sink_taint.instantiate(arg_taints);
                    if !inst_taint.is_empty() {
                        let inst_rp = sink_rp.instantiate(arg_rps);
                        add_rp_sinks.push((inst_taint, inst_rp));
                    }
                }
                let callee_untracked = summaries[c_idx].untracked_sink;
                if !callee_untracked.is_empty() {
                    new_untracked_sink =
                        new_untracked_sink.union(callee_untracked.instantiate(arg_taints));
                }
            }
            if new_unrooted && !summaries[idx].unrooted {
                summaries[idx].unrooted = true;
                changed = true;
            }
            if new_mutating_sink != summaries[idx].mutating_sink {
                summaries[idx].mutating_sink = new_mutating_sink;
                changed = true;
            }
            if new_untracked_sink != summaries[idx].untracked_sink {
                summaries[idx].untracked_sink = new_untracked_sink;
                changed = true;
            }
            if new_rp_overflow && !summaries[idx].mutating_rp_overflow {
                summaries[idx].mutating_rp_overflow = true;
                changed = true;
            }
            let cur = &mut summaries[idx];
            for (taint, rp) in add_rp_sinks {
                changed |= merge_rp_sink(
                    &mut cur.mutating_rp_sinks,
                    &mut cur.mutating_rp_overflow,
                    taint,
                    rp,
                );
            }
            if !add_sinks.is_empty() {
                summaries[idx].param_sinks.extend(add_sinks);
                changed = true;
            }
        }
        if !changed {
            sinks_converged = true;
            break;
        }
    }
    if !sinks_converged {
        for summary in &mut summaries {
            if !summary.psb_taint_calls.is_empty() {
                summary.untracked_sink.bitcast = true;
                summary.mutating_rp_overflow = true;
            }
        }
    }

    let uses_unrooted_bda = entry_ids.iter().any(|entry_id| {
        fn_index
            .get(entry_id)
            .is_some_and(|&idx| summaries[idx].unrooted)
    });

    // Exact DFS reachability over the call graph from `entry_ids`:
    // - `uses_unguarded_psb_bitcast`: any reachable unguarded bitcast OR untracked/escaping
    //   consumer OR non-converged analysis (dominates `uses_guarded_mutating_psb_bitcast`).
    // - `uses_guarded_mutating_psb_bitcast`: `!uses_unguarded_psb_bitcast` AND any reachable
    //   proven mutating memory sink (`OpStore` dest, `OpCopyMemory*` dest, mutating `OpAtomic*`).
    // - `mutating_root_param_mask` / `mutating_unknown_root`: unioned across all reachable
    //   mutating PSB sinks even when `uses_unguarded_psb_bitcast` dominates.
    let mut visited = vec![false; summaries.len()];
    let mut stack: Vec<usize> = entry_ids
        .iter()
        .filter_map(|id| fn_index.get(id).copied())
        .collect();
    let mut uses_unguarded_psb_bitcast = false;
    let mut has_mutating_psb_bitcast = false;
    let mut has_va_guarded_bitcast = false;
    let mut has_va_guarded_bvh_hook = false;
    let mut mutating_root_param_mask: u64 = 0;
    let mut mutating_unknown_root = false;
    let mut mutating_va_translated = false;
    while let Some(idx) = stack.pop() {
        if visited[idx] {
            continue;
        }
        visited[idx] = true;
        if summaries[idx].has_va_guarded_bitcast {
            has_va_guarded_bitcast = true;
        }
        if summaries[idx].has_va_guarded_bvh_hook {
            has_va_guarded_bvh_hook = true;
        }
        if summaries[idx].has_va_mutating_sink {
            mutating_va_translated = true;
        }
        if summaries[idx].unguarded_psb_bitcast || summaries[idx].untracked_sink.bitcast {
            uses_unguarded_psb_bitcast = true;
        }
        if summaries[idx].mutating_sink.bitcast {
            has_mutating_psb_bitcast = true;
            if summaries[idx].mutating_rp_overflow {
                mutating_unknown_root = true;
            }
            let mut matched_rp = false;
            for &(taint, rp) in &summaries[idx].mutating_rp_sinks {
                if taint.bitcast {
                    matched_rp = true;
                    mutating_root_param_mask |= rp.root_mask;
                    mutating_unknown_root |= rp.unknown;
                    mutating_va_translated |= rp.va_translated;
                    if rp.root_mask == 0 && !rp.unknown && !rp.va_translated {
                        mutating_unknown_root = true;
                    }
                }
            }
            if !matched_rp {
                mutating_unknown_root = true;
            }
        }
        for (callee_id, _) in &summaries[idx].calls {
            if let Some(&c_idx) = fn_index.get(callee_id)
                && !visited[c_idx]
            {
                stack.push(c_idx);
            }
        }
    }
    let uses_va_translated_bda =
        !uses_unrooted_bda && !uses_unguarded_psb_bitcast && has_va_guarded_bitcast;
    let uses_bvh_software_traversal = uses_va_translated_bda && has_va_guarded_bvh_hook;
    let uses_guarded_mutating_psb_bitcast = !uses_unguarded_psb_bitcast && has_mutating_psb_bitcast;
    let uses_unbounded_psb_bitcast =
        uses_unguarded_psb_bitcast || uses_guarded_mutating_psb_bitcast;
    if uses_guarded_mutating_psb_bitcast
        && (root_params.is_none()
            || (mutating_root_param_mask == 0 && !mutating_unknown_root && !mutating_va_translated))
    {
        mutating_root_param_mask = 0;
        mutating_unknown_root = true;
        mutating_va_translated = false;
    }

    let flags = SpirvPsbFlags {
        uses_unrooted_bda,
        uses_va_translated_bda,
        uses_bvh_software_traversal,
        uses_bvh_telemetry: bvh_telemetry_pc_pair.is_some(),
        uses_unguarded_psb_bitcast,
        uses_guarded_mutating_psb_bitcast,
        uses_unbounded_psb_bitcast,
        mutating_root_param_mask,
        mutating_unknown_root,
        mutating_va_translated,
    };
    let site_plan = if build_site_plan {
        let mut reachable = vec![false; funcs.len()];
        let mut rstack: Vec<usize> = entry_ids
            .iter()
            .filter_map(|id| fn_index.get(id).copied())
            .collect();
        while let Some(idx) = rstack.pop() {
            if reachable[idx] {
                continue;
            }
            reachable[idx] = true;
            for (callee_id, _) in &summaries[idx].calls {
                if let Some(&c_idx) = fn_index.get(callee_id)
                    && !reachable[c_idx]
                {
                    rstack.push(c_idx);
                }
            }
        }
        let mut plan = PsbSitePlan::default();
        for (idx, func) in funcs.iter().enumerate() {
            if !reachable[idx] {
                continue;
            }
            plan.reachable_fns.insert(func.id);
            if !summaries[idx].direct_unrooted_sites.is_empty() {
                plan.direct_unrooted_sites.insert(
                    func.id,
                    std::mem::take(&mut summaries[idx].direct_unrooted_sites),
                );
            }
            if !summaries[idx].param_sink_sites.is_empty() {
                plan.param_sink_sites.insert(
                    func.id,
                    std::mem::take(&mut summaries[idx].param_sink_sites),
                );
            }
            if !summaries[idx].call_sites.is_empty() {
                plan.call_sites
                    .insert(func.id, std::mem::take(&mut summaries[idx].call_sites));
            }
        }
        Some(plan)
    } else {
        None
    };

    (flags, site_plan)
}
