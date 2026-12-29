use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::header::MeshHeaderScan;
use super::{
    BUILTIN_BARY_COORD_KHR, BUILTIN_BARY_COORD_NO_PERSP_KHR, DECORATION_BUILT_IN,
    DECORATION_CENTROID, DECORATION_COMPONENT, DECORATION_FLAT, DECORATION_LOCATION,
    DECORATION_NO_PERSPECTIVE, DECORATION_PATCH, DECORATION_PER_PRIMITIVE_EXT,
    DECORATION_PER_VERTEX_KHR, DECORATION_RELAXED_PRECISION, DECORATION_SAMPLE,
    EXEC_MODEL_FRAGMENT, GlobalVar, HEADER_WORDS, InstSpan, InterpQuals, MsCandidateVar,
    MsScalarAc, MsV4Ac, OP_ACCESS_CHAIN, OP_BITCAST, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT,
    OP_COMPOSITE_INSERT, OP_CONSTANT, OP_CONSTANT_COMPOSITE, OP_CONSTANT_FALSE, OP_CONSTANT_NULL,
    OP_CONSTANT_SAMPLER, OP_CONSTANT_TRUE, OP_COPY_OBJECT, OP_DECORATE, OP_DECORATE_ID,
    OP_DECORATE_STRING, OP_DECORATION_GROUP, OP_ENTRY_POINT, OP_EXT_INST, OP_EXT_INST_IMPORT,
    OP_FUNCTION, OP_FUNCTION_CALL, OP_FUNCTION_PARAMETER, OP_GROUP_DECORATE,
    OP_IN_BOUNDS_ACCESS_CHAIN, OP_LABEL, OP_LOAD, OP_MEMBER_DECORATE, OP_PHI, OP_SPEC_CONSTANT,
    OP_SPEC_CONSTANT_COMPOSITE, OP_SPEC_CONSTANT_FALSE, OP_SPEC_CONSTANT_OP, OP_SPEC_CONSTANT_TRUE,
    OP_STORE, OP_STRING, OP_TYPE_ARRAY, OP_TYPE_BOOL, OP_TYPE_FLOAT, OP_TYPE_FUNCTION,
    OP_TYPE_IMAGE, OP_TYPE_INT, OP_TYPE_MATRIX, OP_TYPE_POINTER, OP_TYPE_RUNTIME_ARRAY,
    OP_TYPE_SAMPLED_IMAGE, OP_TYPE_SAMPLER, OP_TYPE_STRUCT, OP_TYPE_VECTOR, OP_TYPE_VOID, OP_UNDEF,
    OP_VARIABLE, OP_VECTOR_SHUFFLE, PsCandidateVar, PsScalarAc, STORAGE_CLASS_INPUT,
    STORAGE_CLASS_OUTPUT, SpirvType, frame_insts, function_inst_uses_tracked_id,
    header_inst_has_disallowed_ref, is_annotation_opcode, spirv_string_word_len,
    validate_spirv_header, visit_function_inst_id_operands,
};

/// Full analyzed state of `ms_words` ready for compaction and rewrite.
pub(super) struct MsAnalysis {
    pub(super) insts: Vec<InstSpan>,
    pub(super) first_function_idx: usize,
    pub(super) mesh_entry_inst_idx: usize,
    pub(super) last_annotation_idx: usize,
    pub(super) f32_ty: u32,
    pub(super) v4f32_ty: u32,
    pub(super) arr_ty: u32,
    pub(super) u32_type_id: Option<u32>,
    pub(super) u32_const_by_val: HashMap<u32, u32>,
    pub(super) undecorated_out_ptr_by_pointee: HashMap<u32, u32>,
    pub(super) candidates_by_loc: BTreeMap<u32, MsCandidateVar>,
    pub(super) candidates_by_id: HashMap<u32, MsCandidateVar>,
    pub(super) ac_v4: HashMap<u32, MsV4Ac>,
    pub(super) ac_f32: HashMap<u32, MsScalarAc>,
    pub(super) write_mask_by_loc: HashMap<u32, u8>,
    pub(super) max_seen_id: u32,
}

/// `(element, length)` of an array type: an inter-stage variable's per-vertex level and the type
/// that takes its `Location`s.
fn array_of(types: &HashMap<u32, SpirvType>, ty: u32) -> Option<(u32, u32)> {
    match types.get(&ty) {
        Some(&SpirvType::Array { elem, len_const }) => Some((elem, len_const)),
        _ => None,
    }
}

/// A 16- or 32-bit float or integer scalar or vector: exactly one `Location`, which is all that
/// pinning asks of an element (a `Location` to be packed must be `vec4<f32>`). Arrays, matrices,
/// structures and 64-bit types can span several and are not.
fn takes_one_location(types: &HashMap<u32, SpirvType>, ty: u32) -> bool {
    let scalar = |ty: u32| {
        matches!(
            types.get(&ty),
            Some(SpirvType::Int { width: 16 | 32, .. } | SpirvType::Float { width: 16 | 32 })
        )
    };
    match types.get(&ty) {
        Some(&SpirvType::Vector { elem, count }) => count <= 4 && scalar(elem),
        _ => scalar(ty),
    }
}

/// `pinned` holds the `Location`s of the fragment stage's `PerVertexKHR` inputs: the outputs at
/// them stay as they are and are not candidates.
pub(super) fn analyze_mesh_module(
    words: &[u32],
    scan: MeshHeaderScan,
    pinned: &BTreeSet<u32>,
) -> Option<MsAnalysis> {
    if scan.mesh_entry_count != 1 {
        return None;
    }
    let last_annotation_idx = scan.last_annotation_idx?;

    // Frame function bodies now that we know compaction is needed.
    let (fn_insts, end_word) = frame_insts(words, scan.fn_start_word, false)?;
    if end_word != words.len() {
        return None;
    }
    let first_function_idx = scan.header_insts.len();
    let mut insts = scan.header_insts;
    insts.extend(fn_insts);

    // Reject if any `Output` struct block in the mesh interface carries `Location` members.
    for gv in &scan.global_vars {
        if gv.storage_class != STORAGE_CLASS_OUTPUT {
            continue;
        }
        if !scan.mesh_interface.contains(&gv.var_id) {
            if scan.locations.contains_key(&gv.var_id) {
                return None;
            }
            continue;
        }
        if let Some(&SpirvType::Pointer { pointee, .. }) = scan.types.get(&gv.ptr_ty)
            && let Some(&SpirvType::Array { elem, .. }) = scan.types.get(&pointee)
            && let Some(members) = scan.structs.get(&elem)
            && (0..members.len()).any(|i| scan.member_locations.contains(&(elem, i as u32)))
        {
            return None;
        }
    }

    // Collect and strictly validate all candidate `Output` `Location` variables.
    let mut candidates_by_loc: BTreeMap<u32, MsCandidateVar> = BTreeMap::new();
    let mut candidates_by_id: HashMap<u32, MsCandidateVar> = HashMap::new();
    let mut canonical_types: Option<(u32, u32, u32)> = None; // (f32_ty, v4f32_ty, arr_ty)
    let mut pinned_outputs: BTreeSet<u32> = BTreeSet::new();

    for gv in &scan.global_vars {
        if gv.storage_class != STORAGE_CLASS_OUTPUT || !scan.mesh_interface.contains(&gv.var_id) {
            continue;
        }
        let Some(&loc) = scan.locations.get(&gv.var_id) else {
            continue;
        };

        // Fail closed on any unsupported attribute/decoration/sharing shape.
        if gv.has_initializer
            || scan.built_ins.contains_key(&gv.var_id)
            || scan.per_primitive.contains(&gv.var_id)
            || scan.component_decorated.contains(&gv.var_id)
            || scan.group_or_ext_decorated.contains(&gv.var_id)
            || scan.non_mesh_interface.contains(&gv.var_id)
            || scan.entry_point_fns.contains(&gv.var_id)
        {
            return None;
        }

        if pinned.contains(&loc) {
            let Some(&SpirvType::Pointer {
                storage: STORAGE_CLASS_OUTPUT,
                pointee,
            }) = scan.types.get(&gv.ptr_ty)
            else {
                return None;
            };
            let (elem, len_const) = array_of(&scan.types, pointee)?;
            if scan.int32_constants.get(&len_const).copied() != Some(scan.output_vertices)
                || !takes_one_location(&scan.types, elem)
                || !pinned_outputs.insert(loc)
            {
                return None;
            }
            continue;
        }

        // Collect and validate every `OpDecorate` on this candidate variable.
        let mut quals = InterpQuals::default();
        if let Some(decs) = scan.var_decorations.get(&gv.var_id) {
            for &dec in decs {
                if dec == DECORATION_LOCATION {
                    continue;
                }
                if !quals.try_insert(dec) {
                    return None;
                }
            }
        }

        // Pointee must be `[vec4<f32>; output_vertices]`.
        let Some(&SpirvType::Pointer {
            storage: STORAGE_CLASS_OUTPUT,
            pointee: arr_ty,
        }) = scan.types.get(&gv.ptr_ty)
        else {
            return None;
        };
        let Some(&SpirvType::Array { elem, len_const }) = scan.types.get(&arr_ty) else {
            return None;
        };
        if scan.int32_constants.get(&len_const).copied() != Some(scan.output_vertices) {
            return None;
        }
        let Some(&SpirvType::Vector {
            elem: f32_ty,
            count: 4,
        }) = scan.types.get(&elem)
        else {
            return None;
        };
        if !matches!(
            scan.types.get(&f32_ty),
            Some(SpirvType::Float { width: 32 })
        ) {
            return None;
        }

        match canonical_types {
            None => canonical_types = Some((f32_ty, elem, arr_ty)),
            Some((cf, cv, _)) if cf == f32_ty && cv == elem => {}
            Some(_) => return None,
        }

        let cand = MsCandidateVar {
            loc,
            ptr_ty: gv.ptr_ty,
            arr_ty,
            quals,
        };
        if candidates_by_loc.insert(loc, cand).is_some()
            || candidates_by_id.insert(gv.var_id, cand).is_some()
        {
            return None;
        }
    }

    // A `PerVertexKHR` input without an output has nothing that could be kept in place.
    if pinned_outputs != *pinned {
        return None;
    }

    let (f32_ty, v4f32_ty, arr_ty) = canonical_types?;
    if candidates_by_loc.is_empty() {
        return None;
    }

    // Pass 2a: scan function bodies to track zero-fill idioms, `OpCompositeConstruct` write
    // masks, and valid derived `OpAccessChain`s from candidate variables.
    let mut zero_f32_ids = scan.zero_f32_ids;
    let mut vec4_write_masks = scan.global_vec4_write_masks;
    let mut ac_v4: HashMap<u32, MsV4Ac> = HashMap::new();
    let mut ac_f32: HashMap<u32, MsScalarAc> = HashMap::new();
    let mut max_seen_id = scan.max_seen_id;

    for &inst in &insts[first_function_idx..] {
        let ops = inst.operands(words);
        match inst.opcode {
            OP_LABEL => {
                if let Some(&id) = ops.first() {
                    max_seen_id = max_seen_id.max(id);
                }
            }
            OP_BITCAST => {
                if ops.len() == 3 {
                    max_seen_id = max_seen_id.max(ops[1]);
                    if ops[0] == f32_ty && scan.zero_int32_ids.contains(&ops[2]) {
                        zero_f32_ids.insert(ops[1]);
                    }
                }
            }
            OP_COPY_OBJECT => {
                if ops.len() == 3 {
                    max_seen_id = max_seen_id.max(ops[1]);
                    if ops[0] == f32_ty && zero_f32_ids.contains(&ops[2]) {
                        zero_f32_ids.insert(ops[1]);
                    }
                }
            }
            OP_COMPOSITE_CONSTRUCT => {
                if ops.len() >= 2 {
                    max_seen_id = max_seen_id.max(ops[1]);
                    if ops.len() == 6 && ops[0] == v4f32_ty {
                        let mut mask = 0u8;
                        for i in 0..4 {
                            if !zero_f32_ids.contains(&ops[2 + i]) {
                                mask |= 1 << i;
                            }
                        }
                        vec4_write_masks.insert(ops[1], mask);
                    }
                }
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                if ops.len() < 3 {
                    return None;
                }
                let (res_ptr_ty, ac_id, base_id) = (ops[0], ops[1], ops[2]);
                max_seen_id = max_seen_id.max(ac_id);

                if let Some(&cand) = candidates_by_id.get(&base_id) {
                    if ops.len() == 4 {
                        // `ac_v4 = OpAccessChain <ptr Output v4f32> <var> <slot>`
                        let Some(&SpirvType::Pointer {
                            storage: STORAGE_CLASS_OUTPUT,
                            pointee,
                        }) = scan.types.get(&res_ptr_ty)
                        else {
                            return None;
                        };
                        if pointee != v4f32_ty {
                            return None;
                        }
                        if candidates_by_id.contains_key(&ac_id)
                            || ac_f32.contains_key(&ac_id)
                            || ac_v4
                                .insert(
                                    ac_id,
                                    MsV4Ac {
                                        loc: cand.loc,
                                        slot_id: ops[3],
                                    },
                                )
                                .is_some()
                        {
                            return None;
                        }
                    } else if ops.len() == 5 {
                        // `ac_f32 = OpAccessChain <ptr Output f32> <var> <slot> <const_comp>`
                        let Some(&SpirvType::Pointer {
                            storage: STORAGE_CLASS_OUTPUT,
                            pointee,
                        }) = scan.types.get(&res_ptr_ty)
                        else {
                            return None;
                        };
                        if pointee != f32_ty {
                            return None;
                        }
                        let comp = *scan.int32_constants.get(&ops[4])?;
                        if comp >= 4 {
                            return None;
                        }
                        if candidates_by_id.contains_key(&ac_id)
                            || ac_v4.contains_key(&ac_id)
                            || ac_f32
                                .insert(
                                    ac_id,
                                    MsScalarAc {
                                        loc: cand.loc,
                                        slot_id: ops[3],
                                        comp,
                                    },
                                )
                                .is_some()
                        {
                            return None;
                        }
                    } else {
                        return None;
                    }
                } else if let Some(&parent) = ac_v4.get(&base_id) {
                    // Two-step scalar access chain: `OpAccessChain <ptr Output f32> <ac_v4> <const_comp>`
                    if ops.len() != 4 {
                        return None;
                    }
                    let Some(&SpirvType::Pointer {
                        storage: STORAGE_CLASS_OUTPUT,
                        pointee,
                    }) = scan.types.get(&res_ptr_ty)
                    else {
                        return None;
                    };
                    if pointee != f32_ty {
                        return None;
                    }
                    let comp = *scan.int32_constants.get(&ops[3])?;
                    if comp >= 4 {
                        return None;
                    }
                    if candidates_by_id.contains_key(&ac_id)
                        || ac_v4.contains_key(&ac_id)
                        || ac_f32
                            .insert(
                                ac_id,
                                MsScalarAc {
                                    loc: parent.loc,
                                    slot_id: parent.slot_id,
                                    comp,
                                },
                            )
                            .is_some()
                    {
                        return None;
                    }
                } else if ac_f32.contains_key(&base_id) {
                    return None;
                }
            }
            OP_FUNCTION
            | OP_FUNCTION_PARAMETER
            | OP_VARIABLE
            | OP_LOAD
            | OP_FUNCTION_CALL
            | OP_EXT_INST
            | OP_VECTOR_SHUFFLE
            | OP_COMPOSITE_EXTRACT
            | OP_COMPOSITE_INSERT
            | OP_PHI => {
                if let Some(&id) = ops.get(1) {
                    max_seen_id = max_seen_id.max(id);
                }
            }
            _ => {
                if ops.len() >= 2 && scan.types.contains_key(&ops[0]) {
                    max_seen_id = max_seen_id.max(ops[1]);
                }
            }
        }
    }

    // Pass 2b: fail-closed inventory of EVERY use of candidate vars and derived access chains,
    // while accumulating per-location 4-bit write masks.
    let is_cand_var = |id: u32| candidates_by_id.contains_key(&id);
    let is_cand_ac = |id: u32| ac_v4.contains_key(&id) || ac_f32.contains_key(&id);
    let is_tracked = |id: u32| is_cand_var(id) || is_cand_ac(id);

    for &inst in &insts[..first_function_idx] {
        let ops = inst.operands(words);
        if header_inst_has_disallowed_ref(inst.opcode, ops, is_cand_var, is_cand_ac) {
            return None;
        }
    }

    let mut write_mask_by_loc: HashMap<u32, u8> = HashMap::new();
    for &inst in &insts[first_function_idx..] {
        let ops = inst.operands(words);
        match inst.opcode {
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                if ops.len() < 3 {
                    return None;
                }
                let base = ops[2];
                if is_cand_var(base) || ac_v4.contains_key(&base) {
                    // Already validated in Pass 2a; ensure index/type operands are not tracked.
                    if is_tracked(ops[0]) || ops[3..].iter().any(|&id| is_tracked(id)) {
                        return None;
                    }
                } else if ops.iter().any(|&id| is_tracked(id)) {
                    return None;
                }
            }
            OP_STORE => {
                if ops.len() < 2 {
                    return None;
                }
                let (ptr, obj) = (ops[0], ops[1]);
                if is_tracked(obj) || is_cand_var(ptr) {
                    return None;
                }
                if let Some(&ac) = ac_v4.get(&ptr) {
                    // Reject memory operands (e.g. `Aligned 16`) on vec4 stores that may be scalarized.
                    if ops.len() > 2 {
                        return None;
                    }
                    let store_mask = vec4_write_masks.get(&obj).copied().unwrap_or(0xF);
                    *write_mask_by_loc.entry(ac.loc).or_insert(0) |= store_mask;
                } else if let Some(&ac) = ac_f32.get(&ptr) {
                    if ops.len() > 2 {
                        return None;
                    }
                    if !zero_f32_ids.contains(&obj) {
                        *write_mask_by_loc.entry(ac.loc).or_insert(0) |= 1 << ac.comp;
                    }
                }
            }
            _ => {
                if function_inst_uses_tracked_id(inst.opcode, ops, is_tracked) {
                    return None;
                }
            }
        }
    }

    let mut undecorated_out_ptr_by_pointee: HashMap<u32, u32> = HashMap::new();
    for (&ty_id, &ty) in &scan.types {
        if let SpirvType::Pointer {
            storage: STORAGE_CLASS_OUTPUT,
            pointee,
        } = ty
            && !scan.decorated_targets.contains(&ty_id)
        {
            undecorated_out_ptr_by_pointee
                .entry(pointee)
                .or_insert(ty_id);
        }
    }
    // Prefer an undecorated pointer type already used by a candidate variable for `arr_ty`.
    for cand in candidates_by_loc.values() {
        if !scan.decorated_targets.contains(&cand.ptr_ty) && cand.arr_ty == arr_ty {
            undecorated_out_ptr_by_pointee.insert(arr_ty, cand.ptr_ty);
            break;
        }
    }

    Some(MsAnalysis {
        insts,
        first_function_idx,
        mesh_entry_inst_idx: scan.mesh_entry_inst_idx,
        last_annotation_idx,
        f32_ty,
        v4f32_ty,
        arr_ty,
        u32_type_id: scan.u32_type_id,
        u32_const_by_val: scan.u32_const_by_val,
        undecorated_out_ptr_by_pointee,
        candidates_by_loc,
        candidates_by_id,
        ac_v4,
        ac_f32,
        write_mask_by_loc,
        max_seen_id,
    })
}

/// Full analyzed state of `ps_words` ready for compaction and rewrite.
pub(super) struct PsAnalysis {
    pub(super) insts: Vec<InstSpan>,
    pub(super) first_function_idx: usize,
    pub(super) frag_entry_inst_idx: usize,
    pub(super) last_annotation_idx: Option<usize>,
    pub(super) f32_ty: Option<u32>,
    pub(super) v4f32_ty: Option<u32>,
    pub(super) f32_zero_id: Option<u32>,
    pub(super) undecorated_in_v4_ptr: Option<u32>,
    pub(super) candidates_by_loc: BTreeMap<u32, PsCandidateVar>,
    pub(super) candidates_by_id: HashMap<u32, PsCandidateVar>,
    /// `Location`s of `PerVertexKHR` inputs, which keep their numbers in both stages.
    pub(super) pinned: BTreeSet<u32>,
    pub(super) ac_f32: HashMap<u32, PsScalarAc>,
    pub(super) read_mask_by_loc: HashMap<u32, u8>,
    pub(super) max_seen_id: u32,
}

pub(super) fn analyze_fragment_module(words: &[u32], ps_absent: bool) -> Option<PsAnalysis> {
    if !validate_spirv_header(words) {
        return None;
    }
    let (insts, end_word) = frame_insts(words, HEADER_WORDS, false)?;
    if end_word != words.len() {
        return None;
    }
    let first_function_idx = insts
        .iter()
        .position(|inst| inst.opcode == OP_FUNCTION)
        .unwrap_or(insts.len());

    let mut frag_entry_count = 0usize;
    let mut frag_entry_inst_idx = 0usize;
    let mut frag_interface: HashSet<u32> = HashSet::new();
    let mut non_frag_interface: HashSet<u32> = HashSet::new();
    let mut entry_point_fns: HashSet<u32> = HashSet::new();

    let mut last_annotation_idx = None;
    let mut types: HashMap<u32, SpirvType> = HashMap::new();
    let mut structs: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut global_vars: Vec<GlobalVar> = Vec::new();
    let mut locations: HashMap<u32, u32> = HashMap::new();
    let mut built_ins: HashMap<u32, u32> = HashMap::new();
    let mut per_primitive: HashSet<u32> = HashSet::new();
    let mut per_vertex: HashSet<u32> = HashSet::new();
    let mut component_decorated: HashSet<u32> = HashSet::new();
    let mut decorated_targets: HashSet<u32> = HashSet::new();
    let mut group_or_ext_decorated: HashSet<u32> = HashSet::new();
    let mut var_decorations: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut member_locations: HashSet<(u32, u32)> = HashSet::new();
    let mut int32_constants: HashMap<u32, u32> = HashMap::new();
    let mut f32_zero_by_ty: HashMap<u32, u32> = HashMap::new();
    let mut max_seen_id: u32 = 0;

    for (idx, &inst) in insts[..first_function_idx].iter().enumerate() {
        let ops = inst.operands(words);
        if is_annotation_opcode(inst.opcode) {
            last_annotation_idx = Some(idx);
        }
        match inst.opcode {
            OP_ENTRY_POINT => {
                if ops.len() < 3 {
                    return None;
                }
                let model = ops[0];
                let fn_id = ops[1];
                let name_words = spirv_string_word_len(&ops[2..])?;
                let iface = &ops[2 + name_words..];
                entry_point_fns.insert(fn_id);
                if model == EXEC_MODEL_FRAGMENT {
                    frag_entry_count += 1;
                    frag_entry_inst_idx = idx;
                    frag_interface.extend(iface.iter().copied());
                } else {
                    non_frag_interface.extend(iface.iter().copied());
                }
            }
            OP_DECORATE => {
                if ops.len() < 2 {
                    return None;
                }
                let target = ops[0];
                let dec = ops[1];
                decorated_targets.insert(target);
                var_decorations.entry(target).or_default().push(dec);
                match dec {
                    DECORATION_LOCATION => {
                        if ops.len() != 3 {
                            return None;
                        }
                        let loc = ops[2];
                        if locations
                            .insert(target, loc)
                            .is_some_and(|prev| prev != loc)
                        {
                            return None;
                        }
                    }
                    DECORATION_RELAXED_PRECISION
                    | DECORATION_NO_PERSPECTIVE
                    | DECORATION_FLAT
                    | DECORATION_PATCH
                    | DECORATION_CENTROID
                    | DECORATION_SAMPLE => {
                        if ops.len() != 2 {
                            return None;
                        }
                    }
                    DECORATION_BUILT_IN => {
                        built_ins.insert(target, *ops.get(2)?);
                    }
                    DECORATION_COMPONENT => {
                        component_decorated.insert(target);
                    }
                    DECORATION_PER_PRIMITIVE_EXT => {
                        per_primitive.insert(target);
                    }
                    DECORATION_PER_VERTEX_KHR => {
                        per_vertex.insert(target);
                    }
                    _ => {}
                }
            }
            OP_MEMBER_DECORATE => {
                if ops.len() < 3 {
                    return None;
                }
                let key = (ops[0], ops[1]);
                match ops[2] {
                    DECORATION_BUILT_IN => {
                        let bi = *ops.get(3)?;
                        if matches!(bi, BUILTIN_BARY_COORD_KHR | BUILTIN_BARY_COORD_NO_PERSP_KHR) {
                            return None;
                        }
                    }
                    DECORATION_LOCATION => {
                        member_locations.insert(key);
                    }
                    DECORATION_PER_VERTEX_KHR => return None,
                    _ => {}
                }
            }
            OP_GROUP_DECORATE => {
                if ops.is_empty() {
                    return None;
                }
                for &t in &ops[1..] {
                    decorated_targets.insert(t);
                    group_or_ext_decorated.insert(t);
                }
            }
            OP_DECORATE_ID | OP_DECORATE_STRING => {
                if let Some(&target) = ops.first() {
                    decorated_targets.insert(target);
                    group_or_ext_decorated.insert(target);
                }
            }
            OP_TYPE_BOOL => {
                let id = *ops.first()?;
                max_seen_id = max_seen_id.max(id);
                types.insert(id, SpirvType::Bool);
            }
            OP_TYPE_INT => {
                if ops.len() != 3 {
                    return None;
                }
                let (id, width, signedness) = (ops[0], ops[1], ops[2]);
                max_seen_id = max_seen_id.max(id);
                types.insert(
                    id,
                    SpirvType::Int {
                        width,
                        signed: signedness != 0,
                    },
                );
            }
            OP_TYPE_FLOAT => {
                if ops.len() != 2 {
                    return None;
                }
                let (id, width) = (ops[0], ops[1]);
                max_seen_id = max_seen_id.max(id);
                types.insert(id, SpirvType::Float { width });
            }
            OP_TYPE_VECTOR => {
                if ops.len() != 3 {
                    return None;
                }
                let (id, elem, count) = (ops[0], ops[1], ops[2]);
                max_seen_id = max_seen_id.max(id);
                types.insert(id, SpirvType::Vector { elem, count });
            }
            OP_TYPE_ARRAY => {
                if ops.len() != 3 {
                    return None;
                }
                let (id, elem, len_const) = (ops[0], ops[1], ops[2]);
                max_seen_id = max_seen_id.max(id);
                types.insert(id, SpirvType::Array { elem, len_const });
            }
            OP_TYPE_STRUCT => {
                let id = *ops.first()?;
                max_seen_id = max_seen_id.max(id);
                types.insert(id, SpirvType::Struct);
                structs.insert(id, ops[1..].to_vec());
            }
            OP_TYPE_POINTER => {
                if ops.len() != 3 {
                    return None;
                }
                let (id, storage, pointee) = (ops[0], ops[1], ops[2]);
                max_seen_id = max_seen_id.max(id);
                types.insert(id, SpirvType::Pointer { storage, pointee });
            }
            OP_TYPE_VOID
            | OP_TYPE_MATRIX
            | OP_TYPE_IMAGE
            | OP_TYPE_SAMPLER
            | OP_TYPE_SAMPLED_IMAGE
            | OP_TYPE_RUNTIME_ARRAY
            | OP_TYPE_FUNCTION => {
                let id = *ops.first()?;
                max_seen_id = max_seen_id.max(id);
                types.insert(id, SpirvType::Other);
            }
            OP_EXT_INST_IMPORT | OP_STRING | OP_DECORATION_GROUP => {
                if let Some(&id) = ops.first() {
                    max_seen_id = max_seen_id.max(id);
                }
            }
            OP_CONSTANT => {
                if ops.len() < 3 {
                    return None;
                }
                let (ty, id, val) = (ops[0], ops[1], ops[2]);
                max_seen_id = max_seen_id.max(id);
                match types.get(&ty) {
                    Some(&SpirvType::Int { width: 32, .. }) => {
                        int32_constants.insert(id, val);
                    }
                    Some(&SpirvType::Float { width: 32 }) if val == 0 => {
                        f32_zero_by_ty.entry(ty).or_insert(id);
                    }
                    _ => {}
                }
            }
            OP_CONSTANT_NULL => {
                if ops.len() != 2 {
                    return None;
                }
                let (ty, id) = (ops[0], ops[1]);
                max_seen_id = max_seen_id.max(id);
                match types.get(&ty) {
                    Some(&SpirvType::Int { width: 32, .. }) => {
                        int32_constants.insert(id, 0);
                    }
                    Some(&SpirvType::Float { width: 32 }) => {
                        f32_zero_by_ty.entry(ty).or_insert(id);
                    }
                    _ => {}
                }
            }
            OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT_COMPOSITE
            | OP_CONSTANT_SAMPLER
            | OP_SPEC_CONSTANT_TRUE
            | OP_SPEC_CONSTANT_FALSE
            | OP_SPEC_CONSTANT
            | OP_SPEC_CONSTANT_COMPOSITE
            | OP_SPEC_CONSTANT_OP
            | OP_UNDEF => {
                if let Some(&id) = ops.get(1) {
                    max_seen_id = max_seen_id.max(id);
                }
            }
            OP_VARIABLE => {
                if ops.len() < 3 {
                    return None;
                }
                let (ptr_ty, var_id, storage_class) = (ops[0], ops[1], ops[2]);
                max_seen_id = max_seen_id.max(var_id);
                global_vars.push(GlobalVar {
                    ptr_ty,
                    var_id,
                    storage_class,
                    has_initializer: ops.len() > 3,
                });
            }
            _ => {}
        }
    }

    if frag_entry_count != 1 {
        return None;
    }

    // Validate all `Input` variables in `ps_words`.
    let mut candidates_by_loc: BTreeMap<u32, PsCandidateVar> = BTreeMap::new();
    let mut candidates_by_id: HashMap<u32, PsCandidateVar> = HashMap::new();
    let mut canonical_types: Option<(u32, u32)> = None; // (f32_ty, v4f32_ty)
    let mut pinned: BTreeSet<u32> = BTreeSet::new();

    for gv in &global_vars {
        if gv.storage_class != STORAGE_CLASS_INPUT {
            continue;
        }
        if !frag_interface.contains(&gv.var_id) {
            if locations.contains_key(&gv.var_id) {
                return None;
            }
            continue;
        }
        if let Some(&SpirvType::Pointer { pointee, .. }) = types.get(&gv.ptr_ty)
            && let Some(members) = structs.get(&pointee)
            && (0..members.len()).any(|i| member_locations.contains(&(pointee, i as u32)))
        {
            return None;
        }

        let Some(&loc) = locations.get(&gv.var_id) else {
            continue;
        };

        // Synthesized empty fragment shaders (`ps_absent == true`) must carry zero `Location` inputs.
        if ps_absent {
            return None;
        }

        if gv.has_initializer
            || built_ins.contains_key(&gv.var_id)
            || per_primitive.contains(&gv.var_id)
            || component_decorated.contains(&gv.var_id)
            || group_or_ext_decorated.contains(&gv.var_id)
            || non_frag_interface.contains(&gv.var_id)
            || entry_point_fns.contains(&gv.var_id)
        {
            return None;
        }

        if per_vertex.contains(&gv.var_id) {
            let Some(&SpirvType::Pointer {
                storage: STORAGE_CLASS_INPUT,
                pointee,
            }) = types.get(&gv.ptr_ty)
            else {
                return None;
            };
            let (elem, _) = array_of(&types, pointee)?;
            if !takes_one_location(&types, elem) || !pinned.insert(loc) {
                return None;
            }
            continue;
        }

        let mut quals = InterpQuals::default();
        if let Some(decs) = var_decorations.get(&gv.var_id) {
            for &dec in decs {
                if dec == DECORATION_LOCATION {
                    continue;
                }
                if !quals.try_insert(dec) {
                    return None;
                }
            }
        }

        // Pointee must be `vec4<f32>` (rejects arrays, scalars, non-vec4, integers, f16, structs).
        let Some(&SpirvType::Pointer {
            storage: STORAGE_CLASS_INPUT,
            pointee: v4f32_ty,
        }) = types.get(&gv.ptr_ty)
        else {
            return None;
        };
        let Some(&SpirvType::Vector {
            elem: f32_ty,
            count: 4,
        }) = types.get(&v4f32_ty)
        else {
            return None;
        };
        if !matches!(types.get(&f32_ty), Some(SpirvType::Float { width: 32 })) {
            return None;
        }

        match canonical_types {
            None => canonical_types = Some((f32_ty, v4f32_ty)),
            Some((cf, cv)) if cf == f32_ty && cv == v4f32_ty => {}
            Some(_) => return None,
        }

        let cand = PsCandidateVar {
            loc,
            ptr_ty: gv.ptr_ty,
            quals,
        };
        if candidates_by_loc.insert(loc, cand).is_some()
            || candidates_by_id.insert(gv.var_id, cand).is_some()
        {
            return None;
        }
    }

    // Every `PerVertexKHR` decoration must be on one of the inputs pinned above, and no other
    // input may share a pinned `Location`.
    if per_vertex.len() != pinned.len() || candidates_by_loc.keys().any(|loc| pinned.contains(loc))
    {
        return None;
    }

    if candidates_by_loc.is_empty() {
        return Some(PsAnalysis {
            insts,
            first_function_idx,
            frag_entry_inst_idx,
            last_annotation_idx,
            f32_ty: None,
            v4f32_ty: None,
            f32_zero_id: None,
            undecorated_in_v4_ptr: None,
            candidates_by_loc,
            candidates_by_id,
            pinned,
            ac_f32: HashMap::new(),
            read_mask_by_loc: HashMap::new(),
            max_seen_id,
        });
    }

    let (f32_ty, v4f32_ty) = canonical_types?;

    // Pass 2a: discover scalar `OpAccessChain`s and `OpLoad`s of candidate `Input` variables.
    let mut ac_f32: HashMap<u32, PsScalarAc> = HashMap::new();
    let mut v4_loads: HashMap<u32, (u32, usize)> = HashMap::new(); // loaded_id -> (loc, inst_idx)
    let mut read_mask_by_loc: HashMap<u32, u8> = HashMap::new();

    for (rel_idx, &inst) in insts[first_function_idx..].iter().enumerate() {
        let inst_idx = first_function_idx + rel_idx;
        let ops = inst.operands(words);
        match inst.opcode {
            OP_LABEL => {
                if let Some(&id) = ops.first() {
                    max_seen_id = max_seen_id.max(id);
                }
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                if ops.len() < 3 {
                    return None;
                }
                let (res_ptr_ty, ac_id, base_id) = (ops[0], ops[1], ops[2]);
                max_seen_id = max_seen_id.max(ac_id);

                if let Some(&cand) = candidates_by_id.get(&base_id) {
                    if ops.len() != 4 {
                        return None;
                    }
                    let Some(&SpirvType::Pointer {
                        storage: STORAGE_CLASS_INPUT,
                        pointee,
                    }) = types.get(&res_ptr_ty)
                    else {
                        return None;
                    };
                    if pointee != f32_ty {
                        return None;
                    }
                    let comp = *int32_constants.get(&ops[3])?;
                    if comp >= 4 {
                        return None;
                    }
                    if candidates_by_id.contains_key(&ac_id)
                        || ac_f32
                            .insert(
                                ac_id,
                                PsScalarAc {
                                    loc: cand.loc,
                                    comp,
                                },
                            )
                            .is_some()
                    {
                        return None;
                    }
                } else if ac_f32.contains_key(&base_id) {
                    return None;
                }
            }
            OP_LOAD => {
                if ops.len() < 3 {
                    return None;
                }
                let (res_ty, res_id, ptr_id) = (ops[0], ops[1], ops[2]);
                max_seen_id = max_seen_id.max(res_id);
                if let Some(&cand) = candidates_by_id.get(&ptr_id) {
                    if ops.len() != 3 || res_ty != v4f32_ty {
                        return None;
                    }
                    if v4_loads.insert(res_id, (cand.loc, inst_idx)).is_some() {
                        return None;
                    }
                } else if let Some(&ac) = ac_f32.get(&ptr_id) {
                    if ops.len() != 3 || res_ty != f32_ty {
                        return None;
                    }
                    *read_mask_by_loc.entry(ac.loc).or_insert(0) |= 1 << ac.comp;
                }
            }
            OP_FUNCTION
            | OP_FUNCTION_PARAMETER
            | OP_VARIABLE
            | OP_FUNCTION_CALL
            | OP_EXT_INST
            | OP_VECTOR_SHUFFLE
            | OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_COMPOSITE_INSERT
            | OP_COPY_OBJECT
            | OP_BITCAST
            | OP_PHI => {
                if let Some(&id) = ops.get(1) {
                    max_seen_id = max_seen_id.max(id);
                }
            }
            _ => {
                if ops.len() >= 2 && types.contains_key(&ops[0]) {
                    max_seen_id = max_seen_id.max(ops[1]);
                }
            }
        }
    }

    // Pass 2b: fail-closed inventory of EVERY use of candidate vars and derived access chains,
    // plus exact PS component read-mask calculation from uses of `v4_loads`.
    let is_cand_var = |id: u32| candidates_by_id.contains_key(&id);
    let is_cand_ac = |id: u32| ac_f32.contains_key(&id);
    let is_tracked = |id: u32| is_cand_var(id) || is_cand_ac(id);

    for &inst in &insts[..first_function_idx] {
        let ops = inst.operands(words);
        if header_inst_has_disallowed_ref(inst.opcode, ops, is_cand_var, is_cand_ac) {
            return None;
        }
    }

    for (rel_idx, &inst) in insts[first_function_idx..].iter().enumerate() {
        let inst_idx = first_function_idx + rel_idx;
        let ops = inst.operands(words);

        // 1. Validate uses of tracked pointer IDs (`candidates_by_id`, `ac_f32`).
        match inst.opcode {
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                if ops.len() < 3 {
                    return None;
                }
                if is_cand_var(ops[2]) {
                    if is_tracked(ops[0]) || ops[3..].iter().any(|&id| is_tracked(id)) {
                        return None;
                    }
                } else if ops.iter().any(|&id| is_tracked(id)) {
                    return None;
                }
            }
            OP_LOAD => {
                if ops.len() < 3 {
                    return None;
                }
                if is_tracked(ops[0]) || is_tracked(ops[1]) {
                    return None;
                }
                // `ops[2]` is already validated in Pass 2a if tracked.
            }
            _ => {
                if function_inst_uses_tracked_id(inst.opcode, ops, is_tracked) {
                    return None;
                }
            }
        }

        // 2. Accumulate PS read masks from every use of any `v4_loads` result ID.
        if !v4_loads.is_empty() {
            match inst.opcode {
                OP_COMPOSITE_EXTRACT => {
                    if let Some(&src_id) = ops.get(2)
                        && let Some(&(loc, _)) = v4_loads.get(&src_id)
                    {
                        if ops.len() == 4 && ops[3] < 4 {
                            *read_mask_by_loc.entry(loc).or_insert(0) |= 1 << ops[3];
                        } else {
                            *read_mask_by_loc.entry(loc).or_insert(0) = 0xF;
                        }
                    }
                }
                OP_VECTOR_SHUFFLE => {
                    if ops.len() >= 4 {
                        let v1 = ops[2];
                        let v2 = ops[3];
                        let l1 = v4_loads.get(&v1).map(|&(loc, _)| loc);
                        let l2 = v4_loads.get(&v2).map(|&(loc, _)| loc);
                        if l1.is_some() || l2.is_some() {
                            for &c in &ops[4..] {
                                if c == u32::MAX {
                                    continue;
                                }
                                if c < 4 {
                                    if let Some(loc) = l1 {
                                        *read_mask_by_loc.entry(loc).or_insert(0) |= 1 << c;
                                    }
                                } else if c < 8 {
                                    if let Some(loc) = l2 {
                                        *read_mask_by_loc.entry(loc).or_insert(0) |= 1 << (c - 4);
                                    }
                                } else {
                                    if let Some(loc) = l1 {
                                        *read_mask_by_loc.entry(loc).or_insert(0) = 0xF;
                                    }
                                    if let Some(loc) = l2 {
                                        *read_mask_by_loc.entry(loc).or_insert(0) = 0xF;
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {
                    visit_function_inst_id_operands(inst.opcode, ops, |id| {
                        if let Some(&(loc, def_idx)) = v4_loads.get(&id)
                            && def_idx != inst_idx
                        {
                            *read_mask_by_loc.entry(loc).or_insert(0) = 0xF;
                        }
                    });
                }
            }
        }
    }

    let mut undecorated_in_v4_ptr = None;
    for cand in candidates_by_loc.values() {
        if !decorated_targets.contains(&cand.ptr_ty) {
            undecorated_in_v4_ptr = Some(cand.ptr_ty);
            break;
        }
    }
    if undecorated_in_v4_ptr.is_none() {
        for (&ty_id, &ty) in &types {
            if let SpirvType::Pointer {
                storage: STORAGE_CLASS_INPUT,
                pointee,
            } = ty
                && pointee == v4f32_ty
                && !decorated_targets.contains(&ty_id)
            {
                undecorated_in_v4_ptr = Some(ty_id);
                break;
            }
        }
    }

    Some(PsAnalysis {
        insts,
        first_function_idx,
        frag_entry_inst_idx,
        last_annotation_idx,
        f32_ty: Some(f32_ty),
        v4f32_ty: Some(v4f32_ty),
        f32_zero_id: f32_zero_by_ty.get(&f32_ty).copied(),
        undecorated_in_v4_ptr,
        candidates_by_loc,
        candidates_by_id,
        pinned,
        ac_f32,
        read_mask_by_loc,
        max_seen_id,
    })
}
