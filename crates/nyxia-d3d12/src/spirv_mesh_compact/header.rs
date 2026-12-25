use std::collections::{HashMap, HashSet};

use super::{
    BUILTIN_PRIMITIVE_LINE_INDICES_EXT, BUILTIN_PRIMITIVE_POINT_INDICES_EXT,
    BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT, DECORATION_BUILT_IN, DECORATION_CENTROID,
    DECORATION_COMPONENT, DECORATION_FLAT, DECORATION_LOCATION, DECORATION_NO_PERSPECTIVE,
    DECORATION_PATCH, DECORATION_PER_PRIMITIVE_EXT, DECORATION_RELAXED_PRECISION,
    DECORATION_SAMPLE, EXEC_MODEL_MESH_EXT, EXECUTION_MODE_OUTPUT_PRIMITIVES_EXT,
    EXECUTION_MODE_OUTPUT_VERTICES, GlobalVar, HEADER_WORDS, InstSpan, OP_CONSTANT,
    OP_CONSTANT_COMPOSITE, OP_CONSTANT_FALSE, OP_CONSTANT_NULL, OP_CONSTANT_SAMPLER,
    OP_CONSTANT_TRUE, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_DECORATION_GROUP,
    OP_ENTRY_POINT, OP_EXECUTION_MODE, OP_EXT_INST_IMPORT, OP_GROUP_DECORATE, OP_MEMBER_DECORATE,
    OP_SPEC_CONSTANT, OP_SPEC_CONSTANT_COMPOSITE, OP_SPEC_CONSTANT_FALSE, OP_SPEC_CONSTANT_OP,
    OP_SPEC_CONSTANT_TRUE, OP_STRING, OP_TYPE_ARRAY, OP_TYPE_BOOL, OP_TYPE_FLOAT, OP_TYPE_FUNCTION,
    OP_TYPE_IMAGE, OP_TYPE_INT, OP_TYPE_MATRIX, OP_TYPE_POINTER, OP_TYPE_RUNTIME_ARRAY,
    OP_TYPE_SAMPLED_IMAGE, OP_TYPE_SAMPLER, OP_TYPE_STRUCT, OP_TYPE_VECTOR, OP_TYPE_VOID, OP_UNDEF,
    OP_VARIABLE, STORAGE_CLASS_OUTPUT, SpirvType, frame_insts, is_annotation_opcode,
    spirv_string_word_len, validate_spirv_header,
};

/// Scalars of a mesh built-in's element type, matching `gantry-host`'s `built_in_scalars`.
fn built_in_scalars(
    types: &HashMap<u32, SpirvType>,
    u32_constants: &HashMap<u32, u32>,
    ty: u32,
) -> Option<u32> {
    match types.get(&ty)? {
        SpirvType::Bool => Some(1),
        SpirvType::Int { width: 32, .. } | SpirvType::Float { width: 32 } => Some(1),
        &SpirvType::Vector { elem, count } => match types.get(&elem)? {
            SpirvType::Int { width: 32, .. } | SpirvType::Float { width: 32 } => Some(count),
            _ => None,
        },
        &SpirvType::Array { elem, len_const } => built_in_scalars(types, u32_constants, elem)?
            .checked_mul(*u32_constants.get(&len_const)?),
        _ => None,
    }
}

/// Effective locations of a mesh custom attribute's element type, matching `gantry-host`.
fn effective_locations(
    types: &HashMap<u32, SpirvType>,
    u32_constants: &HashMap<u32, u32>,
    ty: u32,
) -> Option<u32> {
    match types.get(&ty)? {
        SpirvType::Int { width: 32, .. } | SpirvType::Float { width: 32 } => Some(1),
        &SpirvType::Vector { elem, count } if count <= 4 => match types.get(&elem)? {
            SpirvType::Int { width: 32, .. } | SpirvType::Float { width: 32 } => Some(1),
            _ => None,
        },
        &SpirvType::Array { elem, len_const } => effective_locations(types, u32_constants, elem)?
            .checked_mul(*u32_constants.get(&len_const)?),
        _ => None,
    }
}

/// Parsed header/declaration state for a `MeshEXT` module.
pub(super) struct MeshHeaderScan {
    pub(super) header_insts: Vec<InstSpan>,
    pub(super) fn_start_word: usize,
    pub(super) output_vertices: u32,
    pub(super) output_primitives: u32,
    pub(super) per_vertex_scalars: u32,
    pub(super) per_primitive_scalars: u32,
    pub(super) output_memory_bytes: u64,
    pub(super) mesh_entry_count: usize,
    pub(super) mesh_entry_inst_idx: usize,
    pub(super) mesh_interface: HashSet<u32>,
    pub(super) non_mesh_interface: HashSet<u32>,
    pub(super) entry_point_fns: HashSet<u32>,
    pub(super) last_annotation_idx: Option<usize>,
    pub(super) types: HashMap<u32, SpirvType>,
    pub(super) structs: HashMap<u32, Vec<u32>>,
    pub(super) global_vars: Vec<GlobalVar>,
    pub(super) locations: HashMap<u32, u32>,
    pub(super) built_ins: HashMap<u32, u32>,
    pub(super) per_primitive: HashSet<u32>,
    pub(super) component_decorated: HashSet<u32>,
    pub(super) decorated_targets: HashSet<u32>,
    pub(super) group_or_ext_decorated: HashSet<u32>,
    pub(super) var_decorations: HashMap<u32, Vec<u32>>,
    pub(super) member_locations: HashSet<(u32, u32)>,
    pub(super) int32_constants: HashMap<u32, u32>,
    pub(super) u32_type_id: Option<u32>,
    pub(super) u32_const_by_val: HashMap<u32, u32>,
    pub(super) zero_int32_ids: HashSet<u32>,
    pub(super) zero_f32_ids: HashSet<u32>,
    pub(super) global_vec4_write_masks: HashMap<u32, u8>,
    pub(super) max_seen_id: u32,
}

/// Scan `ms_words` header/declarations up to the first `OpFunction` and compute Vulkan's exact
/// *Mesh Shader Output* byte count (`granularity = 1/1`).
pub(super) fn scan_mesh_header(words: &[u32]) -> Option<MeshHeaderScan> {
    if !validate_spirv_header(words) {
        return None;
    }
    let (header_insts, fn_start_word) = frame_insts(words, HEADER_WORDS, true)?;

    let mut mesh_entry_count = 0usize;
    let mut mesh_entry_inst_idx = 0usize;
    let mut mesh_entry_fn_id = 0u32;
    let mut mesh_interface = HashSet::new();
    let mut non_mesh_interface = HashSet::new();
    let mut entry_point_fns = HashSet::new();

    let mut output_vertices_map: HashMap<u32, u32> = HashMap::new();
    let mut output_primitives_map: HashMap<u32, u32> = HashMap::new();

    let mut last_annotation_idx = None;
    let mut types: HashMap<u32, SpirvType> = HashMap::new();
    let mut structs: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut global_vars: Vec<GlobalVar> = Vec::new();
    let mut locations: HashMap<u32, u32> = HashMap::new();
    let mut built_ins: HashMap<u32, u32> = HashMap::new();
    let mut per_primitive: HashSet<u32> = HashSet::new();
    let mut component_decorated: HashSet<u32> = HashSet::new();
    let mut decorated_targets: HashSet<u32> = HashSet::new();
    let mut group_or_ext_decorated: HashSet<u32> = HashSet::new();
    let mut group_decorates: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut var_decorations: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut member_built_ins: HashMap<(u32, u32), u32> = HashMap::new();
    let mut member_locations: HashSet<(u32, u32)> = HashSet::new();
    let mut member_per_primitive: HashSet<(u32, u32)> = HashSet::new();

    let mut int32_constants: HashMap<u32, u32> = HashMap::new();
    let mut u32_type_id: Option<u32> = None;
    let mut u32_const_by_val: HashMap<u32, u32> = HashMap::new();
    let mut zero_int32_ids: HashSet<u32> = HashSet::new();
    let mut zero_f32_ids: HashSet<u32> = HashSet::new();
    let mut global_vec4_write_masks: HashMap<u32, u8> = HashMap::new();
    let mut max_seen_id: u32 = 0;

    for (idx, &inst) in header_insts.iter().enumerate() {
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
                if model == EXEC_MODEL_MESH_EXT {
                    mesh_entry_count += 1;
                    mesh_entry_inst_idx = idx;
                    mesh_entry_fn_id = fn_id;
                    mesh_interface.extend(iface.iter().copied());
                } else {
                    non_mesh_interface.extend(iface.iter().copied());
                }
            }
            OP_EXECUTION_MODE => {
                if ops.len() < 2 {
                    return None;
                }
                let entry = ops[0];
                match ops[1] {
                    EXECUTION_MODE_OUTPUT_VERTICES => {
                        output_vertices_map.insert(entry, *ops.get(2)?);
                    }
                    EXECUTION_MODE_OUTPUT_PRIMITIVES_EXT => {
                        output_primitives_map.insert(entry, *ops.get(2)?);
                    }
                    _ => {}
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
                        member_built_ins.insert(key, *ops.get(3)?);
                    }
                    DECORATION_LOCATION => {
                        member_locations.insert(key);
                    }
                    DECORATION_PER_PRIMITIVE_EXT => {
                        member_per_primitive.insert(key);
                    }
                    _ => {}
                }
            }
            OP_GROUP_DECORATE => {
                if ops.is_empty() {
                    return None;
                }
                let group = ops[0];
                for &t in &ops[1..] {
                    decorated_targets.insert(t);
                    group_or_ext_decorated.insert(t);
                }
                group_decorates.push((group, ops[1..].to_vec()));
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
                if width == 32 && signedness == 0 && u32_type_id.is_none() {
                    u32_type_id = Some(id);
                }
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
                    Some(&SpirvType::Int { width: 32, signed }) => {
                        int32_constants.insert(id, val);
                        if !signed {
                            u32_const_by_val.entry(val).or_insert(id);
                        }
                        if val == 0 {
                            zero_int32_ids.insert(id);
                        }
                    }
                    Some(&SpirvType::Float { width: 32 }) if val == 0 => {
                        zero_f32_ids.insert(id);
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
                    Some(&SpirvType::Int { width: 32, signed }) => {
                        int32_constants.insert(id, 0);
                        if !signed {
                            u32_const_by_val.entry(0).or_insert(id);
                        }
                        zero_int32_ids.insert(id);
                    }
                    Some(&SpirvType::Float { width: 32 }) => {
                        zero_f32_ids.insert(id);
                    }
                    Some(&SpirvType::Vector { elem, count: 4 })
                        if matches!(types.get(&elem), Some(SpirvType::Float { width: 32 })) =>
                    {
                        global_vec4_write_masks.insert(id, 0);
                    }
                    _ => {}
                }
            }
            OP_CONSTANT_COMPOSITE => {
                if ops.len() < 2 {
                    return None;
                }
                let (ty, id) = (ops[0], ops[1]);
                max_seen_id = max_seen_id.max(id);
                if ops.len() == 6
                    && let Some(&SpirvType::Vector { elem, count: 4 }) = types.get(&ty)
                    && matches!(types.get(&elem), Some(SpirvType::Float { width: 32 }))
                {
                    let mut mask = 0u8;
                    for i in 0..4 {
                        if !zero_f32_ids.contains(&ops[2 + i]) {
                            mask |= 1 << i;
                        }
                    }
                    global_vec4_write_masks.insert(id, mask);
                }
            }
            OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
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

    if mesh_entry_count != 1 {
        return None;
    }

    // Resolve `OpGroupDecorate` for accurate fast-path output-memory calculation.
    for (group, targets) in &group_decorates {
        let g_loc = locations.get(group).copied();
        let g_bi = built_ins.get(group).copied();
        let g_pp = per_primitive.contains(group);
        let g_comp = component_decorated.contains(group);
        for &target in targets {
            if let Some(loc) = g_loc {
                locations.entry(target).or_insert(loc);
            }
            if let Some(bi) = g_bi {
                built_ins.entry(target).or_insert(bi);
            }
            if g_pp {
                per_primitive.insert(target);
            }
            if g_comp {
                component_decorated.insert(target);
            }
        }
    }

    let output_vertices = *output_vertices_map.get(&mesh_entry_fn_id)?;
    let output_primitives = *output_primitives_map.get(&mesh_entry_fn_id)?;

    // Compute per-vertex and per-primitive scalar counts over the `MeshEXT` interface,
    // matching `gantry-host/src/vkhost/shaders.rs` and `vkhost/mesh.rs`.
    let mut per_vertex_scalars = 0u32;
    let mut per_primitive_scalars = 0u32;
    let mut counted_vars: HashSet<u32> = HashSet::new();

    for gv in &global_vars {
        if gv.storage_class != STORAGE_CLASS_OUTPUT
            || !mesh_interface.contains(&gv.var_id)
            || !counted_vars.insert(gv.var_id)
        {
            continue;
        }
        let Some(&SpirvType::Pointer {
            storage: STORAGE_CLASS_OUTPUT,
            pointee: array_ty,
        }) = types.get(&gv.ptr_ty)
        else {
            continue;
        };
        let Some(&SpirvType::Array { elem, .. }) = types.get(&array_ty) else {
            continue;
        };
        let var_prim = per_primitive.contains(&gv.var_id);
        let mut add = |primitive: bool, scalars: u32| {
            if primitive {
                per_primitive_scalars = per_primitive_scalars.saturating_add(scalars);
            } else {
                per_vertex_scalars = per_vertex_scalars.saturating_add(scalars);
            }
        };

        if let Some(&bi) = built_ins.get(&gv.var_id) {
            match bi {
                BUILTIN_PRIMITIVE_POINT_INDICES_EXT
                | BUILTIN_PRIMITIVE_LINE_INDICES_EXT
                | BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT => {}
                _ => {
                    if let Some(scalars) = built_in_scalars(&types, &int32_constants, elem) {
                        add(var_prim, scalars);
                    }
                }
            }
        } else if locations.contains_key(&gv.var_id) {
            if let Some(count) = effective_locations(&types, &int32_constants, elem) {
                add(var_prim, count.saturating_mul(4));
            }
        } else if let Some(members) = structs.get(&elem) {
            let mut block_v = 0u32;
            let mut block_p = 0u32;
            let ok = members.iter().enumerate().all(|(index, &member_ty)| {
                let key = (elem, index as u32);
                let is_prim = var_prim || member_per_primitive.contains(&key);
                let scalars = if let Some(&bi) = member_built_ins.get(&key) {
                    match bi {
                        BUILTIN_PRIMITIVE_POINT_INDICES_EXT
                        | BUILTIN_PRIMITIVE_LINE_INDICES_EXT
                        | BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT => Some(0),
                        _ => built_in_scalars(&types, &int32_constants, member_ty),
                    }
                } else if member_locations.contains(&key) {
                    effective_locations(&types, &int32_constants, member_ty)
                        .map(|c| c.saturating_mul(4))
                } else {
                    None
                };
                let Some(s) = scalars else {
                    return false;
                };
                if is_prim {
                    block_p = block_p.saturating_add(s);
                } else {
                    block_v = block_v.saturating_add(s);
                }
                true
            });
            if ok {
                add(false, block_v);
                add(true, block_p);
            }
        }
    }

    let output_memory_bytes = u64::from(per_vertex_scalars)
        .saturating_mul(4)
        .saturating_mul(u64::from(output_vertices))
        .saturating_add(
            u64::from(per_primitive_scalars)
                .saturating_mul(4)
                .saturating_mul(u64::from(output_primitives)),
        );

    Some(MeshHeaderScan {
        header_insts,
        fn_start_word,
        output_vertices,
        output_primitives,
        per_vertex_scalars,
        per_primitive_scalars,
        output_memory_bytes,
        mesh_entry_count,
        mesh_entry_inst_idx,
        mesh_interface,
        non_mesh_interface,
        entry_point_fns,
        last_annotation_idx,
        types,
        structs,
        global_vars,
        locations,
        built_ins,
        per_primitive,
        component_decorated,
        decorated_targets,
        group_or_ext_decorated,
        var_decorations,
        member_locations,
        int32_constants,
        u32_type_id,
        u32_const_by_val,
        zero_int32_ids,
        zero_f32_ids,
        global_vec4_write_masks,
        max_seen_id,
    })
}

/// Compute Vulkan's *Mesh Shader Output* byte count for `ms_words` (with granularity `1/1`),
/// returning `None` if `ms_words` is malformed or not a single-entry `MeshEXT` module.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn mesh_output_memory_bytes(ms_words: &[u32]) -> Option<u64> {
    scan_mesh_header(ms_words).map(|s| s.output_memory_bytes)
}
