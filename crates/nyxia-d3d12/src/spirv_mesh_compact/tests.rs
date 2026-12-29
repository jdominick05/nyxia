use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

use super::*;

const CAPABILITY_SHADER: u32 = 1;
const CAPABILITY_CLIP_DISTANCE: u32 = 32;
const CAPABILITY_FLOAT16: u32 = 9;
const CAPABILITY_SAMPLE_RATE_SHADING: u32 = 35;
const CAPABILITY_STORAGE_INPUT_OUTPUT_16: u32 = 4436;
const CAPABILITY_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
const CAPABILITY_MESH_SHADING_EXT: u32 = 5283;
const EXECUTION_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXECUTION_MODE_LOCAL_SIZE: u32 = 17;
const EXECUTION_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const DECORATION_BLOCK: u32 = 2;
const OP_SET_MESH_OUTPUTS_EXT: u32 = 5295;
const OP_F_ADD: u32 = 129;

fn push_inst(out: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
    out.push(encode_word0((operands.len() + 1) as u32, opcode));
    out.extend_from_slice(operands);
}

fn encode_string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

fn push_entry_point(out: &mut Vec<u32>, model: u32, fn_id: u32, name: &str, iface: &[u32]) {
    let mut ops = vec![model, fn_id];
    ops.extend(encode_string(name));
    ops.extend_from_slice(iface);
    push_inst(out, OP_ENTRY_POINT, &ops);
}

fn push_extension(out: &mut Vec<u32>, name: &str) {
    let ops = encode_string(name);
    push_inst(out, OP_EXTENSION, &ops);
}

fn push_name(out: &mut Vec<u32>, id: u32, name: &str) {
    let mut ops = vec![id];
    ops.extend(encode_string(name));
    push_inst(out, OP_NAME, &ops);
}

/// Run `spirv-val --target-env vulkan1.3` when `spirv-val` is available on `PATH`.
fn validate_with_spirv_val_if_present(words: &[u32]) {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    let Ok(mut child) = Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return;
    };
    if let Some(mut stdin) = child.stdin.take() {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let _ = stdin.write_all(&bytes);
    }
    let output = child.wait_with_output().expect("wait spirv-val");
    assert!(
        output.status.success(),
        "spirv-val rejected compacted SPIR-V:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Unconditional structural SPIR-V verifier (runs in CI without `spirv-val`).
///
/// Verifies header magic/version/bound, instruction framing, strict SPIR-V logical section
/// ordering, all IDs strictly below `id_bound`, all `OpName`/`OpDecorate` targets defined,
/// all `OpEntryPoint` interface variables declared as global `OpVariable`s, and returns
/// `(loc -> sorted decorations)` for interface `Location` variables of `storage_class`.
fn rescan_and_assert_valid(words: &[u32], storage_class: u32) -> BTreeMap<u32, Vec<u32>> {
    assert!(validate_spirv_header(words), "invalid SPIR-V header");
    let bound = words[3];
    let (insts, end_word) = frame_insts(words, HEADER_WORDS, false).expect("valid framing");
    assert_eq!(end_word, words.len());

    let section_of = |opcode: u32| -> u8 {
        match opcode {
            OP_CAPABILITY => 1,
            OP_EXTENSION => 2,
            OP_EXT_INST_IMPORT => 3,
            OP_MEMORY_MODEL => 4,
            OP_ENTRY_POINT => 5,
            OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => 6,
            OP_STRING | OP_SOURCE | OP_SOURCE_CONTINUED | OP_SOURCE_EXTENSION | OP_NAME
            | OP_MEMBER_NAME | OP_MODULE_PROCESSED => 7,
            op if is_annotation_opcode(op) => 8,
            OP_FUNCTION => 10,
            _ => 9,
        }
    };

    let first_fn = insts
        .iter()
        .position(|i| i.opcode == OP_FUNCTION)
        .unwrap_or(insts.len());

    let mut max_sec = 0u8;
    let mut defined_ids: HashSet<u32> = HashSet::new();
    let mut global_var_storage: HashMap<u32, u32> = HashMap::new();
    let mut entry_ifaces: Vec<u32> = Vec::new();
    let mut name_targets: Vec<u32> = Vec::new();
    let mut dec_targets: Vec<u32> = Vec::new();
    let mut locs: HashMap<u32, u32> = HashMap::new();
    let mut extra_decs: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut types: HashSet<u32> = HashSet::new();

    for &inst in &insts[..first_fn] {
        let ops = inst.operands(words);
        if !matches!(inst.opcode, OP_LINE | OP_NO_LINE | OP_NOP) {
            let sec = section_of(inst.opcode);
            assert!(
                sec >= max_sec,
                "SPIR-V section order violation: opcode {} (sec {}) after sec {}",
                inst.opcode,
                sec,
                max_sec
            );
            max_sec = sec;
        }
        match inst.opcode {
            OP_ENTRY_POINT => {
                let nw = spirv_string_word_len(&ops[2..]).expect("entry name");
                entry_ifaces.extend_from_slice(&ops[2 + nw..]);
            }
            OP_NAME => name_targets.push(ops[0]),
            OP_DECORATE => {
                dec_targets.push(ops[0]);
                if ops[1] == DECORATION_LOCATION {
                    assert!(
                        locs.insert(ops[0], ops[2]).is_none(),
                        "duplicate Location on var {}",
                        ops[0]
                    );
                } else if ops[1] != DECORATION_BUILT_IN {
                    extra_decs.entry(ops[0]).or_default().push(ops[1]);
                }
            }
            OP_EXT_INST_IMPORT
            | OP_STRING
            | OP_DECORATION_GROUP
            | OP_TYPE_VOID
            | OP_TYPE_BOOL
            | OP_TYPE_INT
            | OP_TYPE_FLOAT
            | OP_TYPE_VECTOR
            | OP_TYPE_MATRIX
            | OP_TYPE_IMAGE
            | OP_TYPE_SAMPLER
            | OP_TYPE_SAMPLED_IMAGE
            | OP_TYPE_ARRAY
            | OP_TYPE_RUNTIME_ARRAY
            | OP_TYPE_STRUCT
            | OP_TYPE_POINTER
            | OP_TYPE_FUNCTION => {
                let id = ops[0];
                assert!(id > 0 && id < bound, "id {} >= bound {}", id, bound);
                defined_ids.insert(id);
                if inst.opcode >= OP_TYPE_VOID && inst.opcode <= OP_TYPE_FUNCTION {
                    types.insert(id);
                }
            }
            OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT
            | OP_CONSTANT_COMPOSITE
            | OP_CONSTANT_SAMPLER
            | OP_CONSTANT_NULL
            | OP_SPEC_CONSTANT_TRUE
            | OP_SPEC_CONSTANT_FALSE
            | OP_SPEC_CONSTANT
            | OP_SPEC_CONSTANT_COMPOSITE
            | OP_SPEC_CONSTANT_OP
            | OP_UNDEF => {
                let id = ops[1];
                assert!(id > 0 && id < bound, "id {} >= bound {}", id, bound);
                defined_ids.insert(id);
            }
            OP_VARIABLE => {
                let id = ops[1];
                assert!(id > 0 && id < bound, "id {} >= bound {}", id, bound);
                defined_ids.insert(id);
                global_var_storage.insert(id, ops[2]);
            }
            _ => {}
        }
    }

    for &inst in &insts[first_fn..] {
        let ops = inst.operands(words);
        match inst.opcode {
            OP_LABEL => {
                let id = ops[0];
                assert!(id > 0 && id < bound, "label id {} >= bound {}", id, bound);
                defined_ids.insert(id);
            }
            OP_FUNCTION
            | OP_FUNCTION_PARAMETER
            | OP_VARIABLE
            | OP_LOAD
            | OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_COMPOSITE_INSERT
            | OP_VECTOR_SHUFFLE
            | OP_COPY_OBJECT
            | OP_BITCAST
            | OP_FUNCTION_CALL
            | OP_EXT_INST
            | OP_PHI => {
                let id = ops[1];
                assert!(id > 0 && id < bound, "id {} >= bound {}", id, bound);
                defined_ids.insert(id);
            }
            _ => {
                if ops.len() >= 2 && types.contains(&ops[0]) {
                    let id = ops[1];
                    assert!(id > 0 && id < bound, "id {} >= bound {}", id, bound);
                    defined_ids.insert(id);
                }
            }
        }
    }

    for id in name_targets {
        assert!(
            defined_ids.contains(&id),
            "dangling OpName for undefined ID {}",
            id
        );
    }
    for id in dec_targets {
        assert!(
            defined_ids.contains(&id),
            "dangling OpDecorate for undefined ID {}",
            id
        );
    }
    let mut seen_iface = HashSet::new();
    let mut result: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for id in entry_ifaces {
        assert!(
            global_var_storage.contains_key(&id),
            "OpEntryPoint interface ID {} is not a global OpVariable",
            id
        );
        assert!(seen_iface.insert(id), "duplicate interface ID {}", id);
        if global_var_storage[&id] == storage_class
            && let Some(&loc) = locs.get(&id)
        {
            let mut decs = extra_decs.get(&id).cloned().unwrap_or_default();
            decs.sort();
            assert!(
                result.insert(loc, decs).is_none(),
                "duplicate interface Location {}",
                loc
            );
        }
    }

    validate_with_spirv_val_if_present(words);
    result
}

#[derive(Clone, Debug)]
struct MsLocSpec {
    loc: u32,
    /// 4-bit enabled write mask.
    write_mask: u8,
    /// Use scalar `OpAccessChain(var, slot, comp)` stores instead of `OpCompositeConstruct` vec4.
    scalar_stores: bool,
    /// Extra decorations on the MS output variable.
    decorations: Vec<u32>,
}

struct SyntheticMeshSpec {
    output_vertices: u32,
    output_primitives: u32,
    clip_distance_len: u32,
    locs: Vec<MsLocSpec>,
    use_bitcast_zero_fill: bool,
    add_copy_memory: bool,
    add_dynamic_comp_index: bool,
    add_ptr_fn_arg: bool,
    add_per_primitive_loc: bool,
    add_component_dec: bool,
    use_uvec4_loc0: bool,
    use_half_loc0: bool,
    use_array_loc0: bool,
    use_group_decorate: bool,
}

impl Default for SyntheticMeshSpec {
    fn default() -> Self {
        Self {
            output_vertices: 128,
            output_primitives: 128,
            clip_distance_len: 0,
            locs: Vec::new(),
            use_bitcast_zero_fill: true,
            add_copy_memory: false,
            add_dynamic_comp_index: false,
            add_ptr_fn_arg: false,
            add_per_primitive_loc: false,
            add_component_dec: false,
            use_uvec4_loc0: false,
            use_half_loc0: false,
            use_array_loc0: false,
            use_group_decorate: false,
        }
    }
}

fn build_synthetic_mesh(spec: &SyntheticMeshSpec) -> Vec<u32> {
    let mut next_id = 1u32;
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };

    let void_ty = alloc();
    let main_fn_ty = alloc();
    let main_fn = alloc();
    let u32_ty = alloc();
    let f32_ty = alloc();
    let bool_ty = alloc();
    let uvec3_ty = alloc();
    let v4f32_ty = alloc();
    // The first Location's element type where it is not `vec4<f32>`; it then has no store.
    let other_loc0 = spec.use_uvec4_loc0 || spec.use_half_loc0 || spec.use_array_loc0;
    let f16_ty = spec.use_half_loc0.then(&mut alloc);
    let other_ty = other_loc0.then(&mut alloc);

    let c_u32_0 = alloc();
    let c_u32_1 = alloc();
    let c_u32_2 = alloc();
    let c_u32_3 = alloc();
    let c_max_v = alloc();
    let c_max_p = alloc();
    let c_clip_len = (spec.clip_distance_len > 0).then(&mut alloc);
    let c_f32_0 = (!spec.use_bitcast_zero_fill).then(&mut alloc);
    let c_f32_1 = alloc();
    let c_true = alloc();

    let clip_arr_ty = (spec.clip_distance_len > 0).then(&mut alloc);
    let pos_block_ty = alloc();
    let pos_arr_ty = alloc();
    let param_arr_ty = alloc();
    let other_arr_ty = other_loc0.then(&mut alloc);
    let idx_arr_ty = alloc();

    let ptr_out_pos = alloc();
    let ptr_out_param = alloc();
    let ptr_out_other = other_loc0.then(&mut alloc);
    let ptr_out_idx = alloc();
    let ptr_out_v4f32 = alloc();
    let ptr_out_f32 = alloc();

    let pos_var = alloc();
    let idx_var = alloc();
    let mut loc_vars = Vec::new();
    for _ in &spec.locs {
        loc_vars.push(alloc());
    }
    let copy_src_var = spec.add_copy_memory.then(&mut alloc);
    let dec_group = spec.use_group_decorate.then(&mut alloc);

    // Helper function `(allowed, slot, x, y, z, w)` matching `gfx10-spv` `decls.rs`.
    let store_helper_ty = alloc();
    let mut helper_fns = Vec::new();
    for _ in &spec.locs {
        helper_fns.push(alloc());
    }

    let ptr_helper_ty = spec.add_ptr_fn_arg.then(&mut alloc);
    let ptr_helper_fn = spec.add_ptr_fn_arg.then(&mut alloc);

    // Emit header + sections.
    let mut out = vec![SPIRV_MAGIC, 0x0001_0600, 0, 0, 0];
    push_inst(&mut out, OP_CAPABILITY, &[CAPABILITY_SHADER]);
    push_inst(&mut out, OP_CAPABILITY, &[CAPABILITY_MESH_SHADING_EXT]);
    if spec.clip_distance_len > 0 {
        push_inst(&mut out, OP_CAPABILITY, &[CAPABILITY_CLIP_DISTANCE]);
    }
    if spec.use_half_loc0 {
        push_inst(&mut out, OP_CAPABILITY, &[CAPABILITY_FLOAT16]);
        push_inst(
            &mut out,
            OP_CAPABILITY,
            &[CAPABILITY_STORAGE_INPUT_OUTPUT_16],
        );
        push_extension(&mut out, "SPV_KHR_16bit_storage");
    }
    push_extension(&mut out, "SPV_EXT_mesh_shader");
    push_inst(&mut out, OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450

    let mut iface = vec![pos_var, idx_var];
    iface.extend_from_slice(&loc_vars);
    if let Some(cv) = copy_src_var {
        iface.push(cv);
    }
    push_entry_point(&mut out, EXEC_MODEL_MESH_EXT, main_fn, "main", &iface);

    push_inst(
        &mut out,
        OP_EXECUTION_MODE,
        &[main_fn, EXECUTION_MODE_LOCAL_SIZE, 32, 1, 1],
    );
    push_inst(
        &mut out,
        OP_EXECUTION_MODE,
        &[
            main_fn,
            EXECUTION_MODE_OUTPUT_VERTICES,
            spec.output_vertices,
        ],
    );
    push_inst(
        &mut out,
        OP_EXECUTION_MODE,
        &[
            main_fn,
            EXECUTION_MODE_OUTPUT_PRIMITIVES_EXT,
            spec.output_primitives,
        ],
    );
    push_inst(
        &mut out,
        OP_EXECUTION_MODE,
        &[main_fn, EXECUTION_MODE_OUTPUT_TRIANGLES_EXT],
    );

    // Debug names on candidate variables to verify `OpName` cleanup!
    for (i, &var) in loc_vars.iter().enumerate() {
        push_name(&mut out, var, &format!("out_param_{i}"));
    }

    // Annotations.
    push_inst(&mut out, OP_DECORATE, &[pos_block_ty, DECORATION_BLOCK]);
    push_inst(
        &mut out,
        OP_MEMBER_DECORATE,
        &[pos_block_ty, 0, DECORATION_BUILT_IN, BUILTIN_POSITION],
    );
    if spec.clip_distance_len > 0 {
        push_inst(
            &mut out,
            OP_MEMBER_DECORATE,
            &[pos_block_ty, 1, DECORATION_BUILT_IN, BUILTIN_CLIP_DISTANCE],
        );
    }
    push_inst(
        &mut out,
        OP_DECORATE,
        &[
            idx_var,
            DECORATION_BUILT_IN,
            BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT,
        ],
    );
    for (i, (loc_spec, &var)) in spec.locs.iter().zip(&loc_vars).enumerate() {
        if i == 0
            && let Some(dg) = dec_group
        {
            push_inst(
                &mut out,
                OP_DECORATE,
                &[dg, DECORATION_LOCATION, loc_spec.loc],
            );
            push_inst(&mut out, OP_DECORATION_GROUP, &[dg]);
            push_inst(&mut out, OP_GROUP_DECORATE, &[dg, var]);
        } else {
            push_inst(
                &mut out,
                OP_DECORATE,
                &[var, DECORATION_LOCATION, loc_spec.loc],
            );
        }
        for &dec in &loc_spec.decorations {
            push_inst(&mut out, OP_DECORATE, &[var, dec]);
        }
        if i == 0 && spec.add_per_primitive_loc {
            push_inst(&mut out, OP_DECORATE, &[var, DECORATION_PER_PRIMITIVE_EXT]);
        }
        if i == 0 && spec.add_component_dec {
            push_inst(&mut out, OP_DECORATE, &[var, DECORATION_COMPONENT, 0]);
        }
    }
    if let Some(cv) = copy_src_var {
        push_inst(&mut out, OP_DECORATE, &[cv, DECORATION_LOCATION, 31]);
    }

    // Types, constants, globals.
    push_inst(&mut out, OP_TYPE_VOID, &[void_ty]);
    push_inst(&mut out, OP_TYPE_FUNCTION, &[main_fn_ty, void_ty]);
    push_inst(&mut out, OP_TYPE_INT, &[u32_ty, 32, 0]);
    push_inst(&mut out, OP_TYPE_FLOAT, &[f32_ty, 32]);
    push_inst(&mut out, OP_TYPE_BOOL, &[bool_ty]);
    push_inst(&mut out, OP_TYPE_VECTOR, &[uvec3_ty, u32_ty, 3]);
    push_inst(&mut out, OP_TYPE_VECTOR, &[v4f32_ty, f32_ty, 4]);
    if let Some(f16_ty) = f16_ty {
        push_inst(&mut out, OP_TYPE_FLOAT, &[f16_ty, 16]);
    }
    if let Some(ty) = other_ty {
        if let Some(f16_ty) = f16_ty {
            push_inst(&mut out, OP_TYPE_VECTOR, &[ty, f16_ty, 4]);
        } else if spec.use_uvec4_loc0 {
            push_inst(&mut out, OP_TYPE_VECTOR, &[ty, u32_ty, 4]);
        }
    }

    push_inst(&mut out, OP_CONSTANT, &[u32_ty, c_u32_0, 0]);
    push_inst(&mut out, OP_CONSTANT, &[u32_ty, c_u32_1, 1]);
    push_inst(&mut out, OP_CONSTANT, &[u32_ty, c_u32_2, 2]);
    push_inst(&mut out, OP_CONSTANT, &[u32_ty, c_u32_3, 3]);
    push_inst(
        &mut out,
        OP_CONSTANT,
        &[u32_ty, c_max_v, spec.output_vertices],
    );
    push_inst(
        &mut out,
        OP_CONSTANT,
        &[u32_ty, c_max_p, spec.output_primitives],
    );
    if let Some(cl) = c_clip_len {
        push_inst(&mut out, OP_CONSTANT, &[u32_ty, cl, spec.clip_distance_len]);
    }
    if let Some(f0) = c_f32_0 {
        push_inst(&mut out, OP_CONSTANT, &[f32_ty, f0, 0]);
    }
    push_inst(&mut out, OP_CONSTANT, &[f32_ty, c_f32_1, 1.0f32.to_bits()]);
    push_inst(&mut out, OP_CONSTANT_TRUE, &[bool_ty, c_true]);
    if let Some(ty) = other_ty
        && spec.use_array_loc0
    {
        push_inst(&mut out, OP_TYPE_ARRAY, &[ty, v4f32_ty, c_u32_2]);
    }

    if let (Some(cat), Some(cl)) = (clip_arr_ty, c_clip_len) {
        push_inst(&mut out, OP_TYPE_ARRAY, &[cat, f32_ty, cl]);
        push_inst(&mut out, OP_TYPE_STRUCT, &[pos_block_ty, v4f32_ty, cat]);
    } else {
        push_inst(&mut out, OP_TYPE_STRUCT, &[pos_block_ty, v4f32_ty]);
    }
    push_inst(
        &mut out,
        OP_TYPE_ARRAY,
        &[pos_arr_ty, pos_block_ty, c_max_v],
    );
    push_inst(&mut out, OP_TYPE_ARRAY, &[param_arr_ty, v4f32_ty, c_max_v]);
    if let (Some(arr), Some(ty)) = (other_arr_ty, other_ty) {
        push_inst(&mut out, OP_TYPE_ARRAY, &[arr, ty, c_max_v]);
    }
    push_inst(&mut out, OP_TYPE_ARRAY, &[idx_arr_ty, uvec3_ty, c_max_p]);

    push_inst(
        &mut out,
        OP_TYPE_POINTER,
        &[ptr_out_pos, STORAGE_CLASS_OUTPUT, pos_arr_ty],
    );
    push_inst(
        &mut out,
        OP_TYPE_POINTER,
        &[ptr_out_param, STORAGE_CLASS_OUTPUT, param_arr_ty],
    );
    if let (Some(ptr), Some(arr)) = (ptr_out_other, other_arr_ty) {
        push_inst(&mut out, OP_TYPE_POINTER, &[ptr, STORAGE_CLASS_OUTPUT, arr]);
    }
    push_inst(
        &mut out,
        OP_TYPE_POINTER,
        &[ptr_out_idx, STORAGE_CLASS_OUTPUT, idx_arr_ty],
    );
    push_inst(
        &mut out,
        OP_TYPE_POINTER,
        &[ptr_out_v4f32, STORAGE_CLASS_OUTPUT, v4f32_ty],
    );
    push_inst(
        &mut out,
        OP_TYPE_POINTER,
        &[ptr_out_f32, STORAGE_CLASS_OUTPUT, f32_ty],
    );

    push_inst(
        &mut out,
        OP_VARIABLE,
        &[ptr_out_pos, pos_var, STORAGE_CLASS_OUTPUT],
    );
    push_inst(
        &mut out,
        OP_VARIABLE,
        &[ptr_out_idx, idx_var, STORAGE_CLASS_OUTPUT],
    );
    for (i, &var) in loc_vars.iter().enumerate() {
        let pty = if i == 0 {
            ptr_out_other.unwrap_or(ptr_out_param)
        } else {
            ptr_out_param
        };
        push_inst(&mut out, OP_VARIABLE, &[pty, var, STORAGE_CLASS_OUTPUT]);
    }
    if let Some(cv) = copy_src_var {
        push_inst(
            &mut out,
            OP_VARIABLE,
            &[ptr_out_param, cv, STORAGE_CLASS_OUTPUT],
        );
    }

    push_inst(
        &mut out,
        OP_TYPE_FUNCTION,
        &[
            store_helper_ty,
            void_ty,
            bool_ty,
            u32_ty,
            f32_ty,
            f32_ty,
            f32_ty,
            f32_ty,
        ],
    );
    if let Some(pht) = ptr_helper_ty {
        push_inst(&mut out, OP_TYPE_FUNCTION, &[pht, void_ty, ptr_out_param]);
    }

    let u32_consts = [c_u32_0, c_u32_1, c_u32_2, c_u32_3];

    // Emit store helpers matching `gfx10-spv`'s `mesh/decls.rs` idiom.
    for (i, (loc_spec, (&var, &fn_id))) in spec
        .locs
        .iter()
        .zip(loc_vars.iter().zip(&helper_fns))
        .enumerate()
    {
        if i == 0 && other_loc0 {
            continue;
        }
        push_inst(&mut out, OP_FUNCTION, &[void_ty, fn_id, 2, store_helper_ty]);
        let allowed = alloc();
        let slot = alloc();
        let v0 = alloc();
        let v1 = alloc();
        let v2 = alloc();
        let v3 = alloc();
        let vals = [v0, v1, v2, v3];
        push_inst(&mut out, OP_FUNCTION_PARAMETER, &[bool_ty, allowed]);
        push_inst(&mut out, OP_FUNCTION_PARAMETER, &[u32_ty, slot]);
        for v in vals {
            push_inst(&mut out, OP_FUNCTION_PARAMETER, &[f32_ty, v]);
        }
        let entry = alloc();
        let store_blk = alloc();
        let merge = alloc();
        push_inst(&mut out, OP_LABEL, &[entry]);
        push_inst(&mut out, OP_SELECTION_MERGE, &[merge, 0]);
        push_inst(
            &mut out,
            OP_BRANCH_CONDITIONAL,
            &[allowed, store_blk, merge],
        );
        push_inst(&mut out, OP_LABEL, &[store_blk]);
        if i == 0 && spec.add_dynamic_comp_index {
            let ptr = alloc();
            push_inst(
                &mut out,
                OP_ACCESS_CHAIN,
                &[ptr_out_f32, ptr, var, slot, slot],
            );
            push_inst(&mut out, OP_STORE, &[ptr, v0]);
        } else if loc_spec.scalar_stores {
            for lane in 0..4usize {
                if (loc_spec.write_mask >> lane) & 1 != 0 {
                    let ptr = alloc();
                    push_inst(
                        &mut out,
                        OP_ACCESS_CHAIN,
                        &[ptr_out_f32, ptr, var, slot, u32_consts[lane]],
                    );
                    push_inst(&mut out, OP_STORE, &[ptr, vals[lane]]);
                }
            }
        } else if loc_spec.write_mask != 0 {
            let fill = if loc_spec.write_mask == 0xF {
                c_u32_0
            } else if let Some(f0) = c_f32_0 {
                f0
            } else {
                let z = alloc();
                push_inst(&mut out, OP_BITCAST, &[f32_ty, z, c_u32_0]);
                z
            };
            let parts: [u32; 4] = std::array::from_fn(|lane| {
                if (loc_spec.write_mask >> lane) & 1 != 0 {
                    vals[lane]
                } else {
                    fill
                }
            });
            let vec_id = alloc();
            push_inst(
                &mut out,
                OP_COMPOSITE_CONSTRUCT,
                &[v4f32_ty, vec_id, parts[0], parts[1], parts[2], parts[3]],
            );
            let ptr = alloc();
            push_inst(&mut out, OP_ACCESS_CHAIN, &[ptr_out_v4f32, ptr, var, slot]);
            push_inst(&mut out, OP_STORE, &[ptr, vec_id]);
        }
        push_inst(&mut out, OP_BRANCH, &[merge]);
        push_inst(&mut out, OP_LABEL, &[merge]);
        push_inst(&mut out, OP_RETURN, &[]);
        push_inst(&mut out, OP_FUNCTION_END, &[]);
    }

    if let (Some(pht), Some(phf)) = (ptr_helper_ty, ptr_helper_fn) {
        push_inst(&mut out, OP_FUNCTION, &[void_ty, phf, 0, pht]);
        let p = alloc();
        push_inst(&mut out, OP_FUNCTION_PARAMETER, &[ptr_out_param, p]);
        let lbl = alloc();
        push_inst(&mut out, OP_LABEL, &[lbl]);
        push_inst(&mut out, OP_RETURN, &[]);
        push_inst(&mut out, OP_FUNCTION_END, &[]);
    }

    // Main entry function.
    push_inst(&mut out, OP_FUNCTION, &[void_ty, main_fn, 0, main_fn_ty]);
    let main_lbl = alloc();
    push_inst(&mut out, OP_LABEL, &[main_lbl]);
    push_inst(&mut out, OP_SET_MESH_OUTPUTS_EXT, &[c_u32_3, c_u32_1]);
    for (i, &fn_id) in helper_fns.iter().enumerate() {
        if i == 0 && other_loc0 {
            continue;
        }
        let call_res = alloc();
        push_inst(
            &mut out,
            OP_FUNCTION_CALL,
            &[
                void_ty, call_res, fn_id, c_true, c_u32_0, c_f32_1, c_f32_1, c_f32_1, c_f32_1,
            ],
        );
    }
    if let (Some(cv), Some(&v0)) = (copy_src_var, loc_vars.first()) {
        let p_dst = alloc();
        let p_src = alloc();
        push_inst(
            &mut out,
            OP_ACCESS_CHAIN,
            &[ptr_out_v4f32, p_dst, v0, c_u32_0],
        );
        push_inst(
            &mut out,
            OP_ACCESS_CHAIN,
            &[ptr_out_v4f32, p_src, cv, c_u32_0],
        );
        push_inst(&mut out, OP_COPY_MEMORY, &[p_dst, p_src]);
    }
    if let (Some(phf), Some(&v0)) = (ptr_helper_fn, loc_vars.first()) {
        let call_res = alloc();
        push_inst(&mut out, OP_FUNCTION_CALL, &[void_ty, call_res, phf, v0]);
    }
    push_inst(&mut out, OP_RETURN, &[]);
    push_inst(&mut out, OP_FUNCTION_END, &[]);

    out[3] = next_id;
    out
}

#[derive(Clone, Debug)]
enum PsReadKind {
    Extract(u8),
    Shuffle(u32, u32),
    ScalarAc(u8),
    WholeVec,
    Unused,
    /// A `PerVertexKHR` input; the mask selects the components read from each of the 3 vertices.
    PerVertex(u8),
}

#[derive(Clone, Debug)]
struct PsLocSpec {
    loc: u32,
    read: PsReadKind,
    decorations: Vec<u32>,
}

struct SyntheticFragSpec {
    locs: Vec<PsLocSpec>,
    add_barycentric: bool,
    add_array_input: bool,
    add_component_dec: bool,
    add_copy_memory: bool,
    add_dynamic_comp_index: bool,
    add_ptr_fn_arg: bool,
    use_f32_loc0: bool,
    use_half_loc0: bool,
    use_int_loc0: bool,
    /// Per-vertex inputs hold two `vec4`s, so each spans two Locations.
    spanning_per_vertex: bool,
}

impl Default for SyntheticFragSpec {
    fn default() -> Self {
        Self {
            locs: Vec::new(),
            add_barycentric: false,
            add_array_input: false,
            add_component_dec: false,
            add_copy_memory: false,
            add_dynamic_comp_index: false,
            add_ptr_fn_arg: false,
            use_f32_loc0: false,
            use_half_loc0: false,
            use_int_loc0: false,
            spanning_per_vertex: false,
        }
    }
}

fn build_synthetic_frag(spec: &SyntheticFragSpec) -> Vec<u32> {
    let mut next_id = 1u32;
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };

    let void_ty = alloc();
    let main_fn_ty = alloc();
    let main_fn = alloc();
    let u32_ty = alloc();
    let f32_ty = alloc();
    let v4f32_ty = alloc();
    let v3f32_ty = spec.add_barycentric.then(&mut alloc);
    let c_u32_0 = alloc();
    let c_u32_1 = alloc();
    let c_u32_2 = alloc();
    let c_u32_3 = alloc();
    let c_f32_1 = alloc();

    let per_vertex = |s: &PsLocSpec| matches!(s.read, PsReadKind::PerVertex(_));
    let any_per_vertex = spec.locs.iter().any(per_vertex);
    let other_loc0 = spec.use_half_loc0 || spec.use_int_loc0;
    let f16_ty = spec.use_half_loc0.then(&mut alloc);
    let other_ty = other_loc0.then(&mut alloc);
    let ptr_in_other = other_loc0.then(&mut alloc);
    let span2_ty = spec.spanning_per_vertex.then(&mut alloc);
    let arr3_span_ty = spec.spanning_per_vertex.then(&mut alloc);
    let ptr_in_span = spec.spanning_per_vertex.then(&mut alloc);

    let arr3_v4_ty = (spec.add_array_input || any_per_vertex).then(&mut alloc);
    let ptr_in_v4 = alloc();
    let ptr_in_f32 = alloc();
    let ptr_in_arr3 = (spec.add_array_input || any_per_vertex).then(&mut alloc);
    let ptr_in_v3 = spec.add_barycentric.then(&mut alloc);
    let ptr_out_v4 = alloc();
    let ptr_fn_v4 = spec.add_copy_memory.then(&mut alloc);

    let out_rt0 = alloc();
    let bary_var = spec.add_barycentric.then(&mut alloc);
    let mut in_vars = Vec::new();
    for _ in &spec.locs {
        in_vars.push(alloc());
    }

    let ptr_helper_ty = spec.add_ptr_fn_arg.then(&mut alloc);
    let ptr_helper_fn = spec.add_ptr_fn_arg.then(&mut alloc);

    let mut out = vec![SPIRV_MAGIC, 0x0001_0600, 0, 0, 0];
    push_inst(&mut out, OP_CAPABILITY, &[CAPABILITY_SHADER]);
    let barycentric = spec.add_barycentric || any_per_vertex;
    if barycentric {
        push_inst(
            &mut out,
            OP_CAPABILITY,
            &[CAPABILITY_FRAGMENT_BARYCENTRIC_KHR],
        );
    }
    if spec
        .locs
        .iter()
        .any(|s| s.decorations.contains(&DECORATION_SAMPLE))
    {
        push_inst(&mut out, OP_CAPABILITY, &[CAPABILITY_SAMPLE_RATE_SHADING]);
    }
    if spec.use_half_loc0 {
        push_inst(&mut out, OP_CAPABILITY, &[CAPABILITY_FLOAT16]);
        push_inst(
            &mut out,
            OP_CAPABILITY,
            &[CAPABILITY_STORAGE_INPUT_OUTPUT_16],
        );
        push_extension(&mut out, "SPV_KHR_16bit_storage");
    }
    if barycentric {
        push_extension(&mut out, "SPV_KHR_fragment_shader_barycentric");
    }
    push_inst(&mut out, OP_MEMORY_MODEL, &[0, 1]);

    let mut iface = vec![out_rt0];
    if let Some(bv) = bary_var {
        iface.push(bv);
    }
    iface.extend_from_slice(&in_vars);
    push_entry_point(&mut out, EXEC_MODEL_FRAGMENT, main_fn, "main", &iface);
    push_inst(
        &mut out,
        OP_EXECUTION_MODE,
        &[main_fn, EXECUTION_MODE_ORIGIN_UPPER_LEFT],
    );

    for (i, &var) in in_vars.iter().enumerate() {
        push_name(&mut out, var, &format!("in_param_{i}"));
    }

    push_inst(&mut out, OP_DECORATE, &[out_rt0, DECORATION_LOCATION, 0]);
    if let Some(bv) = bary_var {
        push_inst(
            &mut out,
            OP_DECORATE,
            &[bv, DECORATION_BUILT_IN, BUILTIN_BARY_COORD_KHR],
        );
    }
    for (i, (loc_spec, &var)) in spec.locs.iter().zip(&in_vars).enumerate() {
        push_inst(
            &mut out,
            OP_DECORATE,
            &[var, DECORATION_LOCATION, loc_spec.loc],
        );
        for &dec in &loc_spec.decorations {
            push_inst(&mut out, OP_DECORATE, &[var, dec]);
        }
        if per_vertex(loc_spec) {
            push_inst(&mut out, OP_DECORATE, &[var, DECORATION_PER_VERTEX_KHR]);
        }
        if i == 0 && spec.use_int_loc0 {
            push_inst(&mut out, OP_DECORATE, &[var, DECORATION_FLAT]);
        }
        if i == 0 && spec.add_component_dec {
            push_inst(&mut out, OP_DECORATE, &[var, DECORATION_COMPONENT, 0]);
        }
    }

    push_inst(&mut out, OP_TYPE_VOID, &[void_ty]);
    push_inst(&mut out, OP_TYPE_FUNCTION, &[main_fn_ty, void_ty]);
    push_inst(&mut out, OP_TYPE_INT, &[u32_ty, 32, 0]);
    push_inst(&mut out, OP_TYPE_FLOAT, &[f32_ty, 32]);
    push_inst(&mut out, OP_TYPE_VECTOR, &[v4f32_ty, f32_ty, 4]);
    if let Some(v3) = v3f32_ty {
        push_inst(&mut out, OP_TYPE_VECTOR, &[v3, f32_ty, 3]);
    }
    push_inst(&mut out, OP_CONSTANT, &[u32_ty, c_u32_0, 0]);
    push_inst(&mut out, OP_CONSTANT, &[u32_ty, c_u32_1, 1]);
    push_inst(&mut out, OP_CONSTANT, &[u32_ty, c_u32_2, 2]);
    push_inst(&mut out, OP_CONSTANT, &[u32_ty, c_u32_3, 3]);
    push_inst(&mut out, OP_CONSTANT, &[f32_ty, c_f32_1, 1.0f32.to_bits()]);
    if let Some(a3) = arr3_v4_ty {
        push_inst(&mut out, OP_TYPE_ARRAY, &[a3, v4f32_ty, c_u32_3]);
    }
    if let (Some(span), Some(a3), Some(ptr)) = (span2_ty, arr3_span_ty, ptr_in_span) {
        push_inst(&mut out, OP_TYPE_ARRAY, &[span, v4f32_ty, c_u32_2]);
        push_inst(&mut out, OP_TYPE_ARRAY, &[a3, span, c_u32_3]);
        push_inst(&mut out, OP_TYPE_POINTER, &[ptr, STORAGE_CLASS_INPUT, a3]);
    }
    if let Some(f16_ty) = f16_ty {
        push_inst(&mut out, OP_TYPE_FLOAT, &[f16_ty, 16]);
    }
    if let (Some(ty), Some(ptr)) = (other_ty, ptr_in_other) {
        push_inst(&mut out, OP_TYPE_VECTOR, &[ty, f16_ty.unwrap_or(u32_ty), 4]);
        push_inst(&mut out, OP_TYPE_POINTER, &[ptr, STORAGE_CLASS_INPUT, ty]);
    }

    push_inst(
        &mut out,
        OP_TYPE_POINTER,
        &[ptr_in_v4, STORAGE_CLASS_INPUT, v4f32_ty],
    );
    push_inst(
        &mut out,
        OP_TYPE_POINTER,
        &[ptr_in_f32, STORAGE_CLASS_INPUT, f32_ty],
    );
    if let (Some(pa3), Some(a3)) = (ptr_in_arr3, arr3_v4_ty) {
        push_inst(&mut out, OP_TYPE_POINTER, &[pa3, STORAGE_CLASS_INPUT, a3]);
    }
    if let (Some(pv3), Some(v3)) = (ptr_in_v3, v3f32_ty) {
        push_inst(&mut out, OP_TYPE_POINTER, &[pv3, STORAGE_CLASS_INPUT, v3]);
    }
    push_inst(
        &mut out,
        OP_TYPE_POINTER,
        &[ptr_out_v4, STORAGE_CLASS_OUTPUT, v4f32_ty],
    );
    if let Some(pf) = ptr_fn_v4 {
        push_inst(&mut out, OP_TYPE_POINTER, &[pf, 7, v4f32_ty]);
    }

    push_inst(
        &mut out,
        OP_VARIABLE,
        &[ptr_out_v4, out_rt0, STORAGE_CLASS_OUTPUT],
    );
    if let (Some(pv3), Some(bv)) = (ptr_in_v3, bary_var) {
        push_inst(&mut out, OP_VARIABLE, &[pv3, bv, STORAGE_CLASS_INPUT]);
    }
    for (i, &var) in in_vars.iter().enumerate() {
        let pty = if per_vertex(&spec.locs[i]) {
            ptr_in_span.or(ptr_in_arr3).unwrap()
        } else if i == 0 && spec.add_array_input {
            ptr_in_arr3.unwrap()
        } else if i == 0 && other_loc0 {
            ptr_in_other.unwrap()
        } else if i == 0 && spec.use_f32_loc0 {
            ptr_in_f32
        } else {
            ptr_in_v4
        };
        push_inst(&mut out, OP_VARIABLE, &[pty, var, STORAGE_CLASS_INPUT]);
    }

    if let Some(pht) = ptr_helper_ty {
        push_inst(&mut out, OP_TYPE_FUNCTION, &[pht, void_ty, ptr_in_v4]);
    }
    if let (Some(pht), Some(phf)) = (ptr_helper_ty, ptr_helper_fn) {
        push_inst(&mut out, OP_FUNCTION, &[void_ty, phf, 0, pht]);
        let p = alloc();
        push_inst(&mut out, OP_FUNCTION_PARAMETER, &[ptr_in_v4, p]);
        let lbl = alloc();
        push_inst(&mut out, OP_LABEL, &[lbl]);
        push_inst(&mut out, OP_RETURN, &[]);
        push_inst(&mut out, OP_FUNCTION_END, &[]);
    }

    let u32_consts = [c_u32_0, c_u32_1, c_u32_2, c_u32_3];

    push_inst(&mut out, OP_FUNCTION, &[void_ty, main_fn, 0, main_fn_ty]);
    let lbl = alloc();
    push_inst(&mut out, OP_LABEL, &[lbl]);
    let local_copy = ptr_fn_v4.map(|pf| {
        let id = alloc();
        push_inst(&mut out, OP_VARIABLE, &[pf, id, 7]);
        id
    });
    let mut acc = c_f32_1;
    for (i, (loc_spec, &var)) in spec.locs.iter().zip(&in_vars).enumerate() {
        if i == 0 && (spec.add_array_input || spec.use_f32_loc0 || other_loc0) {
            continue;
        }
        if i == 0 && spec.add_dynamic_comp_index {
            let dyn_idx = alloc();
            push_inst(&mut out, OP_COPY_OBJECT, &[u32_ty, dyn_idx, c_u32_0]);
            let ac = alloc();
            push_inst(&mut out, OP_ACCESS_CHAIN, &[ptr_in_f32, ac, var, dyn_idx]);
            let v = alloc();
            push_inst(&mut out, OP_LOAD, &[f32_ty, v, ac]);
            let sum = alloc();
            push_inst(&mut out, OP_F_ADD, &[f32_ty, sum, acc, v]);
            acc = sum;
            continue;
        }
        match loc_spec.read {
            PsReadKind::Extract(mask) => {
                let loaded = alloc();
                push_inst(&mut out, OP_LOAD, &[v4f32_ty, loaded, var]);
                for lane in 0..4u32 {
                    if (mask >> lane) & 1 != 0 {
                        let c = alloc();
                        push_inst(&mut out, OP_COMPOSITE_EXTRACT, &[f32_ty, c, loaded, lane]);
                        let sum = alloc();
                        push_inst(&mut out, OP_F_ADD, &[f32_ty, sum, acc, c]);
                        acc = sum;
                    }
                }
            }
            PsReadKind::Shuffle(c0, c1) => {
                let loaded = alloc();
                push_inst(&mut out, OP_LOAD, &[v4f32_ty, loaded, var]);
                let shuf = alloc();
                push_inst(
                    &mut out,
                    OP_VECTOR_SHUFFLE,
                    &[v4f32_ty, shuf, loaded, loaded, c0, c1, c0, c1],
                );
                let e = alloc();
                push_inst(&mut out, OP_COMPOSITE_EXTRACT, &[f32_ty, e, shuf, 0]);
                let sum = alloc();
                push_inst(&mut out, OP_F_ADD, &[f32_ty, sum, acc, e]);
                acc = sum;
            }
            PsReadKind::ScalarAc(mask) => {
                for lane in 0..4usize {
                    if (mask >> lane) & 1 != 0 {
                        let ac = alloc();
                        push_inst(
                            &mut out,
                            OP_ACCESS_CHAIN,
                            &[ptr_in_f32, ac, var, u32_consts[lane]],
                        );
                        let v = alloc();
                        push_inst(&mut out, OP_LOAD, &[f32_ty, v, ac]);
                        let sum = alloc();
                        push_inst(&mut out, OP_F_ADD, &[f32_ty, sum, acc, v]);
                        acc = sum;
                    }
                }
            }
            PsReadKind::WholeVec => {
                let loaded = alloc();
                push_inst(&mut out, OP_LOAD, &[v4f32_ty, loaded, var]);
                let doubled = alloc();
                push_inst(&mut out, OP_F_ADD, &[v4f32_ty, doubled, loaded, loaded]);
                let e = alloc();
                push_inst(&mut out, OP_COMPOSITE_EXTRACT, &[f32_ty, e, doubled, 0]);
                let sum = alloc();
                push_inst(&mut out, OP_F_ADD, &[f32_ty, sum, acc, e]);
                acc = sum;
            }
            PsReadKind::Unused => {}
            PsReadKind::PerVertex(mask) => {
                for (vertex, lane) in [c_u32_0, c_u32_1, c_u32_2]
                    .into_iter()
                    .flat_map(|vertex| (0..4usize).map(move |lane| (vertex, lane)))
                {
                    if (mask >> lane) & 1 != 0 {
                        let ac = alloc();
                        let mut chain = vec![ptr_in_f32, ac, var, vertex];
                        if spec.spanning_per_vertex {
                            chain.push(c_u32_0);
                        }
                        chain.push(u32_consts[lane]);
                        push_inst(&mut out, OP_ACCESS_CHAIN, &chain);
                        let v = alloc();
                        push_inst(&mut out, OP_LOAD, &[f32_ty, v, ac]);
                        let sum = alloc();
                        push_inst(&mut out, OP_F_ADD, &[f32_ty, sum, acc, v]);
                        acc = sum;
                    }
                }
            }
        }
    }
    if let (Some(lc), Some(&v0)) = (local_copy, in_vars.first()) {
        push_inst(&mut out, OP_COPY_MEMORY, &[lc, v0]);
    }
    if let (Some(phf), Some(&v0)) = (ptr_helper_fn, in_vars.first()) {
        let call_res = alloc();
        push_inst(&mut out, OP_FUNCTION_CALL, &[void_ty, call_res, phf, v0]);
    }
    let color = alloc();
    push_inst(
        &mut out,
        OP_COMPOSITE_CONSTRUCT,
        &[v4f32_ty, color, acc, acc, acc, acc],
    );
    push_inst(&mut out, OP_STORE, &[out_rt0, color]);
    push_inst(&mut out, OP_RETURN, &[]);
    push_inst(&mut out, OP_FUNCTION_END, &[]);

    out[3] = next_id;
    out
}

#[test]
fn fast_path_returns_borrowed_at_or_below_32kib() {
    // Position (4) + 15 locations (60) = 64 scalars * 4 * 128 = 32,768 bytes (exact floor).
    let ms = build_synthetic_mesh(&SyntheticMeshSpec {
        locs: (0..15)
            .map(|loc| MsLocSpec {
                loc,
                write_mask: 0x1, // Sparse, yet already fits 32 KiB so fast path skips compaction.
                scalar_stores: false,
                decorations: Vec::new(),
            })
            .collect(),
        ..Default::default()
    });
    let ps = build_synthetic_frag(&SyntheticFragSpec {
        locs: (0..15)
            .map(|loc| PsLocSpec {
                loc,
                read: PsReadKind::Extract(0x1),
                decorations: Vec::new(),
            })
            .collect(),
        ..Default::default()
    });
    assert_eq!(mesh_output_memory_bytes(&ms), Some(32_768));
    rescan_and_assert_valid(&ms, STORAGE_CLASS_OUTPUT);
    rescan_and_assert_valid(&ps, STORAGE_CLASS_INPUT);

    let (out_ms, out_ps) = compact_mesh_fragment_interface(&ms, &ps, false);
    assert!(matches!(out_ms, Cow::Borrowed(_)));
    assert!(matches!(out_ps, Cow::Borrowed(_)));
}

#[test]
fn sixteen_loc_sparse_mesh_compacts_to_fifteen_locs_at_32768_bytes() {
    // Matches issue #864 [#1]: 16 locations, L1:xyz, L3:x, L12:x -> 61 live scalars -> 15 locs.
    let masks = |loc: u32| match loc {
        1 => 0b0111,  // xyz
        3 => 0b0001,  // x
        12 => 0b0001, // x
        _ => 0b1111,  // xyzw
    };
    let ms = build_synthetic_mesh(&SyntheticMeshSpec {
        locs: (0..16)
            .map(|loc| MsLocSpec {
                loc,
                write_mask: masks(loc),
                scalar_stores: false,
                decorations: Vec::new(),
            })
            .collect(),
        use_bitcast_zero_fill: true,
        ..Default::default()
    });
    let ps = build_synthetic_frag(&SyntheticFragSpec {
        locs: (0..16)
            .map(|loc| PsLocSpec {
                loc,
                read: PsReadKind::Extract(0xF), // PS reads all 4, MS zero-fills disabled lanes.
                decorations: Vec::new(),
            })
            .collect(),
        ..Default::default()
    });
    assert_eq!(mesh_output_memory_bytes(&ms), Some(34_816));
    rescan_and_assert_valid(&ms, STORAGE_CLASS_OUTPUT);
    rescan_and_assert_valid(&ps, STORAGE_CLASS_INPUT);

    let (out_ms, out_ps) = compact_mesh_fragment_interface(&ms, &ps, false);
    let Cow::Owned(new_ms) = out_ms else {
        panic!("expected compacted mesh SPIR-V");
    };
    let Cow::Owned(new_ps) = out_ps else {
        panic!("expected compacted fragment SPIR-V");
    };

    assert_eq!(mesh_output_memory_bytes(&new_ms), Some(32_768));
    let ms_locs = rescan_and_assert_valid(&new_ms, STORAGE_CLASS_OUTPUT);
    let ps_locs = rescan_and_assert_valid(&new_ps, STORAGE_CLASS_INPUT);
    assert_eq!(ms_locs.len(), 15);
    assert_eq!(ms_locs, ps_locs);
    let expected_keys: Vec<u32> = (0..15).collect();
    assert_eq!(ms_locs.keys().copied().collect::<Vec<_>>(), expected_keys);

    // Idempotent: second pass takes the fast path.
    let (ms2, ps2) = compact_mesh_fragment_interface(&new_ms, &new_ps, false);
    assert!(matches!(ms2, Cow::Borrowed(_)));
    assert!(matches!(ps2, Cow::Borrowed(_)));
}

#[test]
fn seventeen_loc_plus_clip_distance_prunes_dead_ps_inputs() {
    // Position (4) + ClipDistance[4] (4) + 17 locations (68) = 76 scalars = 38,912 B.
    // PS only reads L0..L13 (14 locations = 56 scalars) -> 4 + 4 + 56 = 64 scalars = 32,768 B.
    let ms = build_synthetic_mesh(&SyntheticMeshSpec {
        clip_distance_len: 4,
        locs: (0..17)
            .map(|loc| MsLocSpec {
                loc,
                write_mask: 0xF,
                scalar_stores: false,
                decorations: Vec::new(),
            })
            .collect(),
        ..Default::default()
    });
    let ps = build_synthetic_frag(&SyntheticFragSpec {
        locs: (0..14)
            .map(|loc| PsLocSpec {
                loc,
                read: PsReadKind::Extract(0xF),
                decorations: Vec::new(),
            })
            .collect(),
        ..Default::default()
    });
    assert_eq!(mesh_output_memory_bytes(&ms), Some(38_912));

    let (out_ms, out_ps) = compact_mesh_fragment_interface(&ms, &ps, false);
    let Cow::Owned(new_ms) = out_ms else {
        panic!("expected compacted mesh SPIR-V");
    };
    let Cow::Owned(new_ps) = out_ps else {
        panic!("expected compacted fragment SPIR-V");
    };

    assert_eq!(mesh_output_memory_bytes(&new_ms), Some(32_768));
    let ms_locs = rescan_and_assert_valid(&new_ms, STORAGE_CLASS_OUTPUT);
    let ps_locs = rescan_and_assert_valid(&new_ps, STORAGE_CLASS_INPUT);
    assert_eq!(ms_locs.len(), 14);
    assert_eq!(ms_locs, ps_locs);
}

#[test]
fn still_over_limit_after_packing_returns_borrowed() {
    // 18 locations with 66 live scalars -> compacts to 17 locations (4 + 68 = 72 scalars =
    // 36,864 B > 32,768 B): even though 17 < 18, post-packing still exceeds 32 KiB so bail!
    let ms = build_synthetic_mesh(&SyntheticMeshSpec {
        locs: (0..18)
            .map(|loc| MsLocSpec {
                loc,
                write_mask: if loc >= 16 { 0b0001 } else { 0xF }, // 16*4 + 2 = 66 scalars
                scalar_stores: false,
                decorations: Vec::new(),
            })
            .collect(),
        ..Default::default()
    });
    let ps = build_synthetic_frag(&SyntheticFragSpec {
        locs: (0..18)
            .map(|loc| PsLocSpec {
                loc,
                read: PsReadKind::Extract(0xF),
                decorations: Vec::new(),
            })
            .collect(),
        ..Default::default()
    });
    assert_eq!(mesh_output_memory_bytes(&ms), Some(38_912));

    let (out_ms, out_ps) = compact_mesh_fragment_interface(&ms, &ps, false);
    assert!(matches!(out_ms, Cow::Borrowed(_)));
    assert!(matches!(out_ps, Cow::Borrowed(_)));
}

#[test]
fn mixed_interpolation_qualifiers_never_pack_together() {
    // 16 locations with mixed Smooth, Flat, NoPerspective, and Centroid across sparse channels:
    // - Smooth: L0..L9 (full 4) + L10 (.x) + L11 (.xy) = 43 scalars -> 11 locs
    // - Flat: L12 (.x) + L13 (.y) = 2 scalars -> 1 loc (Flat)
    // - NoPerspective: L14 (.x) = 1 scalar -> 1 loc (NoPerspective)
    // - NoPerspective + Centroid: L15 (.x) = 1 scalar -> 1 loc (NoPerspective + Centroid)
    // Total = 14 locations (4 + 56 = 60 scalars = 30,720 B <= 32,768 B).
    let ms = build_synthetic_mesh(&SyntheticMeshSpec {
        locs: (0..16)
            .map(|loc| MsLocSpec {
                loc,
                write_mask: match loc {
                    10 => 0b0001,
                    11 => 0b0011,
                    12 => 0b0001,
                    13 => 0b0010,
                    14 => 0b0001,
                    15 => 0b0001,
                    _ => 0xF,
                },
                scalar_stores: loc == 12 || loc == 13,
                // Also test MS output decoration preservation on L13 vs L12!
                decorations: if loc == 13 {
                    vec![DECORATION_FLAT]
                } else {
                    vec![]
                },
            })
            .collect(),
        ..Default::default()
    });
    let ps = build_synthetic_frag(&SyntheticFragSpec {
        locs: (0..16)
            .map(|loc| PsLocSpec {
                loc,
                read: match loc {
                    10 => PsReadKind::ScalarAc(0b0001),
                    11 => PsReadKind::Shuffle(0, 1),
                    12 | 13 => PsReadKind::Extract(0xF),
                    14 => PsReadKind::WholeVec,
                    _ => PsReadKind::Extract(0xF),
                },
                decorations: match loc {
                    12 | 13 => vec![DECORATION_FLAT],
                    14 => vec![DECORATION_NO_PERSPECTIVE],
                    15 => vec![DECORATION_NO_PERSPECTIVE, DECORATION_CENTROID],
                    _ => vec![],
                },
            })
            .collect(),
        ..Default::default()
    });
    assert_eq!(mesh_output_memory_bytes(&ms), Some(34_816));

    let (out_ms, out_ps) = compact_mesh_fragment_interface(&ms, &ps, false);
    let Cow::Owned(new_ms) = out_ms else {
        panic!("expected compacted mesh SPIR-V");
    };
    let Cow::Owned(new_ps) = out_ps else {
        panic!("expected compacted fragment SPIR-V");
    };

    // L12 had ms_quals={}, ps_quals={Flat}, while L13 had ms_quals={Flat}, ps_quals={Flat}.
    // Grouping by BOTH sides separates L12 and L13 -> 11 + 1 + 1 + 1 + 1 = 15 locations!
    assert_eq!(mesh_output_memory_bytes(&new_ms), Some(32_768));
    let ms_locs = rescan_and_assert_valid(&new_ms, STORAGE_CLASS_OUTPUT);
    let ps_locs = rescan_and_assert_valid(&new_ps, STORAGE_CLASS_INPUT);
    assert_eq!(ms_locs.len(), 15);
    assert_eq!(ps_locs.len(), 15);

    // Verify exact qualifier separation on both sides!
    let mut flat_ps_count = 0;
    let mut flat_ms_count = 0;
    let mut nopersp_only = 0;
    let mut nopersp_centroid = 0;
    for loc in 0..15u32 {
        let m = &ms_locs[&loc];
        let p = &ps_locs[&loc];
        if m.as_slice() == [DECORATION_FLAT] {
            flat_ms_count += 1;
        }
        if p.as_slice() == [DECORATION_FLAT] {
            flat_ps_count += 1;
        } else if p.as_slice() == [DECORATION_NO_PERSPECTIVE] {
            nopersp_only += 1;
        } else if p.as_slice() == [DECORATION_NO_PERSPECTIVE, DECORATION_CENTROID] {
            nopersp_centroid += 1;
        } else {
            assert!(p.is_empty(), "unexpected PS quals at loc {}: {:?}", loc, p);
        }
    }
    assert_eq!(flat_ps_count, 2);
    assert_eq!(flat_ms_count, 1);
    assert_eq!(nopersp_only, 1);
    assert_eq!(nopersp_centroid, 1);
}

#[test]
fn ps_absent_prunes_all_mesh_locations_and_keeps_ps_borrowed() {
    let ms = build_synthetic_mesh(&SyntheticMeshSpec {
        locs: (0..16)
            .map(|loc| MsLocSpec {
                loc,
                write_mask: 0xF,
                scalar_stores: false,
                decorations: Vec::new(),
            })
            .collect(),
        ..Default::default()
    });
    let empty_ps = build_synthetic_frag(&SyntheticFragSpec::default());
    assert_eq!(mesh_output_memory_bytes(&ms), Some(34_816));

    let (out_ms, out_ps) = compact_mesh_fragment_interface(&ms, &empty_ps, true);
    let Cow::Owned(new_ms) = out_ms else {
        panic!("expected compacted mesh SPIR-V");
    };
    assert!(matches!(out_ps, Cow::Borrowed(_)));
    // Only Position (4 scalars * 4 * 128 = 2,048 B) remains!
    assert_eq!(mesh_output_memory_bytes(&new_ms), Some(2_048));
    let ms_locs = rescan_and_assert_valid(&new_ms, STORAGE_CLASS_OUTPUT);
    assert!(ms_locs.is_empty());
}

#[test]
fn fail_closed_on_unrecognized_shapes() {
    let base_locs: Vec<MsLocSpec> = (0..16)
        .map(|loc| MsLocSpec {
            loc,
            write_mask: if loc == 1 { 0x1 } else { 0xF },
            scalar_stores: false,
            decorations: Vec::new(),
        })
        .collect();
    let base_ps_locs: Vec<PsLocSpec> = (0..16)
        .map(|loc| PsLocSpec {
            loc,
            read: PsReadKind::Extract(0xF),
            decorations: Vec::new(),
        })
        .collect();

    let valid_ms = build_synthetic_mesh(&SyntheticMeshSpec {
        locs: base_locs.clone(),
        ..Default::default()
    });
    let valid_ps = build_synthetic_frag(&SyntheticFragSpec {
        locs: base_ps_locs.clone(),
        ..Default::default()
    });

    let ms_fail_cases = [
        SyntheticMeshSpec {
            locs: base_locs.clone(),
            add_copy_memory: true,
            ..Default::default()
        },
        SyntheticMeshSpec {
            locs: base_locs.clone(),
            add_dynamic_comp_index: true,
            ..Default::default()
        },
        SyntheticMeshSpec {
            locs: base_locs.clone(),
            add_ptr_fn_arg: true,
            ..Default::default()
        },
        SyntheticMeshSpec {
            locs: base_locs.clone(),
            add_per_primitive_loc: true,
            ..Default::default()
        },
        SyntheticMeshSpec {
            locs: base_locs.clone(),
            add_component_dec: true,
            ..Default::default()
        },
        SyntheticMeshSpec {
            locs: base_locs.clone(),
            use_uvec4_loc0: true,
            ..Default::default()
        },
        SyntheticMeshSpec {
            locs: base_locs,
            use_group_decorate: true,
            ..Default::default()
        },
    ];

    for spec in &ms_fail_cases {
        let ms = build_synthetic_mesh(spec);
        let (out_ms, out_ps) = compact_mesh_fragment_interface(&ms, &valid_ps, false);
        assert!(matches!(out_ms, Cow::Borrowed(_)));
        assert!(matches!(out_ps, Cow::Borrowed(_)));
    }

    let ps_fail_cases = [
        SyntheticFragSpec {
            locs: base_ps_locs.clone(),
            add_array_input: true,
            ..Default::default()
        },
        SyntheticFragSpec {
            locs: base_ps_locs.clone(),
            add_component_dec: true,
            ..Default::default()
        },
        SyntheticFragSpec {
            locs: base_ps_locs.clone(),
            add_copy_memory: true,
            ..Default::default()
        },
        SyntheticFragSpec {
            locs: base_ps_locs.clone(),
            add_dynamic_comp_index: true,
            ..Default::default()
        },
        SyntheticFragSpec {
            locs: base_ps_locs.clone(),
            add_ptr_fn_arg: true,
            ..Default::default()
        },
        SyntheticFragSpec {
            locs: base_ps_locs,
            use_f32_loc0: true,
            ..Default::default()
        },
    ];

    for spec in &ps_fail_cases {
        let ps = build_synthetic_frag(spec);
        let (out_ms, out_ps) = compact_mesh_fragment_interface(&valid_ms, &ps, false);
        assert!(matches!(out_ms, Cow::Borrowed(_)));
        assert!(matches!(out_ps, Cow::Borrowed(_)));
    }

    // Malformed / truncated / bound-overflow inputs never panic and return borrowed.
    for bad in [
        &[][..],
        &[SPIRV_MAGIC][..],
        &[SPIRV_MAGIC, 0x0001_0600, 0, 0, 0][..],
    ] {
        let (a, b) = compact_mesh_fragment_interface(bad, &valid_ps, false);
        assert!(matches!(a, Cow::Borrowed(_)));
        assert!(matches!(b, Cow::Borrowed(_)));
        let (c, d) = compact_mesh_fragment_interface(&valid_ms, bad, false);
        assert!(matches!(c, Cow::Borrowed(_)));
        assert!(matches!(d, Cow::Borrowed(_)));
    }
    let mut overflow_ms = valid_ms.clone();
    overflow_ms[3] = u32::MAX;
    let (a, b) = compact_mesh_fragment_interface(&overflow_ms, &valid_ps, false);
    assert!(matches!(a, Cow::Borrowed(_)));
    assert!(matches!(b, Cow::Borrowed(_)));
}

/// Build a real `gfx10-spv` 16-location sparse `MeshEXT` + paired `Fragment` SPIR-V pair
/// matching issue #864 (`L1:xyz`, `L3:x`, `L12:x` -> `61` live scalars -> `15` locations =
/// `32,768` B).
fn build_gfx10_spv_16loc_sparse_pair(per_vertex_attr: Option<u32>) -> (Vec<u32>, Vec<u32>) {
    use gfx10_spv::io::{Barycentric, Input, Io};
    use gfx10_spv::spirv::{
        MeshOptions, MeshShape, MeshTopology, ParamWidths, RootBlock, RootShape, SgprBinding,
        emit_fragment_root_with, emit_mesh_root,
    };

    const S_ENDPGM: u32 = 0xBF81_0000;
    const M0: u32 = 124;
    const ALL_ONES: u32 = 193;
    const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
    }
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | (vdst << 17) | (op << 9) | src0
    }
    const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
    }
    const fn exp_inst(target: u32, en: u32, v: [u32; 4]) -> [u32; 2] {
        let w0 = 0xF800_0000 | (target << 4) | en;
        [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
    }
    const fn sendmsg(imm: u32) -> u32 {
        0xBF90_0000 | imm
    }
    const fn mbcnt_lo(vdst: u32, mask: u32) -> [u32; 2] {
        [0xD765_0000 | vdst, (128 << 9) | mask]
    }
    // VINTRP: 0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    }

    // Mesh shader: 128 verts, 128 prims, 16 params (L1:xyz, L3:x, L12:x, others:xyzw).
    let mut ms_isa = vec![sop1(3, M0, 2), sendmsg(9)];
    ms_isa.extend(mbcnt_lo(1, ALL_ONES));
    ms_isa.extend([
        vop1(6, 2, 256 + 1),   // v_cvt_f32_u32 v2, v1
        vop1(1, 3, 244),       // v_mov_b32 v3, 2.0
        vop1(1, 4, 128),       // v_mov_b32 v4, 0
        vop1(1, 8, 242),       // v_mov_b32 v8, 1.0
        vop2(37, 9, 129, 1),   // v_add_nc_u32 v9, 1, v1
        vop2(26, 10, 138, 9),  // v_lshlrev_b32 v10, 10, v9
        vop2(37, 11, 130, 1),  // v_add_nc_u32 v11, 2, v1
        vop2(26, 12, 148, 11), // v_lshlrev_b32 v12, 20, v11
        vop2(28, 13, 256 + 1, 10),
        vop2(28, 14, 256 + 13, 12),
    ]);
    ms_isa.extend(exp_inst(12, 0xF, [2, 3, 4, 8])); // pos0
    for k in 0..16u32 {
        let en = match k {
            1 => 0b0111,
            3 => 0b0001,
            12 => 0b0001,
            _ => 0b1111,
        };
        ms_isa.extend(exp_inst(32 + k, en, [2, 3, 4, 8]));
    }
    ms_isa.extend(exp_inst(20, 0x1, [14, 0, 0, 0])); // prim
    ms_isa.push(S_ENDPGM);

    let ms_bytes: Vec<u8> = ms_isa.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ms_prog = gfx10_spv::ir::build(&ms_bytes, false, 32).expect("ir ms");
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let ms_bindings = [(2, SgprBinding::Constant { field: 0, dword: 0 })];
    let ms_io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let ms_shape = MeshShape {
        group_size: 32,
        max_vertices: 128,
        max_primitives: 128,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let ms_mod = emit_mesh_root(
        &ms_prog,
        &ms_io,
        &root,
        &ms_bindings,
        ms_shape,
        MeshOptions::default(),
    )
    .expect("emit_mesh_root");

    // Fragment shader: interpolates all 16 params (L0..L15, smooth on 0..14, flat on 15?
    // Keep all smooth here so 61 live channels pack into 15 locations = 32,768 B!)
    let mut ps_isa = vec![
        vop1(1, 10, 128), // v10 = 0.0 accumulator
    ];
    for attr in 0..16u32 {
        let max_ch = match attr {
            1 => 3,
            3 | 12 => 1,
            _ => 4,
        };
        for ch in 0..max_ch {
            ps_isa.push(vintrp(0, 4, attr, ch, 0)); // v_interp_p1_f32 v4, v0, attr<attr>.<ch>
            if per_vertex_attr == Some(attr) {
                // Arithmetic between p1 and p2 makes gfx10-spv read the attribute per vertex.
                ps_isa.push(vop2(3, 4, 128, 4)); // v_add_f32 v4, 0.0, v4
            }
            ps_isa.push(vintrp(1, 4, attr, ch, 1)); // v_interp_p2_f32 v4, v1, attr<attr>.<ch>
            ps_isa.push(vop2(3, 10, 256 + 4, 10)); // v_add_f32 v10, v4, v10
        }
    }
    ps_isa.extend(exp_inst(0, 0xF, [10, 10, 10, 10])); // mrt0
    ps_isa.push(S_ENDPGM);

    let ps_bytes: Vec<u8> = ps_isa.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ps_prog = gfx10_spv::ir::build(&ps_bytes, false, 32).expect("ir ps");
    let ps_inputs: Vec<_> = ps_prog
        .inputs
        .iter()
        .filter_map(|&(reg, val)| match reg {
            gfx10_spv::ir::Reg::V(0) => Some((
                val,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            )),
            gfx10_spv::ir::Reg::V(1) => Some((
                val,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            )),
            _ => None,
        })
        .collect();
    let ps_io = Io {
        inputs: ps_inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths = ParamWidths::default().with_raw_barycentrics(per_vertex_attr.is_some());
    let ps_mod = emit_fragment_root_with(&ps_prog, &ps_io, &root, &[], &widths)
        .expect("emit_fragment_root_with");

    (ms_mod.words, ps_mod.words)
}

#[test]
fn unused_and_ms_absent_ps_inputs_and_scalar_zero_fill_validate() {
    // MS exports 16 locations using explicit `0.0f` constant zero-fill (not `OpBitcast`),
    // with L1:xy, L3:x, L12:x (60 live max, and PS leaves L15 unused and also declares an
    // MS-absent L20 read via scalar OpAccessChain, plus reads MS-unwritten L3.y via scalar
    // OpAccessChain -> must rewrite to `OpCopyObject f32_zero`).
    let ms = build_synthetic_mesh(&SyntheticMeshSpec {
        locs: (0..16)
            .map(|loc| MsLocSpec {
                loc,
                write_mask: match loc {
                    1 => 0b0011,
                    3 | 12 => 0b0001,
                    _ => 0xF,
                },
                scalar_stores: loc == 12,
                decorations: Vec::new(),
            })
            .collect(),
        use_bitcast_zero_fill: false,
        ..Default::default()
    });
    let mut ps_locs_spec: Vec<PsLocSpec> = (0..16)
        .map(|loc| PsLocSpec {
            loc,
            read: match loc {
                3 => PsReadKind::ScalarAc(0b0011), // reads x (live) and y (MS-unwritten -> 0.0f)
                15 => PsReadKind::Unused,          // declared in PS but never read -> pruned
                _ => PsReadKind::Extract(0xF),
            },
            decorations: Vec::new(),
        })
        .collect();
    // MS-absent location declared and read by PS: must be removed & zero-filled without
    // colliding with compacted locations `0..N`.
    ps_locs_spec.push(PsLocSpec {
        loc: 20,
        read: PsReadKind::ScalarAc(0b0001),
        decorations: Vec::new(),
    });
    let ps = build_synthetic_frag(&SyntheticFragSpec {
        locs: ps_locs_spec,
        ..Default::default()
    });
    assert_eq!(mesh_output_memory_bytes(&ms), Some(34_816));
    rescan_and_assert_valid(&ms, STORAGE_CLASS_OUTPUT);
    rescan_and_assert_valid(&ps, STORAGE_CLASS_INPUT);

    let (out_ms, out_ps) = compact_mesh_fragment_interface(&ms, &ps, false);
    let Cow::Owned(new_ms) = out_ms else {
        panic!("expected compacted mesh SPIR-V");
    };
    let Cow::Owned(new_ps) = out_ps else {
        panic!("expected compacted fragment SPIR-V");
    };

    // Live channels: 12 full (48) + L1:xy (2) + L3:x (1) + L12:x (1) = 52 -> 13 locations.
    // Position (4) + 13 * 4 (52) = 56 scalars * 4 * 128 = 28,672 B <= 32,768 B.
    assert_eq!(mesh_output_memory_bytes(&new_ms), Some(28_672));
    let ms_locs = rescan_and_assert_valid(&new_ms, STORAGE_CLASS_OUTPUT);
    let ps_locs = rescan_and_assert_valid(&new_ps, STORAGE_CLASS_INPUT);
    assert_eq!(ms_locs.len(), 13);
    assert_eq!(ms_locs, ps_locs);

    // Verify `OpCopyObject` zero-fill was emitted in PS for the MS-unwritten scalar loads
    // (L3.y and L20.x).
    let (ps_insts, _) = frame_insts(&new_ps, HEADER_WORDS, false).expect("frame ps");
    let copy_object_count = ps_insts
        .iter()
        .filter(|i| i.opcode == OP_COPY_OBJECT)
        .count();
    assert_eq!(
        copy_object_count, 2,
        "expected 2 OpCopyObject zero-fills for L3.y and MS-absent L20.x"
    );
}

#[test]
fn gfx10_spv_end_to_end_16loc_sparse_compacts_and_validates() {
    let (ms_words, ps_words) = build_gfx10_spv_16loc_sparse_pair(None);
    assert_eq!(mesh_output_memory_bytes(&ms_words), Some(34_816));
    rescan_and_assert_valid(&ms_words, STORAGE_CLASS_OUTPUT);
    rescan_and_assert_valid(&ps_words, STORAGE_CLASS_INPUT);

    let (out_ms, out_ps) = compact_mesh_fragment_interface(&ms_words, &ps_words, false);
    let Cow::Owned(new_ms) = out_ms else {
        panic!("expected compacted gfx10-spv mesh SPIR-V");
    };
    let Cow::Owned(new_ps) = out_ps else {
        panic!("expected compacted gfx10-spv fragment SPIR-V");
    };

    assert_eq!(mesh_output_memory_bytes(&new_ms), Some(32_768));
    let ms_locs = rescan_and_assert_valid(&new_ms, STORAGE_CLASS_OUTPUT);
    let ps_locs = rescan_and_assert_valid(&new_ps, STORAGE_CLASS_INPUT);
    assert_eq!(ms_locs.len(), 15);
    assert_eq!(ms_locs, ps_locs);
}

/// Live Vulkan 1.3 validation proof: creates a `VkHost` mesh pipeline from the compacted
/// `gfx10-spv` 16-location sparse MS+PS pair with `VK_LAYER_KHRONOS_validation` active and
/// asserts 0 validation errors. Run explicitly under `heavy.lock` with `--ignored`.
#[test]
#[ignore]
fn vkhost_compacted_mesh_pipeline_creates_with_zero_validation_errors() {
    use gantry_host::context::{Context, validation_errors};
    use gantry_host::vkhost::VkHost;
    use gantry_host_api::HostGpu;
    use gantry_host_api::pipeline::{
        DepthState, MeshPipelineDesc, MeshPipelineDescEx, RasterState, RenderTargetState,
        RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    };
    use gantry_host_api::resource::Format;

    let Ok(ctx) = Context::new(true, Some(0), None) else {
        return;
    };
    let Ok(host) = VkHost::new(ctx) else {
        return;
    };
    if !host.features().mesh_shaders {
        return;
    }

    let (ms_words, ps_words) = build_gfx10_spv_16loc_sparse_pair(None);
    let (Cow::Owned(new_ms), Cow::Owned(new_ps)) =
        compact_mesh_fragment_interface(&ms_words, &ps_words, false)
    else {
        panic!("expected compaction");
    };

    let before = validation_errors();
    let rs = host
        .create_root_signature(&RootSignatureDesc {
            parameters: &[RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            }],
            static_samplers: &[],
        })
        .expect("create root signature");

    let rts = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let base = MeshPipelineDesc {
        root_signature: rs,
        task: None,
        mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&new_ms), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&new_ps), "main"),
        render_targets: &rts,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    let ex = MeshPipelineDescEx::new(base);
    let pso = host
        .create_mesh_pipeline_ex(&ex)
        .expect("compacted mesh pipeline must pass Vulkan host limits and validation");
    host.destroy_graphics_pipeline(pso);
    host.destroy_root_signature(rs);
    assert_eq!(
        validation_errors(),
        before,
        "Vulkan validation reported errors on compacted mesh pipeline"
    );
}

/// Id-level view of one module's `Location` interface, for comparing a pair before and after.
struct Module {
    words: Vec<u32>,
    insts: Vec<InstSpan>,
}

impl Module {
    fn new(words: &[u32]) -> Self {
        let (insts, _) = frame_insts(words, HEADER_WORDS, false).expect("framing");
        Self {
            words: words.to_vec(),
            insts,
        }
    }

    fn ops(&self, opcode: u32) -> impl Iterator<Item = &[u32]> {
        self.insts
            .iter()
            .filter(move |i| i.opcode == opcode)
            .map(|i| i.operands(&self.words))
    }

    fn decorations(&self) -> HashMap<u32, Vec<u32>> {
        let mut out: HashMap<u32, Vec<u32>> = HashMap::new();
        for ops in self.ops(OP_DECORATE) {
            out.entry(ops[0]).or_default().push(ops[1]);
        }
        out
    }

    fn locations(&self) -> HashMap<u32, u32> {
        self.ops(OP_DECORATE)
            .filter(|ops| ops[1] == DECORATION_LOCATION)
            .map(|ops| (ops[0], ops[2]))
            .collect()
    }

    /// `Location` -> (element type without the per-vertex level, other decorations).
    fn interface(&self, storage: u32) -> BTreeMap<u32, (String, Vec<u32>)> {
        fn shape(m: &Module, ty: u32) -> String {
            if let Some(ops) = m.ops(OP_TYPE_FLOAT).find(|o| o[0] == ty) {
                return format!("f{}", ops[1]);
            }
            if let Some(ops) = m.ops(OP_TYPE_INT).find(|o| o[0] == ty) {
                return format!("i{}", ops[1]);
            }
            if let Some(ops) = m.ops(OP_TYPE_VECTOR).find(|o| o[0] == ty) {
                return format!("{}x{}", shape(m, ops[1]), ops[2]);
            }
            let ops = m.ops(OP_TYPE_ARRAY).find(|o| o[0] == ty).expect("type");
            format!("[{}]", shape(m, ops[1]))
        }
        let decorations = self.decorations();
        let locations = self.locations();
        let mut out = BTreeMap::new();
        for var in self.ops(OP_VARIABLE).filter(|o| o[2] == storage) {
            let Some(&loc) = locations.get(&var[1]) else {
                continue;
            };
            let mut ty = self
                .ops(OP_TYPE_POINTER)
                .find(|o| o[0] == var[0])
                .expect("pointer")[2];
            let decs = decorations.get(&var[1]).cloned().unwrap_or_default();
            if storage == STORAGE_CLASS_OUTPUT || decs.contains(&DECORATION_PER_VERTEX_KHR) {
                ty = self
                    .ops(OP_TYPE_ARRAY)
                    .find(|o| o[0] == ty)
                    .expect("per-vertex level")[1];
            }
            let mut decs: Vec<u32> = decs
                .into_iter()
                .filter(|&d| d != DECORATION_LOCATION)
                .collect();
            decs.sort_unstable();
            assert!(
                out.insert(loc, (shape(self, ty), decs)).is_none(),
                "Location {loc} declared twice"
            );
        }
        out
    }
}

/// `(old Location, component) -> (new Location, component)`.
type Routes = BTreeMap<(u32, u32), (u32, u32)>;

/// Where the rewritten mesh module stores each channel of the original one. A stored value is
/// followed by its id, which the rewrite keeps.
fn mesh_routes(old: &Module, new: &Module) -> Routes {
    // Store sites as `(value id, lane) -> (Location, component)`.
    fn stores(m: &Module) -> HashMap<(u32, u32), (u32, u32)> {
        let locations = m.locations();
        let constants: HashMap<u32, u32> = m.ops(OP_CONSTANT).map(|o| (o[1], o[2])).collect();
        let mut chains: HashMap<u32, (u32, Option<u32>)> = HashMap::new();
        for ops in m.ops(OP_ACCESS_CHAIN) {
            if let Some(&loc) = locations.get(&ops[2]) {
                chains.insert(ops[1], (loc, ops.get(4).map(|c| constants[c])));
            }
        }
        let extracts: HashMap<u32, (u32, u32)> = m
            .ops(OP_COMPOSITE_EXTRACT)
            .map(|o| (o[1], (o[2], o[3])))
            .collect();
        let mut out = HashMap::new();
        for ops in m.ops(OP_STORE) {
            let Some(&(loc, comp)) = chains.get(&ops[0]) else {
                continue;
            };
            match comp {
                Some(comp) => {
                    let key = extracts.get(&ops[1]).copied().unwrap_or((ops[1], 0));
                    out.insert(key, (loc, comp));
                }
                None => {
                    for lane in 0..4 {
                        out.insert((ops[1], lane), (loc, lane));
                    }
                }
            }
        }
        out
    }
    let new_stores = stores(new);
    stores(old)
        .into_iter()
        .filter_map(|(key, from)| new_stores.get(&key).map(|&to| (from, to)))
        .collect()
}

/// Which channel of the rewritten fragment module's inputs each channel of an original load now
/// comes from. Channels filled with zero are absent.
fn frag_routes(old: &Module, new: &Module) -> Routes {
    let locations = old.locations();
    let constants: HashMap<u32, u32> = old.ops(OP_CONSTANT).map(|o| (o[1], o[2])).collect();
    let chains: HashMap<u32, (u32, u32)> = old
        .ops(OP_ACCESS_CHAIN)
        .filter(|o| o.len() == 4 && locations.contains_key(&o[2]))
        .map(|o| (o[1], (locations[&o[2]], constants[&o[3]])))
        .collect();

    let new_locations = new.locations();
    let loads: HashMap<u32, u32> = new
        .ops(OP_LOAD)
        .filter_map(|o| new_locations.get(&o[2]).map(|&loc| (o[1], loc)))
        .collect();
    let extracts: HashMap<u32, (u32, u32)> = new
        .ops(OP_COMPOSITE_EXTRACT)
        .filter_map(|o| loads.get(&o[2]).map(|&loc| (o[1], (loc, o[3]))))
        .collect();
    let constructs: HashMap<u32, &[u32]> = new
        .ops(OP_COMPOSITE_CONSTRUCT)
        .map(|o| (o[1], &o[2..]))
        .collect();

    let mut out = Routes::new();
    for ops in old.ops(OP_LOAD) {
        let (result, pointer) = (ops[1], ops[2]);
        if let Some(&loc) = locations.get(&pointer) {
            for lane in 0..4u32 {
                let to = match constructs.get(&result) {
                    Some(parts) => extracts.get(&parts[lane as usize]).copied(),
                    None => loads.get(&result).map(|&new_loc| (new_loc, lane)),
                };
                if let Some(to) = to {
                    out.insert((loc, lane), to);
                }
            }
        } else if let Some(&from) = chains.get(&pointer)
            && let Some(&to) = extracts.get(&result)
        {
            out.insert(from, to);
        }
    }
    out
}

/// One access to a pinned channel: `Location`, the id that indexes the vertex, component, the id
/// stored or loaded, and its lane. The rewrite keeps ids, so equal lists mean equal traffic.
type PinnedAccess = (u32, u32, u32, u32, u32);

/// The `Location`s of the `PerVertexKHR` inputs of a fragment module.
fn per_vertex_locations(ps: &Module) -> Vec<u32> {
    ps.interface(STORAGE_CLASS_INPUT)
        .into_iter()
        .filter(|(_, (_, decorations))| decorations.contains(&DECORATION_PER_VERTEX_KHR))
        .map(|(loc, _)| loc)
        .collect()
}

/// Every store to (`Output`) or load from (`Input`) the variables of `storage` at `pins`, sorted.
fn pinned_traffic(m: &Module, storage: u32, pins: &[u32]) -> Vec<PinnedAccess> {
    let locations = m.locations();
    let constants: HashMap<u32, u32> = m.ops(OP_CONSTANT).map(|o| (o[1], o[2])).collect();
    // Pointer id -> (`Location`, indices below the variable).
    let mut pointers: HashMap<u32, (u32, Vec<u32>)> = m
        .ops(OP_VARIABLE)
        .filter(|o| o[2] == storage)
        .filter_map(|o| {
            let loc = *locations.get(&o[1])?;
            pins.contains(&loc).then(|| (o[1], (loc, Vec::new())))
        })
        .collect();
    for inst in &m.insts {
        if !matches!(inst.opcode, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN) {
            continue;
        }
        let ops = inst.operands(&m.words);
        if let Some((loc, mut indices)) = pointers.get(&ops[2]).cloned() {
            indices.extend_from_slice(&ops[3..]);
            pointers.insert(ops[1], (loc, indices));
        }
    }

    let (opcode, pointer, value) = if storage == STORAGE_CLASS_OUTPUT {
        (OP_STORE, 0, 1)
    } else {
        (OP_LOAD, 2, 1)
    };
    let mut out = Vec::new();
    for ops in m.ops(opcode) {
        let Some((loc, indices)) = pointers.get(&ops[pointer]) else {
            continue;
        };
        match indices[..] {
            [vertex] => out.extend((0..4).map(|lane| (*loc, vertex, lane, ops[value], lane))),
            [vertex, comp] => out.push((*loc, vertex, constants[&comp], ops[value], 0)),
            _ => panic!("unexpected access to pinned Location {loc}"),
        }
    }
    out.sort_unstable();
    out
}

/// Both stages of the compacted pair declare each `Location` alike, each channel that the fragment
/// stage takes from the original pair is the one the mesh stage stores there, and the pinned
/// channels are stored and loaded as before.
fn assert_stages_agree(ms: &[u32], ps: &[u32], new_ms: &[u32], new_ps: &[u32]) -> Routes {
    rescan_and_assert_valid(new_ms, STORAGE_CLASS_OUTPUT);
    rescan_and_assert_valid(new_ps, STORAGE_CLASS_INPUT);
    let (ms, ps) = (Module::new(ms), Module::new(ps));
    let (new_ms, new_ps) = (Module::new(new_ms), Module::new(new_ps));

    let outputs = new_ms.interface(STORAGE_CLASS_OUTPUT);
    for (loc, (shape, decorations)) in new_ps.interface(STORAGE_CLASS_INPUT) {
        let (out_shape, out_decorations) = outputs
            .get(&loc)
            .unwrap_or_else(|| panic!("fragment input {loc} has no mesh output"));
        assert_eq!(out_shape, &shape, "types differ at Location {loc}");
        // Only the fragment stage carries `PerVertexKHR`.
        let decorations: Vec<u32> = decorations
            .into_iter()
            .filter(|&d| d != DECORATION_PER_VERTEX_KHR)
            .collect();
        assert!(
            out_decorations.iter().all(|d| decorations.contains(d)),
            "qualifiers differ at Location {loc}"
        );
    }

    let written = mesh_routes(&ms, &new_ms);
    let read = frag_routes(&ps, &new_ps);
    for (from, to) in &read {
        assert_eq!(written.get(from), Some(to), "channel {from:?} is misrouted");
    }

    let pins = per_vertex_locations(&ps);
    let stored = pinned_traffic(&new_ms, STORAGE_CLASS_OUTPUT, &pins);
    assert_eq!(
        pinned_traffic(&ms, STORAGE_CLASS_OUTPUT, &pins),
        stored,
        "pinned mesh stores differ"
    );
    let loaded = pinned_traffic(&new_ps, STORAGE_CLASS_INPUT, &pins);
    assert_eq!(
        pinned_traffic(&ps, STORAGE_CLASS_INPUT, &pins),
        loaded,
        "pinned fragment loads differ"
    );
    for &pin in &pins {
        assert!(
            loaded.iter().any(|access| access.0 == pin),
            "nothing was compared at pinned Location {pin}"
        );
    }
    for &(loc, _, comp, ..) in &loaded {
        assert!(
            stored.iter().any(|s| s.0 == loc && s.2 == comp),
            "pinned channel ({loc}, {comp}) is read and never stored"
        );
    }
    read
}

/// The per-vertex inputs of `ps` and the mesh outputs at their `Location`s are as before.
fn assert_pinned_unchanged(ms: &[u32], ps: &[u32], new_ms: &[u32], new_ps: &[u32], pins: &[u32]) {
    for &pin in pins {
        for (old, new, storage) in [
            (ms, new_ms, STORAGE_CLASS_OUTPUT),
            (ps, new_ps, STORAGE_CLASS_INPUT),
        ] {
            let (old, new) = (Module::new(old), Module::new(new));
            assert_eq!(
                old.interface(storage).get(&pin),
                new.interface(storage).get(&pin),
                "pinned Location {pin} changed"
            );
            let var = |m: &Module| {
                m.locations()
                    .into_iter()
                    .find(|&(id, loc)| {
                        loc == pin && m.ops(OP_VARIABLE).any(|o| o[1] == id && o[2] == storage)
                    })
                    .map(|(id, _)| id)
            };
            assert_eq!(var(&old), var(&new), "pinned variable was replaced");
        }
    }
}

fn mesh_locs(count: u32) -> Vec<MsLocSpec> {
    (0..count)
        .map(|loc| MsLocSpec {
            loc,
            write_mask: 0xF,
            scalar_stores: false,
            decorations: Vec::new(),
        })
        .collect()
}

/// `count` smooth inputs read in full, except those that `read` gives another way.
fn frag_locs(count: u32, read: impl Fn(u32) -> Option<PsReadKind>) -> Vec<PsLocSpec> {
    (0..count)
        .map(|loc| PsLocSpec {
            loc,
            read: read(loc).unwrap_or(PsReadKind::Extract(0xF)),
            decorations: Vec::new(),
        })
        .collect()
}

fn mesh_of(locs: Vec<MsLocSpec>) -> Vec<u32> {
    build_synthetic_mesh(&SyntheticMeshSpec {
        locs,
        ..Default::default()
    })
}

fn frag_of(locs: Vec<PsLocSpec>) -> Vec<u32> {
    build_synthetic_frag(&SyntheticFragSpec {
        locs,
        ..Default::default()
    })
}

fn compacted(ms: &[u32], ps: &[u32]) -> (Vec<u32>, Vec<u32>) {
    match compact_mesh_fragment_interface(ms, ps, false) {
        (Cow::Owned(new_ms), Cow::Owned(new_ps)) => (new_ms, new_ps),
        _ => panic!("expected a compacted pair"),
    }
}

fn assert_left_alone(ms: &[u32], ps: &[u32], what: &str) {
    let (new_ms, new_ps) = compact_mesh_fragment_interface(ms, ps, false);
    assert!(
        matches!(new_ms, Cow::Borrowed(_)) && matches!(new_ps, Cow::Borrowed(_)),
        "{what}: the pair was rewritten"
    );
}

#[test]
fn per_vertex_location_stays_and_the_rest_pack_around_unread_ones() {
    // 17 Locations, a per-vertex input at 9 and unread ones at 3, 4 and 5 below it.
    let ms = mesh_of(mesh_locs(17));
    let ps = frag_of(frag_locs(17, |loc| match loc {
        3..=5 => Some(PsReadKind::Unused),
        9 => Some(PsReadKind::PerVertex(0b0101)),
        _ => None,
    }));
    rescan_and_assert_valid(&ms, STORAGE_CLASS_OUTPUT);
    rescan_and_assert_valid(&ps, STORAGE_CLASS_INPUT);
    assert_eq!(mesh_output_memory_bytes(&ms), Some(36_864));

    let (new_ms, new_ps) = compacted(&ms, &ps);
    // Position, 13 packed Locations and the pinned one, all four components each.
    assert_eq!(mesh_output_memory_bytes(&new_ms), Some(30_720));
    let routes = assert_stages_agree(&ms, &ps, &new_ms, &new_ps);
    assert_pinned_unchanged(&ms, &ps, &new_ms, &new_ps, &[9]);

    let locations: Vec<u32> = Module::new(&new_ms)
        .interface(STORAGE_CLASS_OUTPUT)
        .into_keys()
        .collect();
    assert_eq!(locations, (0..14).collect::<Vec<_>>());
    // 13 Locations moved in full, none of them onto the pinned one.
    assert_eq!(routes.len(), 52);
    assert!(routes.values().all(|&(loc, _)| loc != 9));
    assert_eq!(routes[&(6, 0)], (3, 0));
    assert_eq!(routes[&(10, 0)], (6, 0));
    assert_eq!(routes[&(13, 0)], (10, 0));
}

#[test]
fn packed_locations_step_over_a_low_or_high_per_vertex_one() {
    // Sparse channels beside a pinned Location at the bottom, in the middle and above every
    // packed one.
    for pin in [0, 8, 16] {
        let mut ms_locs = mesh_locs(17);
        ms_locs[2].scalar_stores = true;
        ms_locs[2].write_mask = 0b0101;
        let ms = mesh_of(ms_locs);
        let ps = frag_of(frag_locs(17, |loc| match loc {
            _ if loc == pin => Some(PsReadKind::PerVertex(0b1111)),
            2 => Some(PsReadKind::ScalarAc(0b0101)),
            5 => Some(PsReadKind::Shuffle(0, 1)),
            6 | 7 => Some(PsReadKind::Extract(0b1000)),
            _ => None,
        }));
        let (new_ms, new_ps) = compacted(&ms, &ps);
        assert!(mesh_output_memory_bytes(&new_ms).unwrap() <= MESH_OUTPUT_MEMORY_FLOOR_BYTES);
        let routes = assert_stages_agree(&ms, &ps, &new_ms, &new_ps);
        assert_pinned_unchanged(&ms, &ps, &new_ms, &new_ps, &[pin]);
        assert!(routes.values().all(|&(loc, _)| loc != pin));
        // 12 full Locations, then 2 + 2 + 1 + 1 channels.
        assert_eq!(routes.len(), 54);
        assert_eq!(
            Module::new(&new_ps).interface(STORAGE_CLASS_INPUT).len(),
            15
        );
    }
}

#[test]
fn barycentric_coordinates_do_not_stop_the_pass() {
    let ms = mesh_of(mesh_locs(16));
    let ps = build_synthetic_frag(&SyntheticFragSpec {
        locs: frag_locs(16, |loc| {
            (4..6).contains(&loc).then_some(PsReadKind::Extract(0b0001))
        }),
        add_barycentric: true,
        ..Default::default()
    });
    let (new_ms, new_ps) = compacted(&ms, &ps);
    assert_eq!(mesh_output_memory_bytes(&new_ms), Some(32_768));
    assert_stages_agree(&ms, &ps, &new_ms, &new_ps);
}

#[test]
fn channels_with_different_interpolation_never_share_a_location() {
    // Two Locations with one live channel for each kind, so equal kinds can pack together.
    let kinds: [&[u32]; 7] = [
        &[],
        &[DECORATION_FLAT],
        &[DECORATION_NO_PERSPECTIVE],
        &[DECORATION_CENTROID],
        &[DECORATION_SAMPLE],
        &[DECORATION_NO_PERSPECTIVE, DECORATION_CENTROID],
        &[DECORATION_NO_PERSPECTIVE, DECORATION_SAMPLE],
    ];
    let ms = mesh_of(mesh_locs(21));
    let mut ps_locs = frag_locs(21, |loc| match loc {
        0..14 => Some(PsReadKind::Extract(0b0001)),
        20 => Some(PsReadKind::PerVertex(0b0001)),
        _ => None,
    });
    for (loc, spec) in ps_locs.iter_mut().enumerate().take(14) {
        spec.decorations = kinds[loc / 2].to_vec();
    }
    let ps = frag_of(ps_locs);
    let (new_ms, new_ps) = compacted(&ms, &ps);
    let routes = assert_stages_agree(&ms, &ps, &new_ms, &new_ps);

    let inputs = Module::new(&new_ps).interface(STORAGE_CLASS_INPUT);
    for (kind, decorations) in kinds.iter().enumerate() {
        let first = 2 * kind as u32;
        let shared = routes[&(first, 0)].0;
        assert_eq!(routes[&(first + 1, 0)].0, shared);
        let mut expected = decorations.to_vec();
        expected.sort_unstable();
        assert_eq!(inputs[&shared].1, expected);
    }
    let locations: HashSet<u32> = (0..7).map(|k| routes[&(2 * k, 0)].0).collect();
    assert_eq!(locations.len(), 7, "two kinds share a Location");
}

#[test]
fn sixteen_bit_integer_and_multi_location_types_leave_the_pair_alone() {
    // Location 8 is per-vertex in every pair; Location 0, at 24 so that two Locations are free
    // for the array, is the one whose type changes.
    let ms_spec = || {
        let mut locs = mesh_locs(17);
        locs[0].loc = 24;
        SyntheticMeshSpec {
            locs,
            ..Default::default()
        }
    };
    let ps_spec = || {
        let mut locs = frag_locs(17, |loc| match loc {
            3 | 4 => Some(PsReadKind::Unused),
            8 => Some(PsReadKind::PerVertex(0b0001)),
            _ => None,
        });
        locs[0].loc = 24;
        // Leave Location 9 free for the per-vertex array over 8 and 9.
        locs[9].loc = 28;
        SyntheticFragSpec {
            locs,
            ..Default::default()
        }
    };
    let (ms, ps) = (
        build_synthetic_mesh(&ms_spec()),
        build_synthetic_frag(&ps_spec()),
    );
    compacted(&ms, &ps);

    for (what, spec) in [
        (
            "16-bit mesh output",
            SyntheticMeshSpec {
                use_half_loc0: true,
                ..ms_spec()
            },
        ),
        (
            "integer mesh output",
            SyntheticMeshSpec {
                use_uvec4_loc0: true,
                ..ms_spec()
            },
        ),
        (
            "mesh output array over two Locations",
            SyntheticMeshSpec {
                use_array_loc0: true,
                ..ms_spec()
            },
        ),
    ] {
        let bad = build_synthetic_mesh(&spec);
        rescan_and_assert_valid(&bad, STORAGE_CLASS_OUTPUT);
        assert_left_alone(&bad, &ps, what);
    }

    for (what, spec) in [
        (
            "16-bit input",
            SyntheticFragSpec {
                use_half_loc0: true,
                ..ps_spec()
            },
        ),
        (
            "integer input",
            SyntheticFragSpec {
                use_int_loc0: true,
                ..ps_spec()
            },
        ),
        (
            "input array over two Locations",
            SyntheticFragSpec {
                add_array_input: true,
                ..ps_spec()
            },
        ),
        (
            "per-vertex array over two Locations",
            SyntheticFragSpec {
                spanning_per_vertex: true,
                ..ps_spec()
            },
        ),
    ] {
        let bad = build_synthetic_frag(&spec);
        rescan_and_assert_valid(&bad, STORAGE_CLASS_INPUT);
        assert_left_alone(&ms, &bad, what);
    }
}

#[test]
fn per_vertex_inputs_that_cannot_be_kept_in_place_leave_the_pair_alone() {
    let ps = frag_of(frag_locs(17, |loc| match loc {
        3..=5 => Some(PsReadKind::Unused),
        16 => Some(PsReadKind::PerVertex(0b0001)),
        _ => None,
    }));
    compacted(&mesh_of(mesh_locs(17)), &ps);
    assert_left_alone(&mesh_of(mesh_locs(16)), &ps, "no mesh output to keep");

    let mut locs = frag_locs(17, |loc| {
        (loc == 16).then_some(PsReadKind::PerVertex(0b0001))
    });
    locs[3].loc = 16;
    assert_left_alone(
        &mesh_of(mesh_locs(17)),
        &frag_of(locs),
        "second input at the pinned Location",
    );
}

#[test]
fn per_vertex_pair_that_still_does_not_fit_is_left_alone() {
    // Four one-channel inputs pack into one, which leaves 17 Locations: 36,864 bytes.
    let ms = mesh_of(mesh_locs(20));
    let ps = frag_of(frag_locs(20, |loc| match loc {
        0..4 => Some(PsReadKind::Extract(0b0001)),
        19 => Some(PsReadKind::PerVertex(0b0001)),
        _ => None,
    }));
    assert_eq!(mesh_output_memory_bytes(&ms), Some(43_008));
    assert_left_alone(&ms, &ps, "over the limit after packing");
}

#[test]
fn gfx10_spv_per_vertex_pair_compacts_and_validates() {
    let (ms, ps) = build_gfx10_spv_16loc_sparse_pair(Some(8));
    rescan_and_assert_valid(&ms, STORAGE_CLASS_OUTPUT);
    rescan_and_assert_valid(&ps, STORAGE_CLASS_INPUT);
    assert_eq!(mesh_output_memory_bytes(&ms), Some(34_816));
    let (_, decorations) = &Module::new(&ps).interface(STORAGE_CLASS_INPUT)[&8];
    assert!(decorations.contains(&DECORATION_PER_VERTEX_KHR));

    let (new_ms, new_ps) = compacted(&ms, &ps);
    assert!(mesh_output_memory_bytes(&new_ms).unwrap() <= MESH_OUTPUT_MEMORY_FLOOR_BYTES);
    assert_stages_agree(&ms, &ps, &new_ms, &new_ps);
    assert_pinned_unchanged(&ms, &ps, &new_ms, &new_ps, &[8]);
}
