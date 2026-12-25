use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

use super::*;

const CAPABILITY_SHADER: u32 = 1;
const CAPABILITY_CLIP_DISTANCE: u32 = 32;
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
    let uvec4_ty = spec.use_uvec4_loc0.then(&mut alloc);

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
    let uvec4_arr_ty = spec.use_uvec4_loc0.then(&mut alloc);
    let idx_arr_ty = alloc();

    let ptr_out_pos = alloc();
    let ptr_out_param = alloc();
    let ptr_out_uvec4_arr = spec.use_uvec4_loc0.then(&mut alloc);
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
    if let Some(uv4) = uvec4_ty {
        push_inst(&mut out, OP_TYPE_VECTOR, &[uv4, u32_ty, 4]);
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
    if let (Some(ua), Some(uv4)) = (uvec4_arr_ty, uvec4_ty) {
        push_inst(&mut out, OP_TYPE_ARRAY, &[ua, uv4, c_max_v]);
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
    if let (Some(pu), Some(ua)) = (ptr_out_uvec4_arr, uvec4_arr_ty) {
        push_inst(&mut out, OP_TYPE_POINTER, &[pu, STORAGE_CLASS_OUTPUT, ua]);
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
            ptr_out_uvec4_arr.unwrap_or(ptr_out_param)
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
        if i == 0 && spec.use_uvec4_loc0 {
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
        if i == 0 && spec.use_uvec4_loc0 {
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

    let arr3_v4_ty = spec.add_array_input.then(&mut alloc);
    let ptr_in_v4 = alloc();
    let ptr_in_f32 = alloc();
    let ptr_in_arr3 = spec.add_array_input.then(&mut alloc);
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
    if spec.add_barycentric {
        push_inst(
            &mut out,
            OP_CAPABILITY,
            &[CAPABILITY_FRAGMENT_BARYCENTRIC_KHR],
        );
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
        let pty = if i == 0 && spec.add_array_input {
            ptr_in_arr3.unwrap()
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
        if i == 0 && (spec.add_array_input || spec.use_f32_loc0) {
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
            add_barycentric: true,
            ..Default::default()
        },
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
fn build_gfx10_spv_16loc_sparse_pair() -> (Vec<u32>, Vec<u32>) {
    use gfx10_spv::io::{Barycentric, Input, Io};
    use gfx10_spv::spirv::{
        MeshOptions, MeshShape, MeshTopology, RootBlock, RootShape, SgprBinding,
        emit_fragment_root, emit_mesh_root,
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
    let ps_mod = emit_fragment_root(&ps_prog, &ps_io, &root, &[]).expect("emit_fragment_root");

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
    let (ms_words, ps_words) = build_gfx10_spv_16loc_sparse_pair();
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

    let (ms_words, ps_words) = build_gfx10_spv_16loc_sparse_pair();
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
