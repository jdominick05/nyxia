//! Entry-reachable SPIR-V scan detecting whether a shader reads a
//! `RootParamMeta::ResourceHeap` or `RootParamMeta::SamplerHeap` push-constant member.
//!
//! Kept outside `TRANSLATOR_FILES` in `build.rs` so shader-cache bucket fingerprints and
//! `SPIRV_COMPILER_EPOCH` remain unchanged.

use std::collections::{HashMap, HashSet};

use super::parse::parse_spirv_module_for_meta;
use crate::root_sig::RootParamMeta;

/// Map `RootParamMeta` entries to `PushConstant` `RootBlock` member indices that hold
/// `RootParamMeta::ResourceHeap` or `RootParamMeta::SamplerHeap`.
///
/// Mirrors Gantry's `RootBlock::members()` cursor layout:
/// - `Constants { dword_count }` -> `dword_count` `u32` members
/// - `Cbv` / `Srv` / `Uav` / `ResourceHeap` / `SamplerHeap` -> 1 `uvec4` member
/// - `Table { ranges }` -> `coalesce_host_table_ranges(ranges).len()` `uvec2` members
fn collect_heap_uvec4_members(root_params: &[RootParamMeta]) -> HashSet<usize> {
    let mut heap_members = HashSet::new();
    let mut cursor: usize = 0;
    for param in root_params {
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

/// Returns `true` when any stage in `stage_words` may read a `ResourceHeap` or `SamplerHeap`
/// push-constant member from a function reachable from its `"main"` entry point (covering
/// `Vertex`, `TessellationControl`, `TessellationEvaluation`, `Geometry`, `Fragment`,
/// `GLCompute`, `TaskEXT`, and `MeshEXT`).
///
/// Fails closed (returns `true`) whenever:
/// - `stage_words` is empty,
/// - `root_params` is `None` or empty,
/// - any stage fails to parse or lacks a matching `"main"` entry point / function body,
/// - a reachable function calls an unknown callee,
/// - a `PushConstant` root-block pointer is loaded/copied wholesale, aliased into a store,
///   indexed with `OpPtrAccessChain`/`OpInBoundsPtrAccessChain` or a non-constant member index,
///   or passed as an argument to `OpFunctionCall`.
#[must_use]
pub(crate) fn parse_spirv_uses_directly_indexed_heap(
    stage_words: &[&[u32]],
    root_params: Option<&[RootParamMeta]>,
) -> bool {
    if stage_words.is_empty() {
        return true;
    }
    let Some(params) = root_params.filter(|p| !p.is_empty()) else {
        return true;
    };
    let heap_members = collect_heap_uvec4_members(params);
    if heap_members.is_empty() {
        return false;
    }
    stage_words
        .iter()
        .any(|words| stage_uses_heap_members(words, &heap_members))
}

fn stage_uses_heap_members(words: &[u32], heap_members: &HashSet<usize>) -> bool {
    const EXEC_MODEL_VERTEX: u32 = 0;
    const EXEC_MODEL_TESS_CONTROL: u32 = 1;
    const EXEC_MODEL_TESS_EVAL: u32 = 2;
    const EXEC_MODEL_GEOMETRY: u32 = 3;
    const EXEC_MODEL_FRAGMENT: u32 = 4;
    const EXEC_MODEL_GL_COMPUTE: u32 = 5;
    const EXEC_MODEL_TASK_EXT: u32 = 5364;
    const EXEC_MODEL_MESH_EXT: u32 = 5365;

    const OP_FUNCTION_CALL: u32 = 57;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_COPY_MEMORY: u32 = 63;
    const OP_COPY_MEMORY_SIZED: u32 = 64;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_PTR_ACCESS_CHAIN: u32 = 67;
    const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u32 = 70;
    const OP_COPY_OBJECT: u32 = 83;
    const OP_SELECT: u32 = 169;
    const OP_PHI: u32 = 245;

    let Some(parsed) = parse_spirv_module_for_meta(words) else {
        return true;
    };
    let entry_ids: Vec<u32> = parsed
        .main_entries
        .iter()
        .filter_map(|&(model, id)| {
            matches!(
                model,
                EXEC_MODEL_VERTEX
                    | EXEC_MODEL_TESS_CONTROL
                    | EXEC_MODEL_TESS_EVAL
                    | EXEC_MODEL_GEOMETRY
                    | EXEC_MODEL_FRAGMENT
                    | EXEC_MODEL_GL_COMPUTE
                    | EXEC_MODEL_TASK_EXT
                    | EXEC_MODEL_MESH_EXT
            )
            .then_some(id)
        })
        .collect();
    if entry_ids.is_empty() || parsed.funcs.is_empty() {
        return true;
    }
    if parsed.pc_vars.is_empty() {
        return false;
    }

    let const_u32_val = |id: u32| -> Option<u32> {
        let &(ty, raw) = parsed.const_u32_words.get(&id)?;
        parsed.int32_types.get(&ty)?;
        Some(raw)
    };

    let mut fn_index: HashMap<u32, usize> = HashMap::with_capacity(parsed.funcs.len());
    for (idx, func) in parsed.funcs.iter().enumerate() {
        fn_index.insert(func.id, idx);
    }

    let mut visited = vec![false; parsed.funcs.len()];
    let mut stack: Vec<usize> = Vec::with_capacity(entry_ids.len());
    for entry_id in entry_ids {
        let Some(&idx) = fn_index.get(&entry_id) else {
            return true;
        };
        stack.push(idx);
    }

    while let Some(idx) = stack.pop() {
        if visited[idx] {
            continue;
        }
        visited[idx] = true;
        let func = &parsed.funcs[idx];

        let mut pc_aliases: HashSet<u32> = parsed.pc_vars.keys().copied().collect();
        loop {
            let mut changed = false;
            for inst in &func.insts {
                let ops = inst.ops(words);
                match inst.opcode {
                    OP_COPY_OBJECT if ops.len() == 3 && pc_aliases.contains(&ops[2]) => {
                        changed |= pc_aliases.insert(ops[1]);
                    }
                    OP_SELECT
                        if ops.len() == 5
                            && (pc_aliases.contains(&ops[3]) || pc_aliases.contains(&ops[4])) =>
                    {
                        changed |= pc_aliases.insert(ops[1]);
                    }
                    OP_PHI if ops.len() >= 4 => {
                        if ops[2..]
                            .chunks_exact(2)
                            .any(|pair| pc_aliases.contains(&pair[0]))
                        {
                            changed |= pc_aliases.insert(ops[1]);
                        }
                    }
                    _ => {}
                }
            }
            if !changed {
                break;
            }
        }

        for inst in &func.insts {
            let ops = inst.ops(words);
            match inst.opcode {
                OP_LOAD if ops.len() >= 3 && pc_aliases.contains(&ops[2]) => {
                    return true;
                }
                OP_STORE if ops.len() >= 2 && pc_aliases.contains(&ops[1]) => {
                    return true;
                }
                OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED
                    if ops.len() >= 2 && pc_aliases.contains(&ops[1]) =>
                {
                    return true;
                }
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN
                    if ops.len() >= 3 && pc_aliases.contains(&ops[2]) =>
                {
                    if ops.len() < 4 {
                        return true;
                    }
                    match const_u32_val(ops[3]) {
                        Some(member_idx) if heap_members.contains(&(member_idx as usize)) => {
                            return true;
                        }
                        None => return true,
                        Some(_) => {}
                    }
                }
                OP_PTR_ACCESS_CHAIN | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                    if ops.len() >= 3 && pc_aliases.contains(&ops[2]) =>
                {
                    return true;
                }
                OP_FUNCTION_CALL if ops.len() >= 3 => {
                    if ops[3..].iter().any(|arg| pc_aliases.contains(arg)) {
                        return true;
                    }
                    let Some(&callee_idx) = fn_index.get(&ops[2]) else {
                        return true;
                    };
                    if !visited[callee_idx] {
                        stack.push(callee_idx);
                    }
                }
                _ => {}
            }
        }
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::descriptor::DescriptorKind;
    use gantry_host_api::pipeline::TableRange;

    const SPIRV_MAGIC: u32 = 0x0723_0203;
    const OP_CAPABILITY: u32 = 17;
    const OP_MEMORY_MODEL: u32 = 14;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_TYPE_VOID: u32 = 19;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_TYPE_FUNCTION: u32 = 33;
    const OP_CONSTANT: u32 = 43;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_PARAMETER: u32 = 55;
    const OP_FUNCTION_END: u32 = 56;
    const OP_FUNCTION_CALL: u32 = 57;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_PTR_ACCESS_CHAIN: u32 = 67;
    const OP_COPY_OBJECT: u32 = 83;
    const OP_LABEL: u32 = 248;
    const OP_RETURN: u32 = 253;
    const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;

    const EXEC_MODEL_VERTEX: u32 = 0;
    const EXEC_MODEL_TESS_CONTROL: u32 = 1;
    const EXEC_MODEL_TESS_EVAL: u32 = 2;
    const EXEC_MODEL_GEOMETRY: u32 = 3;
    const EXEC_MODEL_FRAGMENT: u32 = 4;
    const EXEC_MODEL_GL_COMPUTE: u32 = 5;
    const EXEC_MODEL_TASK_EXT: u32 = 5364;
    const EXEC_MODEL_MESH_EXT: u32 = 5365;

    fn emit(out: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        out.push((wc << 16) | opcode);
        out.extend_from_slice(operands);
    }

    fn emit_header(out: &mut Vec<u32>, bound: u32) {
        out.extend_from_slice(&[SPIRV_MAGIC, 0x0001_0500, 0, bound, 0]);
    }

    fn emit_entry_main(out: &mut Vec<u32>, exec_model: u32, main_fn: u32) {
        // "main\0" packed little-endian = [0x6E69_616D, 0]
        emit(out, OP_ENTRY_POINT, &[exec_model, main_fn, 0x6E69_616D, 0]);
        if exec_model == EXEC_MODEL_GL_COMPUTE {
            emit(out, OP_EXECUTION_MODE, &[main_fn, 17, 1, 1, 1]);
        }
    }

    enum AccessKind {
        None,
        Member(u32),
        InBoundsMember(u32),
        MemberViaHelper(u32),
        MemberViaDeadHelper(u32),
        WholeStructLoad,
        PtrAccessChain(u32),
        CopyObjectThenMember(u32),
    }

    /// PushConstant struct layout:
    /// - member 0: u32 (root constant)
    /// - member 1: uvec2 (descriptor table)
    /// - member 2: uvec4 (ResourceHeap)
    /// - member 3: uvec4 (SamplerHeap)
    fn build_stage_module(exec_model: u32, access: AccessKind) -> Vec<u32> {
        let ty_void = 1;
        let ty_fn = 2;
        let ty_u32 = 3;
        let ty_uvec2 = 4;
        let ty_uvec4 = 5;
        let ty_pc_struct = 6;
        let ty_ptr_pc_struct = 7;
        let ty_ptr_pc_u32 = 8;
        let ty_ptr_pc_uvec2 = 9;
        let ty_ptr_pc_uvec4 = 10;
        let pc_var = 11;
        let c0 = 12;
        let c1 = 13;
        let c2 = 14;
        let c3 = 15;
        let main_fn = 16;
        let main_lbl = 17;
        let helper_fn = 18;
        let helper_lbl = 19;
        let ptr_res = 20;
        let load_res = 21;
        let alias_id = 22;

        let mut words = Vec::new();
        emit_header(&mut words, 32);
        emit(&mut words, OP_CAPABILITY, &[1]); // Shader
        emit(&mut words, OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450
        emit_entry_main(&mut words, exec_model, main_fn);

        emit(&mut words, OP_TYPE_VOID, &[ty_void]);
        emit(&mut words, OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
        emit(&mut words, OP_TYPE_INT, &[ty_u32, 32, 0]);
        emit(&mut words, OP_TYPE_VECTOR, &[ty_uvec2, ty_u32, 2]);
        emit(&mut words, OP_TYPE_VECTOR, &[ty_uvec4, ty_u32, 4]);
        emit(
            &mut words,
            OP_TYPE_STRUCT,
            &[ty_pc_struct, ty_u32, ty_uvec2, ty_uvec4, ty_uvec4],
        );
        emit(
            &mut words,
            OP_TYPE_POINTER,
            &[ty_ptr_pc_struct, STORAGE_CLASS_PUSH_CONSTANT, ty_pc_struct],
        );
        emit(
            &mut words,
            OP_TYPE_POINTER,
            &[ty_ptr_pc_u32, STORAGE_CLASS_PUSH_CONSTANT, ty_u32],
        );
        emit(
            &mut words,
            OP_TYPE_POINTER,
            &[ty_ptr_pc_uvec2, STORAGE_CLASS_PUSH_CONSTANT, ty_uvec2],
        );
        emit(
            &mut words,
            OP_TYPE_POINTER,
            &[ty_ptr_pc_uvec4, STORAGE_CLASS_PUSH_CONSTANT, ty_uvec4],
        );
        emit(&mut words, OP_CONSTANT, &[ty_u32, c0, 0]);
        emit(&mut words, OP_CONSTANT, &[ty_u32, c1, 1]);
        emit(&mut words, OP_CONSTANT, &[ty_u32, c2, 2]);
        emit(&mut words, OP_CONSTANT, &[ty_u32, c3, 3]);
        emit(
            &mut words,
            OP_VARIABLE,
            &[ty_ptr_pc_struct, pc_var, STORAGE_CLASS_PUSH_CONSTANT],
        );

        let member_meta = |m: u32| -> (u32, u32) {
            match m {
                0 => (ty_ptr_pc_u32, c0),
                1 => (ty_ptr_pc_uvec2, c1),
                2 => (ty_ptr_pc_uvec4, c2),
                _ => (ty_ptr_pc_uvec4, c3),
            }
        };

        // Main function.
        emit(&mut words, OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
        emit(&mut words, OP_LABEL, &[main_lbl]);
        match &access {
            AccessKind::None | AccessKind::MemberViaDeadHelper(_) => {}
            AccessKind::Member(m) => {
                let (ptr_ty, cid) = member_meta(*m);
                emit(&mut words, OP_ACCESS_CHAIN, &[ptr_ty, ptr_res, pc_var, cid]);
            }
            AccessKind::InBoundsMember(m) => {
                let (ptr_ty, cid) = member_meta(*m);
                emit(
                    &mut words,
                    OP_IN_BOUNDS_ACCESS_CHAIN,
                    &[ptr_ty, ptr_res, pc_var, cid],
                );
            }
            AccessKind::MemberViaHelper(_) => {
                emit(
                    &mut words,
                    OP_FUNCTION_CALL,
                    &[ty_void, alias_id, helper_fn],
                );
            }
            AccessKind::WholeStructLoad => {
                emit(&mut words, OP_LOAD, &[ty_pc_struct, load_res, pc_var]);
            }
            AccessKind::PtrAccessChain(m) => {
                let (ptr_ty, cid) = member_meta(*m);
                emit(
                    &mut words,
                    OP_PTR_ACCESS_CHAIN,
                    &[ptr_ty, ptr_res, pc_var, c0, cid],
                );
            }
            AccessKind::CopyObjectThenMember(m) => {
                let (ptr_ty, cid) = member_meta(*m);
                emit(
                    &mut words,
                    OP_COPY_OBJECT,
                    &[ty_ptr_pc_struct, alias_id, pc_var],
                );
                emit(
                    &mut words,
                    OP_ACCESS_CHAIN,
                    &[ptr_ty, ptr_res, alias_id, cid],
                );
            }
        }
        emit(&mut words, OP_RETURN, &[]);
        emit(&mut words, OP_FUNCTION_END, &[]);

        if let AccessKind::MemberViaHelper(m) | AccessKind::MemberViaDeadHelper(m) = access {
            let (ptr_ty, cid) = member_meta(m);
            emit(&mut words, OP_FUNCTION, &[ty_void, helper_fn, 0, ty_fn]);
            emit(&mut words, OP_LABEL, &[helper_lbl]);
            emit(&mut words, OP_ACCESS_CHAIN, &[ptr_ty, ptr_res, pc_var, cid]);
            emit(&mut words, OP_RETURN, &[]);
            emit(&mut words, OP_FUNCTION_END, &[]);
        }

        words
    }

    fn test_root_params() -> Vec<RootParamMeta> {
        vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
            RootParamMeta::ResourceHeap,
            RootParamMeta::SamplerHeap,
        ]
    }

    #[test]
    fn detects_resource_and_sampler_heap_access_and_skips_non_heap_members() {
        let params = test_root_params();
        let none = build_stage_module(EXEC_MODEL_GL_COMPUTE, AccessKind::None);
        let const_only = build_stage_module(EXEC_MODEL_GL_COMPUTE, AccessKind::Member(0));
        let table_only = build_stage_module(EXEC_MODEL_GL_COMPUTE, AccessKind::Member(1));
        let res_heap = build_stage_module(EXEC_MODEL_GL_COMPUTE, AccessKind::Member(2));
        let samp_heap = build_stage_module(EXEC_MODEL_GL_COMPUTE, AccessKind::Member(3));
        let in_bounds = build_stage_module(EXEC_MODEL_GL_COMPUTE, AccessKind::InBoundsMember(2));
        let via_helper = build_stage_module(EXEC_MODEL_GL_COMPUTE, AccessKind::MemberViaHelper(2));
        let via_dead =
            build_stage_module(EXEC_MODEL_GL_COMPUTE, AccessKind::MemberViaDeadHelper(2));
        let whole_load = build_stage_module(EXEC_MODEL_GL_COMPUTE, AccessKind::WholeStructLoad);
        let ptr_chain = build_stage_module(EXEC_MODEL_GL_COMPUTE, AccessKind::PtrAccessChain(0));
        let via_copy =
            build_stage_module(EXEC_MODEL_GL_COMPUTE, AccessKind::CopyObjectThenMember(3));

        assert!(!parse_spirv_uses_directly_indexed_heap(
            &[&none],
            Some(&params)
        ));
        assert!(!parse_spirv_uses_directly_indexed_heap(
            &[&const_only],
            Some(&params)
        ));
        assert!(!parse_spirv_uses_directly_indexed_heap(
            &[&table_only],
            Some(&params)
        ));
        assert!(!parse_spirv_uses_directly_indexed_heap(
            &[&via_dead],
            Some(&params)
        ));
        assert!(parse_spirv_uses_directly_indexed_heap(
            &[&res_heap],
            Some(&params)
        ));
        assert!(parse_spirv_uses_directly_indexed_heap(
            &[&samp_heap],
            Some(&params)
        ));
        assert!(parse_spirv_uses_directly_indexed_heap(
            &[&in_bounds],
            Some(&params)
        ));
        assert!(parse_spirv_uses_directly_indexed_heap(
            &[&via_helper],
            Some(&params)
        ));
        assert!(parse_spirv_uses_directly_indexed_heap(
            &[&whole_load],
            Some(&params)
        ));
        assert!(parse_spirv_uses_directly_indexed_heap(
            &[&ptr_chain],
            Some(&params)
        ));
        assert!(parse_spirv_uses_directly_indexed_heap(
            &[&via_copy],
            Some(&params)
        ));
    }

    #[test]
    fn falls_back_conservatively_when_root_params_missing_empty_or_invalid_spirv() {
        let params = test_root_params();
        let table_only = build_stage_module(EXEC_MODEL_GL_COMPUTE, AccessKind::Member(1));

        assert!(parse_spirv_uses_directly_indexed_heap(&[&table_only], None));
        assert!(parse_spirv_uses_directly_indexed_heap(
            &[&table_only],
            Some(&[])
        ));
        assert!(parse_spirv_uses_directly_indexed_heap(&[], Some(&params)));
        assert!(parse_spirv_uses_directly_indexed_heap(
            &[&[0xDEAD_BEEF]],
            Some(&params)
        ));
        assert!(parse_spirv_uses_directly_indexed_heap(
            &[&[]],
            Some(&params)
        ));
        // Root signature with non-empty params and zero heap params never reads a heap member.
        let non_heap_params = vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        }];
        assert!(!parse_spirv_uses_directly_indexed_heap(
            &[&table_only],
            Some(&non_heap_params)
        ));
    }

    #[test]
    fn unions_across_all_graphics_and_mesh_stages() {
        let params = test_root_params();
        for stage in [
            EXEC_MODEL_VERTEX,
            EXEC_MODEL_TESS_CONTROL,
            EXEC_MODEL_TESS_EVAL,
            EXEC_MODEL_GEOMETRY,
            EXEC_MODEL_FRAGMENT,
            EXEC_MODEL_TASK_EXT,
            EXEC_MODEL_MESH_EXT,
        ] {
            let clean = build_stage_module(stage, AccessKind::Member(1));
            let heap = build_stage_module(stage, AccessKind::Member(2));
            let other_clean = build_stage_module(EXEC_MODEL_FRAGMENT, AccessKind::Member(0));
            assert!(
                !parse_spirv_uses_directly_indexed_heap(&[&clean, &other_clean], Some(&params)),
                "stage {stage} clean"
            );
            assert!(
                parse_spirv_uses_directly_indexed_heap(&[&other_clean, &heap], Some(&params)),
                "stage {stage} heap"
            );
        }
    }

    #[test]
    fn pc_var_passed_to_function_fails_conservatively() {
        let params = test_root_params();
        let ty_void = 1;
        let ty_fn = 2;
        let ty_u32 = 3;
        let ty_pc_struct = 4;
        let ty_ptr_pc_struct = 5;
        let ty_helper = 6;
        let pc_var = 7;
        let main_fn = 8;
        let main_lbl = 9;
        let helper_fn = 10;
        let helper_param = 11;
        let helper_lbl = 12;
        let call_res = 13;

        let mut words = Vec::new();
        emit_header(&mut words, 20);
        emit(&mut words, OP_CAPABILITY, &[1]);
        emit(&mut words, OP_MEMORY_MODEL, &[0, 1]);
        emit_entry_main(&mut words, EXEC_MODEL_GL_COMPUTE, main_fn);
        emit(&mut words, OP_TYPE_VOID, &[ty_void]);
        emit(&mut words, OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
        emit(&mut words, OP_TYPE_INT, &[ty_u32, 32, 0]);
        emit(&mut words, OP_TYPE_STRUCT, &[ty_pc_struct, ty_u32]);
        emit(
            &mut words,
            OP_TYPE_POINTER,
            &[ty_ptr_pc_struct, STORAGE_CLASS_PUSH_CONSTANT, ty_pc_struct],
        );
        emit(
            &mut words,
            OP_TYPE_FUNCTION,
            &[ty_helper, ty_void, ty_ptr_pc_struct],
        );
        emit(
            &mut words,
            OP_VARIABLE,
            &[ty_ptr_pc_struct, pc_var, STORAGE_CLASS_PUSH_CONSTANT],
        );
        emit(&mut words, OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
        emit(&mut words, OP_LABEL, &[main_lbl]);
        emit(
            &mut words,
            OP_FUNCTION_CALL,
            &[ty_void, call_res, helper_fn, pc_var],
        );
        emit(&mut words, OP_RETURN, &[]);
        emit(&mut words, OP_FUNCTION_END, &[]);
        emit(&mut words, OP_FUNCTION, &[ty_void, helper_fn, 0, ty_helper]);
        emit(
            &mut words,
            OP_FUNCTION_PARAMETER,
            &[ty_ptr_pc_struct, helper_param],
        );
        emit(&mut words, OP_LABEL, &[helper_lbl]);
        emit(&mut words, OP_RETURN, &[]);
        emit(&mut words, OP_FUNCTION_END, &[]);

        assert!(parse_spirv_uses_directly_indexed_heap(
            &[&words],
            Some(&params)
        ));
    }
}
