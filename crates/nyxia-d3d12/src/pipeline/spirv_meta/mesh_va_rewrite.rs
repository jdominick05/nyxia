//! Post-`.spvcache` FSSM VA-table rewrite and verification wrapper for `MeshEXT` (`5365`)
//! shaders.
//!
//! Intentionally lives outside `crates/nyxia-d3d12/build.rs`'s `TRANSLATOR_FILES` so persistent
//! v6 `.spvcache` bucket fingerprints (including `BUCKET_NOBC_FSSM`, which holds compiled compute
//! and graphics/mesh shaders alike) stay bit-for-bit identical with zero cache invalidation.
//!
//! Delegates the actual rewrite and structural verification to the existing
//! [`rewrite_fssm_compute_va_table`] pass by temporarily swapping a unique `"main"`
//! `OpEntryPoint` execution model word from `MeshEXT` (`5365`) to `GLCompute` (`5`), then
//! restoring it back to `MeshEXT` (`5365`) and independently re-verifying the restored module
//! through `parse_spirv_module_for_meta`, `analyze_psb_in_entries`, and
//! `parse_graphics_spirv_meta_with_roots`.

use super::entry::parse_graphics_spirv_meta_with_roots;
use super::fssm_va_rewrite::{FssmVaRewriteOutcome, rewrite_fssm_compute_va_table};
use super::parse::parse_spirv_module_for_meta;
use super::psb_analysis::analyze_psb_in_entries;
use crate::root_sig::RootParamMeta;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_HEADER_WORDS: usize = 5;
const OP_ENTRY_POINT: u32 = 15;
const OP_FUNCTION: u32 = 54;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

/// Verified VA-table metadata extracted from a `MeshEXT` (`5365`) SPIR-V module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshVaTableMeta {
    /// `true` when `!uses_unrooted_bda && !uses_unguarded_psb_bitcast` and every non-rooted
    /// `PhysicalStorageBuffer` conversion reachable from the `"main"` `MeshEXT` entry point is
    /// structurally proven guarded by a verified `#934`/`#935` VA->BDA translation helper anchored
    /// to the appended private VA-table root constants.
    pub uses_va_translated_bda: bool,
    /// Appended private root-parameter index carrying the 8-dword `VaTableHeader` push-constant
    /// payload (`Some(guest_root_params.len() as u32)`) whenever `uses_va_translated_bda` is
    /// `true`; `None` otherwise.
    pub va_table_root_param: Option<u32>,
}

/// Check whether SPIR-V literal string words equal `target` (NUL-terminated, zero-padded to 4B).
fn spirv_literal_string_eq(words: &[u32], target: &str) -> Option<bool> {
    let target_bytes = target.as_bytes();
    let mut bytes_seen = 0usize;
    let mut matched = true;
    for &word in words {
        for b in word.to_le_bytes() {
            if b == 0 {
                return Some(matched && bytes_seen == target_bytes.len());
            }
            if matched {
                if bytes_seen < target_bytes.len() && target_bytes[bytes_seen] == b {
                    bytes_seen += 1;
                } else {
                    matched = false;
                }
            } else {
                bytes_seen += 1;
            }
        }
    }
    None
}

/// Locate the unique `"main"` `OpEntryPoint` matching `target_model` and return
/// `(exec_model_word_index, entry_fn_id)`.
///
/// Returns `None` on malformed SPIR-V, ambiguous multiple `"main"` entries for `target_model`,
/// missing entry point, or when a separate `avoid_model` `"main"` entry already exists (so a
/// temporary swap can never collide with an existing entry point).
fn find_unique_main_entry_exec_model_offset(
    words: &[u32],
    target_model: u32,
    avoid_model: u32,
) -> Option<(usize, u32)> {
    if words.len() < SPIRV_HEADER_WORDS || words[0] != SPIRV_MAGIC {
        return None;
    }
    let mut found: Option<(usize, u32)> = None;
    let mut idx = SPIRV_HEADER_WORDS;
    while idx < words.len() {
        let word = words[idx];
        let wc = (word >> 16) as usize;
        let op = word & 0xFFFF;
        if wc == 0 || idx + wc > words.len() {
            return None;
        }
        if op == OP_FUNCTION {
            break;
        }
        if op == OP_ENTRY_POINT {
            if wc < 4 {
                return None;
            }
            let ops = &words[idx + 1..idx + wc];
            let is_main = spirv_literal_string_eq(&ops[2..], "main")?;
            if is_main {
                if ops[0] == avoid_model {
                    return None;
                }
                if ops[0] == target_model {
                    if found.is_some() {
                        return None;
                    }
                    found = Some((idx + 1, ops[1]));
                }
            }
        }
        idx += wc;
    }
    found
}

/// Parse verified `#934`/`#935` VA-table metadata from a `MeshEXT` (`5365`) SPIR-V module.
///
/// Fails closed to [`MeshVaTableMeta::default`] on malformed SPIR-V, missing `"main"` `MeshEXT`
/// entry point, any remaining unrooted BDA or unguarded PSB bitcast, or root-parameter overflow.
#[must_use]
pub fn parse_mesh_spirv_va_meta(words: &[u32], root_params: &[RootParamMeta]) -> MeshVaTableMeta {
    let Some(parsed) = parse_spirv_module_for_meta(words) else {
        return MeshVaTableMeta::default();
    };
    let Some(entry_id) = parsed
        .main_entries
        .iter()
        .find_map(|&(model, id)| (model == EXEC_MODEL_MESH_EXT).then_some(id))
    else {
        return MeshVaTableMeta::default();
    };
    let psb_flags = analyze_psb_in_entries(
        words,
        &[entry_id],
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
    if !psb_flags.uses_va_translated_bda
        || psb_flags.uses_unrooted_bda
        || psb_flags.uses_unguarded_psb_bitcast
    {
        return MeshVaTableMeta::default();
    }
    let Some(va_table_root_param) = u32::try_from(root_params.len()).ok() else {
        return MeshVaTableMeta::default();
    };
    MeshVaTableMeta {
        uses_va_translated_bda: true,
        va_table_root_param: Some(va_table_root_param),
    }
}

/// Run the `#935` post-emission SPIR-V Guest-VA -> Host-BDA rewrite pass on a compiled FSSM
/// `MeshEXT` (`5365`) SPIR-V module without touching any file in `TRANSLATOR_FILES`.
///
/// - Already-rooted mesh shaders (and non-mesh modules) return [`FssmVaRewriteOutcome::NoOp`].
/// - Unrooted mesh shaders are rewritten through [`rewrite_fssm_compute_va_table`] and restored
///   to `MeshEXT` (`5365`), then independently re-verified via [`parse_mesh_spirv_va_meta`] and
///   `parse_graphics_spirv_meta_with_roots`.
/// - Any unsupported, ambiguous, or unverified rewrite fails closed and returns
///   [`FssmVaRewriteOutcome::LeftUnrewritten`] so the command list continues skipping the draw as
///   `unrooted_bda`.
#[must_use]
pub fn rewrite_fssm_mesh_va_table(
    words: &[u32],
    root_params: &[RootParamMeta],
) -> FssmVaRewriteOutcome {
    let Some((exec_model_off, entry_fn_id)) =
        find_unique_main_entry_exec_model_offset(words, EXEC_MODEL_MESH_EXT, EXEC_MODEL_GL_COMPUTE)
    else {
        return FssmVaRewriteOutcome::NoOp;
    };

    let mut patched = words.to_vec();
    patched[exec_model_off] = EXEC_MODEL_GL_COMPUTE;

    match rewrite_fssm_compute_va_table(&patched, root_params) {
        FssmVaRewriteOutcome::NoOp => FssmVaRewriteOutcome::NoOp,
        FssmVaRewriteOutcome::LeftUnrewritten => FssmVaRewriteOutcome::LeftUnrewritten,
        FssmVaRewriteOutcome::Rewritten {
            words: mut out_words,
            stats,
        } => {
            let Some((restored_off, restored_fn_id)) = find_unique_main_entry_exec_model_offset(
                &out_words,
                EXEC_MODEL_GL_COMPUTE,
                EXEC_MODEL_MESH_EXT,
            ) else {
                return FssmVaRewriteOutcome::LeftUnrewritten;
            };
            if restored_fn_id != entry_fn_id {
                return FssmVaRewriteOutcome::LeftUnrewritten;
            }
            out_words[restored_off] = EXEC_MODEL_MESH_EXT;

            let va_meta = parse_mesh_spirv_va_meta(&out_words, root_params);
            let gfx_meta = parse_graphics_spirv_meta_with_roots(&[&out_words], Some(root_params));
            if gfx_meta.uses_unrooted_bda
                || gfx_meta.uses_unguarded_psb_bitcast
                || !va_meta.uses_va_translated_bda
                || va_meta.va_table_root_param.is_none()
            {
                return FssmVaRewriteOutcome::LeftUnrewritten;
            }

            FssmVaRewriteOutcome::Rewritten {
                words: out_words,
                stats,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    use super::*;
    use crate::pipeline::spirv_meta::entry::parse_graphics_spirv_meta_with_roots;
    use crate::root_sig::RootParamMeta;
    use gantry_host_api::descriptor::DescriptorKind;
    use gantry_host_api::pipeline::TableRange;

    const OP_EXTENSION: u32 = 10;
    const OP_MEMORY_MODEL: u32 = 14;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_CAPABILITY: u32 = 17;
    const OP_TYPE_VOID: u32 = 19;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_TYPE_FUNCTION: u32 = 33;
    const OP_CONSTANT: u32 = 43;
    const OP_FUNCTION_END: u32 = 56;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_U_CONVERT: u32 = 113;
    const OP_CONVERT_U_TO_PTR: u32 = 120;
    const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
    const OP_BITWISE_OR: u32 = 197;
    const OP_LABEL: u32 = 248;
    const OP_RETURN: u32 = 253;

    const CAP_SHADER: u32 = 1;
    const CAP_INT64: u32 = 11;
    const CAP_MESH_SHADING_EXT: u32 = 5283;
    const CAP_PSB_ADDR: u32 = 5347;
    const ADDR_MODEL_PSB64: u32 = 5348;
    const MEM_MODEL_GLSL450: u32 = 1;
    const EXEC_MODEL_VERTEX: u32 = 0;
    const EXEC_MODE_LOCAL_SIZE: u32 = 17;
    const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
    const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;
    const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
    const SC_PUSH_CONSTANT: u32 = 9;
    const SC_PSB: u32 = 5349;
    const DEC_BLOCK: u32 = 2;
    const DEC_OFFSET: u32 = 35;
    const MEM_ACCESS_ALIGNED: u32 = 2;

    fn emit_inst(dst: &mut Vec<u32>, op: u32, ops: &[u32]) {
        dst.push((((ops.len() + 1) as u32) << 16) | (op & 0xFFFF));
        dst.extend_from_slice(ops);
    }

    fn emit_str_words(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        let (chunks, remainder) = bytes.as_chunks::<4>();
        debug_assert!(remainder.is_empty());
        chunks.iter().map(|&c| u32::from_le_bytes(c)).collect()
    }

    fn validate_spirv_if_available(label: &str, words: &[u32]) {
        let mut cmd = Command::new("spirv-val");
        cmd.args(["--target-env", "vulkan1.3", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let Ok(mut child) = cmd.spawn() else {
            return;
        };
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        child
            .stdin
            .take()
            .expect("stdin")
            .write_all(&bytes)
            .expect("write spirv");
        let out = child.wait_with_output().expect("wait spirv-val");
        assert!(
            out.status.success(),
            "spirv-val failed for {label}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn sample_root_params() -> Vec<RootParamMeta> {
        vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ConstantBufferView, 4)],
            },
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
        ]
    }

    /// Build a minimal valid SPIR-V 1.4 module with `exec_model` and an unrooted PSB load
    /// (loaded from member 1's `uvec4` descriptor -> second-order pointer chase -> `OpLoad`).
    fn build_unrooted_psb_module(
        exec_model: u32,
        extra_pc_var: bool,
        rooted_only: bool,
    ) -> Vec<u32> {
        let mut w = vec![SPIRV_MAGIC, 0x0001_0400, 0, 64, 0];
        emit_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
        emit_inst(&mut w, OP_CAPABILITY, &[CAP_INT64]);
        emit_inst(&mut w, OP_CAPABILITY, &[CAP_PSB_ADDR]);
        if exec_model == EXEC_MODEL_MESH_EXT {
            emit_inst(&mut w, OP_CAPABILITY, &[CAP_MESH_SHADING_EXT]);
            emit_inst(&mut w, OP_EXTENSION, &emit_str_words("SPV_EXT_mesh_shader"));
        }
        emit_inst(
            &mut w,
            OP_EXTENSION,
            &emit_str_words("SPV_KHR_physical_storage_buffer"),
        );
        emit_inst(
            &mut w,
            OP_MEMORY_MODEL,
            &[ADDR_MODEL_PSB64, MEM_MODEL_GLSL450],
        );

        let main_fn = 1u32;
        let pc_var = 35u32;
        let pc_var_2 = 36u32;
        let mut ep = vec![exec_model, main_fn];
        ep.extend(emit_str_words("main"));
        ep.push(pc_var);
        if extra_pc_var {
            ep.push(pc_var_2);
        }
        emit_inst(&mut w, OP_ENTRY_POINT, &ep);
        if exec_model == EXEC_MODEL_MESH_EXT {
            emit_inst(
                &mut w,
                OP_EXECUTION_MODE,
                &[main_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
            );
            emit_inst(
                &mut w,
                OP_EXECUTION_MODE,
                &[main_fn, EXEC_MODE_OUTPUT_VERTICES, 3],
            );
            emit_inst(
                &mut w,
                OP_EXECUTION_MODE,
                &[main_fn, EXEC_MODE_OUTPUT_PRIMITIVES_EXT, 1],
            );
            emit_inst(
                &mut w,
                OP_EXECUTION_MODE,
                &[main_fn, EXEC_MODE_OUTPUT_TRIANGLES_EXT],
            );
        } else if exec_model == EXEC_MODEL_GL_COMPUTE {
            emit_inst(
                &mut w,
                OP_EXECUTION_MODE,
                &[main_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
            );
        }

        let ty_root = 6u32;
        emit_inst(&mut w, OP_DECORATE, &[ty_root, DEC_BLOCK]);
        emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 0, DEC_OFFSET, 0]);
        emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 1, DEC_OFFSET, 16]);

        let ty_void = 10u32;
        let ty_fn = 12u32;
        let ty_u32 = 13u32;
        let ty_u64 = 14u32;
        let ty_v2u32 = 15u32;
        let ty_v4u32 = 16u32;
        let ty_ptr_pc_root = 7u32;
        let ty_ptr_pc_v4 = 9u32;
        let ty_ptr_psb_u32 = 17u32;
        emit_inst(&mut w, OP_TYPE_VOID, &[ty_void]);
        emit_inst(&mut w, OP_TYPE_INT, &[ty_u32, 32, 0]);
        emit_inst(&mut w, OP_TYPE_INT, &[ty_u64, 64, 0]);
        emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v2u32, ty_u32, 2]);
        emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
        emit_inst(&mut w, OP_TYPE_STRUCT, &[ty_root, ty_v2u32, ty_v4u32]);
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ty_ptr_pc_root, SC_PUSH_CONSTANT, ty_root],
        );
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ty_ptr_pc_v4, SC_PUSH_CONSTANT, ty_v4u32],
        );
        emit_inst(&mut w, OP_TYPE_POINTER, &[ty_ptr_psb_u32, SC_PSB, ty_u32]);
        emit_inst(&mut w, OP_TYPE_FUNCTION, &[ty_fn, ty_void]);

        let c_u32_1 = 20u32;
        let c_u64_32 = 21u32;
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u64, c_u64_32, 32, 0]);

        emit_inst(
            &mut w,
            OP_VARIABLE,
            &[ty_ptr_pc_root, pc_var, SC_PUSH_CONSTANT],
        );
        if extra_pc_var {
            emit_inst(
                &mut w,
                OP_VARIABLE,
                &[ty_ptr_pc_root, pc_var_2, SC_PUSH_CONSTANT],
            );
        }

        emit_inst(&mut w, OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
        emit_inst(&mut w, OP_LABEL, &[40]);
        let ac = 41u32;
        emit_inst(
            &mut w,
            OP_ACCESS_CHAIN,
            &[ty_ptr_pc_v4, ac, pc_var, c_u32_1],
        );
        let v4 = 42u32;
        emit_inst(&mut w, OP_LOAD, &[ty_v4u32, v4, ac]);
        let lo = 43u32;
        let hi = 44u32;
        emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, lo, v4, 0]);
        emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, hi, v4, 1]);
        let lo64 = 45u32;
        let hi64 = 46u32;
        let hi_sh = 47u32;
        let root_addr = 48u32;
        emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, lo64, lo]);
        emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, hi64, hi]);
        emit_inst(
            &mut w,
            OP_SHIFT_LEFT_LOGICAL,
            &[ty_u64, hi_sh, hi64, c_u64_32],
        );
        emit_inst(&mut w, OP_BITWISE_OR, &[ty_u64, root_addr, lo64, hi_sh]);
        let root_ptr = 49u32;
        emit_inst(
            &mut w,
            OP_CONVERT_U_TO_PTR,
            &[ty_ptr_psb_u32, root_ptr, root_addr],
        );
        let loaded_lo = 50u32;
        emit_inst(
            &mut w,
            OP_LOAD,
            &[ty_u32, loaded_lo, root_ptr, MEM_ACCESS_ALIGNED, 4],
        );
        if !rooted_only {
            let unrooted_u64 = 51u32;
            emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, unrooted_u64, loaded_lo]);
            let unrooted_ptr = 52u32;
            emit_inst(
                &mut w,
                OP_CONVERT_U_TO_PTR,
                &[ty_ptr_psb_u32, unrooted_ptr, unrooted_u64],
            );
            emit_inst(
                &mut w,
                OP_LOAD,
                &[ty_u32, 53, unrooted_ptr, MEM_ACCESS_ALIGNED, 4],
            );
        }
        emit_inst(&mut w, OP_RETURN, &[]);
        emit_inst(&mut w, OP_FUNCTION_END, &[]);
        w
    }

    #[test]
    fn mesh_va_rewrite_noop_for_rooted_and_non_mesh() {
        let params = sample_root_params();
        let rooted_mesh = build_unrooted_psb_module(EXEC_MODEL_MESH_EXT, false, true);
        assert_eq!(
            rewrite_fssm_mesh_va_table(&rooted_mesh, &params),
            FssmVaRewriteOutcome::NoOp
        );
        let compute = build_unrooted_psb_module(EXEC_MODEL_GL_COMPUTE, false, false);
        assert_eq!(
            rewrite_fssm_mesh_va_table(&compute, &params),
            FssmVaRewriteOutcome::NoOp
        );
        let vertex = build_unrooted_psb_module(EXEC_MODEL_VERTEX, false, false);
        assert_eq!(
            rewrite_fssm_mesh_va_table(&vertex, &params),
            FssmVaRewriteOutcome::NoOp
        );
        assert_eq!(
            rewrite_fssm_mesh_va_table(&[0u32; 3], &params),
            FssmVaRewriteOutcome::NoOp
        );
    }

    #[test]
    fn mesh_va_rewrite_rewrites_unrooted_mesh_ext_and_restores_exec_model() {
        let params = sample_root_params();
        let spv = build_unrooted_psb_module(EXEC_MODEL_MESH_EXT, false, false);
        let before = parse_graphics_spirv_meta_with_roots(&[&spv], Some(&params));
        assert!(before.uses_unrooted_bda);
        assert!(!parse_mesh_spirv_va_meta(&spv, &params).uses_va_translated_bda);

        let FssmVaRewriteOutcome::Rewritten { words, stats } =
            rewrite_fssm_mesh_va_table(&spv, &params)
        else {
            panic!("expected MeshEXT unrooted PSB module to be rewritten");
        };
        assert!(stats.rewritten_load_sites >= 1);
        assert!(
            find_unique_main_entry_exec_model_offset(
                &words,
                EXEC_MODEL_MESH_EXT,
                EXEC_MODEL_GL_COMPUTE
            )
            .is_some(),
            "restored module must have unique MeshEXT (5365) main entry point"
        );
        let va_meta = parse_mesh_spirv_va_meta(&words, &params);
        assert!(va_meta.uses_va_translated_bda);
        assert_eq!(va_meta.va_table_root_param, Some(params.len() as u32));
        let after = parse_graphics_spirv_meta_with_roots(&[&words], Some(&params));
        assert!(!after.uses_unrooted_bda);
        assert!(!after.uses_unguarded_psb_bitcast);
        validate_spirv_if_available("rewritten_mesh_ext", &words);
    }

    #[test]
    fn mesh_va_rewrite_fails_closed_when_push_constant_ambiguous() {
        let params = sample_root_params();
        let ambiguous = build_unrooted_psb_module(EXEC_MODEL_MESH_EXT, true, false);
        assert_eq!(
            rewrite_fssm_mesh_va_table(&ambiguous, &params),
            FssmVaRewriteOutcome::LeftUnrewritten
        );
    }

    #[test]
    fn mesh_va_rewrite_noop_when_gl_compute_entry_coexists() {
        let params = sample_root_params();
        let mut spv = build_unrooted_psb_module(EXEC_MODEL_MESH_EXT, false, false);
        // Inject a second `OpEntryPoint GLCompute` right after the header/memory model so the
        // temporary swap wrapper declines to touch a dual-entry module.
        let (off, fn_id) = find_unique_main_entry_exec_model_offset(
            &spv,
            EXEC_MODEL_MESH_EXT,
            EXEC_MODEL_GL_COMPUTE,
        )
        .expect("mesh entry");
        let mut dup = vec![EXEC_MODEL_GL_COMPUTE, fn_id];
        dup.extend(emit_str_words("main"));
        let mut inst = Vec::new();
        emit_inst(&mut inst, OP_ENTRY_POINT, &dup);
        spv.splice(off - 1..off - 1, inst);
        assert_eq!(
            rewrite_fssm_mesh_va_table(&spv, &params),
            FssmVaRewriteOutcome::NoOp
        );
    }
}
