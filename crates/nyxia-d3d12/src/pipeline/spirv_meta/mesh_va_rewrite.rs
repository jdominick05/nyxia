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
use super::va_table_guard::count_guest_root_block_members;
use crate::cmdlist::va_table::VA_TABLE_SHADER_BINDING_DWORDS;
use crate::root_sig::RootParamMeta;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_HEADER_WORDS: usize = 5;
const OP_MEMBER_NAME: u32 = 6;
const OP_ENTRY_POINT: u32 = 15;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_DECORATION_GROUP: u32 = 73;
const OP_GROUP_DECORATE: u32 = 74;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;
const OP_DECORATE_ID: u32 = 332;
const OP_DECORATE_STRING: u32 = 5632;
const OP_MEMBER_DECORATE_STRING: u32 = 5633;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_MESH_EXT: u32 = 5365;
const SC_PUSH_CONSTANT: u32 = 9;
const DEC_BLOCK: u32 = 2;
const DEC_OFFSET: u32 = 35;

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

/// Compute the byte offset where the appended 8-dword private VA-table root constants begin past
/// all guest `root_params`, matching `gantry_host::vkhost::roots::root_layout` and
/// `fssm_va_rewrite::compute_guest_root_block_byte_end`.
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

/// Augment a paired `Fragment` (`4`) SPIR-V module's `PushConstant` `RootBlock` struct with the 8
/// private `u32` `#934`/`#935` VA-table header members strictly past all guest `root_params` (and
/// before any optional trailing `sampler_table` `uvec2`, shifting its member index, `Offset`
/// decoration, `OpMemberName`, and `OpAccessChain` index constant).
///
/// Vulkan / Gantry validate **both** `MeshEXT` and `Fragment` push-constant blocks against the
/// pipeline's augmented `RootSignature`; without this companion patch every rewritten mesh PSO
/// fails pipeline creation with `"shader root fields do not match the root signature"`.
///
/// Intentionally lives outside `TRANSLATOR_FILES` so persistent v6 `.spvcache` fingerprints stay
/// unchanged. Fails closed (`None`) on malformed SPIR-V or any ambiguous/unsupported push-block
/// shape so the caller leaves the pipeline unrewritten.
#[must_use]
pub fn augment_fragment_va_table_push_block(
    words: &[u32],
    root_params: &[RootParamMeta],
) -> Option<Vec<u32>> {
    if words.len() < SPIRV_HEADER_WORDS || words[0] != SPIRV_MAGIC {
        return None;
    }
    // Require a unique `"main"` Fragment entry point so we only rewrite paired mesh-PSO fragment
    // modules.
    find_unique_main_entry_exec_model_offset(words, EXEC_MODEL_FRAGMENT, u32::MAX)?;

    let va_base = count_guest_root_block_members(root_params);
    let va_base_byte_offset = compute_guest_root_block_byte_end(root_params)?;
    let need = VA_TABLE_SHADER_BINDING_DWORDS as usize;
    let va_end_byte_offset = va_base_byte_offset.checked_add((need as u32) * 4)?;

    // Parse instruction boundaries once.
    let mut insts: Vec<(usize, usize)> = Vec::new();
    let mut idx = SPIRV_HEADER_WORDS;
    while idx < words.len() {
        let word = words[idx];
        let wc = (word >> 16) as usize;
        if wc == 0 || idx + wc > words.len() {
            return None;
        }
        insts.push((idx, idx + wc));
        idx += wc;
    }

    let mut first_fn_idx: Option<usize> = None;
    let mut last_annot_idx: Option<usize> = None;
    let mut int_types: std::collections::HashMap<u32, (u32, u32)> =
        std::collections::HashMap::new();
    let mut vec_types: std::collections::HashMap<u32, (u32, u32)> =
        std::collections::HashMap::new();
    let mut struct_members: std::collections::HashMap<u32, (usize, Vec<u32>)> =
        std::collections::HashMap::new();
    let mut ptr_types: std::collections::HashMap<u32, (u32, u32)> =
        std::collections::HashMap::new();
    let mut block_structs: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut pc_vars: Vec<(u32, u32)> = Vec::new();
    let mut const_u32_vals: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut existing_u32_ty: Option<u32> = None;

    for (pos, &(start, end)) in insts.iter().enumerate() {
        let op = words[start] & 0xFFFF;
        let ops = &words[start + 1..end];
        if op == OP_FUNCTION {
            first_fn_idx = Some(pos);
            break;
        }
        if is_annotation_op(op) {
            last_annot_idx = Some(pos);
        }
        match op {
            OP_DECORATE if ops.len() >= 2 && ops[1] == DEC_BLOCK => {
                block_structs.insert(ops[0]);
            }
            OP_TYPE_INT if ops.len() == 3 => {
                int_types.insert(ops[0], (ops[1], ops[2]));
                if ops[1] == 32 && ops[2] == 0 && existing_u32_ty.is_none() {
                    existing_u32_ty = Some(ops[0]);
                }
            }
            OP_TYPE_VECTOR if ops.len() == 3 => {
                vec_types.insert(ops[0], (ops[1], ops[2]));
            }
            OP_TYPE_STRUCT if !ops.is_empty() => {
                struct_members.insert(ops[0], (pos, ops[1..].to_vec()));
            }
            OP_TYPE_POINTER if ops.len() == 3 => {
                ptr_types.insert(ops[0], (ops[1], ops[2]));
            }
            OP_VARIABLE if ops.len() >= 3 && ops[2] == SC_PUSH_CONSTANT => {
                pc_vars.push((ops[1], ops[0]));
            }
            OP_CONSTANT if ops.len() == 3 => {
                if let Some(&(32, 0)) = int_types.get(&ops[0]) {
                    const_u32_vals.insert(ops[1], ops[2]);
                }
            }
            _ => {}
        }
    }

    let first_fn_idx = first_fn_idx?;
    let last_annot_idx = last_annot_idx?;
    let [(pc_var, pc_ptr_ty)] = pc_vars.as_slice() else {
        return None;
    };
    let (pc_var, pc_ptr_ty) = (*pc_var, *pc_ptr_ty);
    let &(SC_PUSH_CONSTANT, push_type) = ptr_types.get(&pc_ptr_ty)? else {
        return None;
    };
    if !block_structs.contains(&push_type) {
        return None;
    }
    let (push_struct_inst_idx, existing_members) = struct_members.get(&push_type)?.clone();

    // Refuse to mutate `push_type` in place if anything outside `PushConstant` pointers uses it.
    let mut pc_ptr_type_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for (&ptr_id, &(sc, pointee)) in &ptr_types {
        if pointee == push_type {
            if sc != SC_PUSH_CONSTANT {
                return None;
            }
            pc_ptr_type_ids.insert(ptr_id);
        }
    }
    for &(start, end) in &insts[..first_fn_idx] {
        let op = words[start] & 0xFFFF;
        let ops = &words[start + 1..end];
        match op {
            OP_TYPE_STRUCT if ops.first() != Some(&push_type) => {
                if ops[1..].contains(&push_type) {
                    return None;
                }
            }
            OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY if ops.len() >= 2 && ops[1] == push_type => {
                return None;
            }
            OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE if ops[1..].contains(&push_type) => {
                return None;
            }
            OP_VARIABLE if ops.len() >= 3 && pc_ptr_type_ids.contains(&ops[0]) => {
                if ops[1] != pc_var || ops[2] != SC_PUSH_CONSTANT {
                    return None;
                }
            }
            _ => {}
        }
    }

    let is_u32 = |ty: u32| int_types.get(&ty) == Some(&(32, 0));
    let is_uvec2 = |ty: u32| {
        vec_types
            .get(&ty)
            .is_some_and(|&(elem, count)| count == 2 && is_u32(elem))
    };

    let has_trailing_sampler =
        existing_members.len() == va_base + 1 && is_uvec2(existing_members[va_base]);
    let is_empty_root_dummy =
        va_base == 0 && existing_members.len() == 1 && is_u32(existing_members[0]);
    if !has_trailing_sampler && !is_empty_root_dummy && existing_members.len() != va_base {
        return None;
    }

    // Verify member decorations and (when shifting `sampler_table`) confirm its existing offset
    // matches `align_up(va_base_byte_offset, 8)`.
    let old_sampler_idx = u32::try_from(va_base).ok()?;
    let new_sampler_idx = u32::try_from(va_base + need).ok()?;
    let expected_old_sampler_off = if has_trailing_sampler {
        Some(va_base_byte_offset.checked_next_multiple_of(8)?)
    } else {
        None
    };
    let new_sampler_off = if has_trailing_sampler {
        Some(va_end_byte_offset.checked_next_multiple_of(8)?)
    } else {
        None
    };

    let mut seen_old_sampler_off: Option<u32> = None;
    for &(start, end) in &insts[..first_fn_idx] {
        let op = words[start] & 0xFFFF;
        let ops = &words[start + 1..end];
        if op == OP_MEMBER_DECORATE && ops.len() >= 3 && ops[0] == push_type {
            let member = ops[1];
            if (member as usize) >= existing_members.len() {
                return None;
            }
            if has_trailing_sampler && member == old_sampler_idx && ops[2] == DEC_OFFSET {
                if ops.len() != 4 || seen_old_sampler_off.is_some() {
                    return None;
                }
                seen_old_sampler_off = Some(ops[3]);
            }
        }
    }
    if has_trailing_sampler && seen_old_sampler_off != expected_old_sampler_off {
        return None;
    }

    // Inspect function bodies: refuse direct/unsupported uses of `pc_var` when replacing the
    // empty-root dummy or shifting a trailing `sampler_table`.
    let mut access_chain_insts_to_rewrite: Vec<usize> = Vec::new();
    for (pos, &(start, end)) in insts.iter().enumerate().skip(first_fn_idx) {
        let op = words[start] & 0xFFFF;
        let ops = &words[start + 1..end];
        let touches_pc_var = ops.contains(&pc_var);
        let touches_pc_ptr_ty = ops.first().is_some_and(|id| pc_ptr_type_ids.contains(id));
        if touches_pc_ptr_ty {
            return None;
        }
        if !touches_pc_var {
            continue;
        }
        if is_empty_root_dummy {
            return None;
        }
        if has_trailing_sampler {
            if !matches!(op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                || ops.len() < 4
                || ops[2] != pc_var
            {
                return None;
            }
            let &member_idx = const_u32_vals.get(&ops[3])?;
            if member_idx > old_sampler_idx {
                return None;
            }
            if member_idx == old_sampler_idx {
                access_chain_insts_to_rewrite.push(pos);
            }
        }
    }

    // Allocate any needed fresh IDs (`u32` type, `OpConstant u32 (va_base + 8)`).
    let mut next_id = words[3];
    let mut alloc_id = || -> Option<u32> {
        let id = next_id;
        next_id = next_id.checked_add(1)?;
        Some(id)
    };
    let (ty_u32, emit_ty_u32) = match existing_u32_ty {
        Some(id) => (id, false),
        None => (alloc_id()?, true),
    };
    let (new_sampler_const_id, emit_new_sampler_const) =
        if !access_chain_insts_to_rewrite.is_empty() {
            match const_u32_vals
                .iter()
                .find_map(|(&id, &val)| (val == new_sampler_idx).then_some(id))
            {
                Some(existing) => (Some(existing), false),
                None => (Some(alloc_id()?), true),
            }
        } else {
            (None, false)
        };

    // Build the new member list for `OpTypeStruct %push_type`:
    // `[guest..., va_table[8], sampler_table?]`.
    let mut new_members: Vec<u32> =
        Vec::with_capacity(va_base + need + usize::from(has_trailing_sampler));
    if !is_empty_root_dummy {
        new_members.extend_from_slice(&existing_members[..va_base]);
    }
    for _ in 0..need {
        new_members.push(ty_u32);
    }
    if has_trailing_sampler {
        new_members.push(existing_members[va_base]);
    }

    // Rebuild the SPIR-V word stream cleanly in one pass.
    let mut out = Vec::with_capacity(words.len() + need * 5 + 8);
    out.extend_from_slice(&words[..SPIRV_HEADER_WORDS]);
    out[3] = next_id;

    let rewrite_set: std::collections::HashSet<usize> =
        access_chain_insts_to_rewrite.into_iter().collect();

    for (pos, &(start, end)) in insts.iter().enumerate() {
        let op = words[start] & 0xFFFF;
        let ops = &words[start + 1..end];

        if emit_ty_u32 && pos == push_struct_inst_idx {
            out.push((4u32 << 16) | OP_TYPE_INT);
            out.push(ty_u32);
            out.push(32);
            out.push(0);
        }
        if emit_new_sampler_const
            && pos == first_fn_idx
            && let Some(const_id) = new_sampler_const_id
        {
            out.push((4u32 << 16) | OP_CONSTANT);
            out.push(ty_u32);
            out.push(const_id);
            out.push(new_sampler_idx);
        }

        if is_empty_root_dummy
            && ((op == OP_MEMBER_DECORATE
                && ops.len() == 4
                && ops[0] == push_type
                && ops[1] == 0
                && ops[2] == DEC_OFFSET)
                || (op == OP_MEMBER_NAME && ops.len() >= 2 && ops[0] == push_type && ops[1] == 0))
        {
            // Drop stale decoration/name of replaced dummy member 0.
        } else if pos == push_struct_inst_idx {
            let wc = u32::try_from(2 + new_members.len()).ok()?;
            out.push((wc << 16) | OP_TYPE_STRUCT);
            out.push(push_type);
            out.extend_from_slice(&new_members);
        } else if has_trailing_sampler
            && op == OP_MEMBER_DECORATE
            && ops.len() >= 3
            && ops[0] == push_type
            && ops[1] == old_sampler_idx
        {
            out.push(words[start]);
            out.push(ops[0]);
            out.push(new_sampler_idx);
            out.push(ops[2]);
            if ops[2] == DEC_OFFSET {
                out.push(new_sampler_off?);
            } else {
                out.extend_from_slice(&ops[3..]);
            }
        } else if has_trailing_sampler
            && matches!(op, OP_MEMBER_NAME | OP_MEMBER_DECORATE_STRING)
            && ops.len() >= 2
            && ops[0] == push_type
            && ops[1] == old_sampler_idx
        {
            out.push(words[start]);
            out.push(ops[0]);
            out.push(new_sampler_idx);
            out.extend_from_slice(&ops[2..]);
        } else if rewrite_set.contains(&pos)
            && let Some(const_id) = new_sampler_const_id
        {
            out.push(words[start]);
            out.push(ops[0]);
            out.push(ops[1]);
            out.push(ops[2]);
            out.push(const_id);
            out.extend_from_slice(&ops[4..]);
        } else {
            out.extend_from_slice(&words[start..end]);
        }

        if pos == last_annot_idx {
            for i in 0..need {
                let member = u32::try_from(va_base + i).ok()?;
                let off = va_base_byte_offset.checked_add((i as u32) * 4)?;
                out.push((5u32 << 16) | OP_MEMBER_DECORATE);
                out.push(push_type);
                out.push(member);
                out.push(DEC_OFFSET);
                out.push(off);
            }
        }
    }

    Some(out)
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

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ExpectedMember {
        U32,
        UVec2,
        UVec4,
    }

    /// Mirror of `gantry_host::vkhost::roots::RootLayout::members()` for exact regression checks
    /// against `MeshPipelineDesc` / `Fragment` root-field validation.
    fn expected_root_layout_members(
        root_params: &[RootParamMeta],
        has_sampler_table: bool,
    ) -> Vec<(u32, ExpectedMember)> {
        let mut out = Vec::new();
        let mut at = 0u32;
        for param in root_params {
            match param {
                RootParamMeta::Constants { dword_count, .. } => {
                    for d in 0..*dword_count {
                        out.push((4 * (at + d), ExpectedMember::U32));
                    }
                    at += *dword_count;
                }
                RootParamMeta::Cbv { .. }
                | RootParamMeta::Srv { .. }
                | RootParamMeta::Uav { .. }
                | RootParamMeta::ResourceHeap
                | RootParamMeta::SamplerHeap => {
                    at = at.next_multiple_of(4);
                    out.push((4 * at, ExpectedMember::UVec4));
                    at += 4;
                }
                RootParamMeta::Table { ranges, .. } => {
                    let host_ranges = crate::root_sig::coalesce_host_table_ranges(ranges);
                    at = at.next_multiple_of(2);
                    for i in 0..host_ranges.len() as u32 {
                        out.push((4 * (at + 2 * i), ExpectedMember::UVec2));
                    }
                    at += 2 * host_ranges.len() as u32;
                }
            }
        }
        if has_sampler_table {
            at = at.next_multiple_of(2);
            out.push((4 * at, ExpectedMember::UVec2));
        }
        if out.is_empty() {
            out.push((0, ExpectedMember::U32));
        }
        out
    }

    /// Mirror of `gantry_host::vkhost::shaders::scan` push-block extraction.
    fn extract_push_block_members(words: &[u32]) -> Vec<Option<Vec<(u32, ExpectedMember)>>> {
        let mut int_types = std::collections::HashMap::new();
        let mut vec_types = std::collections::HashMap::new();
        let mut structs = std::collections::HashMap::new();
        let mut ptrs = std::collections::HashMap::new();
        let mut blocks = std::collections::HashSet::new();
        let mut offsets = std::collections::HashMap::new();
        let mut pc_vars = Vec::new();
        let mut idx = SPIRV_HEADER_WORDS;
        while idx < words.len() {
            let wc = (words[idx] >> 16) as usize;
            let op = words[idx] & 0xFFFF;
            let ops = &words[idx + 1..idx + wc];
            match op {
                OP_FUNCTION => break,
                OP_TYPE_INT => {
                    int_types.insert(ops[0], (ops[1], ops[2]));
                }
                OP_TYPE_VECTOR => {
                    vec_types.insert(ops[0], (ops[1], ops[2]));
                }
                OP_TYPE_STRUCT => {
                    structs.insert(ops[0], ops[1..].to_vec());
                }
                OP_TYPE_POINTER => {
                    ptrs.insert(ops[0], (ops[1], ops[2]));
                }
                OP_DECORATE if ops.len() >= 2 && ops[1] == DEC_BLOCK => {
                    blocks.insert(ops[0]);
                }
                OP_MEMBER_DECORATE if ops.len() == 4 && ops[2] == DEC_OFFSET => {
                    offsets.insert((ops[0], ops[1]), ops[3]);
                }
                OP_VARIABLE if ops.len() >= 3 && ops[2] == SC_PUSH_CONSTANT => {
                    pc_vars.push(ops[0]);
                }
                _ => {}
            }
            idx += wc;
        }
        let classify = |ty: u32| -> Option<ExpectedMember> {
            if int_types.get(&ty) == Some(&(32, 0)) {
                return Some(ExpectedMember::U32);
            }
            let &(elem, count) = vec_types.get(&ty)?;
            if int_types.get(&elem) != Some(&(32, 0)) {
                return None;
            }
            match count {
                2 => Some(ExpectedMember::UVec2),
                4 => Some(ExpectedMember::UVec4),
                _ => None,
            }
        };
        pc_vars
            .into_iter()
            .map(|ptr_ty| {
                let &(SC_PUSH_CONSTANT, block) = ptrs.get(&ptr_ty)? else {
                    return None;
                };
                if !blocks.contains(&block) {
                    return None;
                }
                let members = structs.get(&block)?;
                members
                    .iter()
                    .enumerate()
                    .map(|(i, &ty)| Some((*offsets.get(&(block, i as u32))?, classify(ty)?)))
                    .collect()
            })
            .collect()
    }

    /// Build a minimal valid `Fragment` SPIR-V 1.3 module whose `PushConstant` block matches
    /// `root_params` (+ optional trailing `sampler_table` `uvec2`). When `has_sampler_table` is
    /// true, emits an `OpAccessChain` loading `sampler_table` AND reuses that same `OpConstant`
    /// in an unrelated `OpIAdd` to prove the constant value is never mutated in place.
    fn build_fragment_with_push_block(
        root_params: &[RootParamMeta],
        has_sampler_table: bool,
        with_member_name: bool,
    ) -> Vec<u32> {
        let members = expected_root_layout_members(root_params, has_sampler_table);
        let guest_member_count = count_guest_root_block_members(root_params);
        let mut w = vec![SPIRV_MAGIC, 0x0001_0300, 0, 128, 0];
        const OP_EXECUTION_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
        const OP_I_ADD: u32 = 128;
        emit_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
        emit_inst(
            &mut w,
            OP_MEMORY_MODEL,
            &[0 /* Logical */, MEM_MODEL_GLSL450],
        );
        let main_fn = 1u32;
        let mut ep = vec![EXEC_MODEL_FRAGMENT, main_fn];
        ep.extend(emit_str_words("main"));
        emit_inst(&mut w, OP_ENTRY_POINT, &ep);
        emit_inst(
            &mut w,
            OP_EXECUTION_MODE,
            &[main_fn, OP_EXECUTION_MODE_ORIGIN_UPPER_LEFT],
        );

        let ty_root = 6u32;
        if with_member_name && has_sampler_table {
            let mut mn = vec![ty_root, guest_member_count as u32];
            mn.extend(emit_str_words("sampler_table"));
            emit_inst(&mut w, OP_MEMBER_NAME, &mn);
        }
        emit_inst(&mut w, OP_DECORATE, &[ty_root, DEC_BLOCK]);
        for (i, &(off, _)) in members.iter().enumerate() {
            emit_inst(
                &mut w,
                OP_MEMBER_DECORATE,
                &[ty_root, i as u32, DEC_OFFSET, off],
            );
        }

        let ty_void = 10u32;
        let ty_fn = 11u32;
        let ty_u32 = 12u32;
        let ty_v2 = 13u32;
        let ty_v4 = 14u32;
        let ty_ptr_root = 15u32;
        let ty_ptr_v2 = 16u32;
        emit_inst(&mut w, OP_TYPE_VOID, &[ty_void]);
        emit_inst(&mut w, OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
        emit_inst(&mut w, OP_TYPE_INT, &[ty_u32, 32, 0]);
        emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v2, ty_u32, 2]);
        emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v4, ty_u32, 4]);
        let mut st_ops = vec![ty_root];
        for &(_, kind) in &members {
            st_ops.push(match kind {
                ExpectedMember::U32 => ty_u32,
                ExpectedMember::UVec2 => ty_v2,
                ExpectedMember::UVec4 => ty_v4,
            });
        }
        emit_inst(&mut w, OP_TYPE_STRUCT, &st_ops);
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ty_ptr_root, SC_PUSH_CONSTANT, ty_root],
        );
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ty_ptr_v2, SC_PUSH_CONSTANT, ty_v2],
        );

        let c_sampler_idx = 20u32;
        if has_sampler_table {
            emit_inst(
                &mut w,
                OP_CONSTANT,
                &[ty_u32, c_sampler_idx, guest_member_count as u32],
            );
        }
        let pc_var = 30u32;
        emit_inst(
            &mut w,
            OP_VARIABLE,
            &[ty_ptr_root, pc_var, SC_PUSH_CONSTANT],
        );

        emit_inst(&mut w, OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
        emit_inst(&mut w, OP_LABEL, &[40]);
        if has_sampler_table {
            emit_inst(
                &mut w,
                OP_ACCESS_CHAIN,
                &[ty_ptr_v2, 41, pc_var, c_sampler_idx],
            );
            emit_inst(&mut w, OP_LOAD, &[ty_v2, 42, 41]);
            // Reuse `c_sampler_idx` in an unrelated instruction to verify we never mutate it.
            emit_inst(
                &mut w,
                OP_I_ADD,
                &[ty_u32, 43, c_sampler_idx, c_sampler_idx],
            );
        }
        emit_inst(&mut w, OP_RETURN, &[]);
        emit_inst(&mut w, OP_FUNCTION_END, &[]);
        w
    }

    #[test]
    fn mesh_and_fragment_va_rewrite_match_augmented_root_layout_members() {
        let params = sample_root_params();
        let rs_meta = crate::root_sig::NyrsRootSignature {
            parameters: params.clone(),
            static_samplers: Vec::new(),
        };
        let (va_rs_meta, va_param) = rs_meta.with_appended_va_table_param();
        assert_eq!(va_param, params.len() as u32);
        let expected = expected_root_layout_members(&va_rs_meta.parameters, false);

        // Mesh stage rewritten by `rewrite_fssm_mesh_va_table`.
        let ms_in = build_unrooted_psb_module(EXEC_MODEL_MESH_EXT, false, false);
        let FssmVaRewriteOutcome::Rewritten { words: ms_out, .. } =
            rewrite_fssm_mesh_va_table(&ms_in, &params)
        else {
            panic!("expected mesh rewrite");
        };
        assert_eq!(
            extract_push_block_members(&ms_out),
            vec![Some(expected.clone())]
        );

        // Paired fragment stage BEFORE augmentation mismatches `va_rs_meta` (reproduces Pass 8 bug).
        let ps_in = build_fragment_with_push_block(&params, false, false);
        assert_ne!(
            extract_push_block_members(&ps_in),
            vec![Some(expected.clone())]
        );

        // Paired fragment stage AFTER augmentation matches `va_rs_meta` member-for-member.
        let ps_out = augment_fragment_va_table_push_block(&ps_in, &params)
            .expect("fragment va-table push-block augmentation");
        assert_eq!(
            extract_push_block_members(&ps_out),
            vec![Some(expected.clone())]
        );
        validate_spirv_if_available("augmented_fragment_no_sampler", &ps_out);

        // Synthesized empty fragment shader (depth-only mesh PSO) matches `va_rs_meta` too.
        let empty_ps_in = crate::device::synthesize_empty_fragment_spirv(&rs_meta, false);
        let empty_ps_out = augment_fragment_va_table_push_block(&empty_ps_in, &params)
            .expect("empty fragment va-table push-block augmentation");
        assert_eq!(
            extract_push_block_members(&empty_ps_out),
            vec![Some(expected)]
        );
        validate_spirv_if_available("augmented_empty_fragment", &empty_ps_out);
    }

    #[test]
    fn fragment_va_push_block_shifts_trailing_sampler_table_and_preserves_const() {
        // Odd dword count (`Constants(1)`) exercises alignment padding before `sampler_table`:
        // guest `[0]`, va_table `[4..32]`, sampler_table aligned from `8` -> `40`.
        let params = vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        }];
        let rs_meta = crate::root_sig::NyrsRootSignature {
            parameters: params.clone(),
            static_samplers: Vec::new(),
        };
        let (va_rs_meta, _) = rs_meta.with_appended_va_table_param();
        let expected = expected_root_layout_members(&va_rs_meta.parameters, true);

        let ps_in = build_fragment_with_push_block(&params, true, true);
        let ps_out = augment_fragment_va_table_push_block(&ps_in, &params)
            .expect("fragment augmentation with odd-aligned sampler_table");
        assert_eq!(
            extract_push_block_members(&ps_out),
            vec![Some(expected.clone())]
        );
        validate_spirv_if_available("augmented_fragment_odd_sampler", &ps_out);

        // Verify the original `OpConstant` (ID 20) still holds `1`, the `OpAccessChain` uses a
        // fresh constant holding `9` (`1 + 8`), and `OpMemberName` shifted to member `9`.
        const OP_I_ADD: u32 = 128;
        let mut idx = SPIRV_HEADER_WORDS;
        let mut consts = std::collections::HashMap::new();
        let mut ac_idx_id = None;
        let mut add_uses_20 = false;
        let mut member_name_idx = None;
        while idx < ps_out.len() {
            let wc = (ps_out[idx] >> 16) as usize;
            let op = ps_out[idx] & 0xFFFF;
            let ops = &ps_out[idx + 1..idx + wc];
            match op {
                OP_CONSTANT if ops.len() == 3 => {
                    consts.insert(ops[1], ops[2]);
                }
                OP_ACCESS_CHAIN if ops.len() >= 4 => {
                    ac_idx_id = Some(ops[3]);
                }
                OP_I_ADD if ops.len() == 4 => {
                    add_uses_20 = ops[2] == 20 && ops[3] == 20;
                }
                OP_MEMBER_NAME if ops.len() >= 2 && ops[0] == 6 => {
                    member_name_idx = Some(ops[1]);
                }
                _ => {}
            }
            idx += wc;
        }
        assert_eq!(consts.get(&20), Some(&1));
        let new_ac_id = ac_idx_id.expect("access chain");
        assert_ne!(new_ac_id, 20);
        assert_eq!(consts.get(&new_ac_id), Some(&9));
        assert!(add_uses_20);
        assert_eq!(member_name_idx, Some(9));

        // Synthesized empty fragment with trailing sampler table also matches.
        let empty_ps_in = crate::device::synthesize_empty_fragment_spirv(&rs_meta, true);
        let empty_ps_out = augment_fragment_va_table_push_block(&empty_ps_in, &params)
            .expect("empty fragment with sampler table");
        assert_eq!(
            extract_push_block_members(&empty_ps_out),
            vec![Some(expected)]
        );
        validate_spirv_if_available("augmented_empty_fragment_sampler", &empty_ps_out);
    }

    #[test]
    fn fragment_va_push_block_handles_empty_root_sig_with_and_without_sampler_table() {
        let rs_meta = crate::root_sig::NyrsRootSignature {
            parameters: Vec::new(),
            static_samplers: Vec::new(),
        };
        let (va_rs_meta, _) = rs_meta.with_appended_va_table_param();

        for has_sampler in [false, true] {
            let expected = expected_root_layout_members(&va_rs_meta.parameters, has_sampler);
            let ps_in = build_fragment_with_push_block(&[], has_sampler, has_sampler);
            let ps_out = augment_fragment_va_table_push_block(&ps_in, &[])
                .expect("empty root sig fragment augmentation");
            assert_eq!(extract_push_block_members(&ps_out), vec![Some(expected)]);
            validate_spirv_if_available(
                if has_sampler {
                    "augmented_empty_rs_sampler"
                } else {
                    "augmented_empty_rs_no_sampler"
                },
                &ps_out,
            );
        }
    }

    #[test]
    fn fragment_va_push_block_fails_closed_on_invalid_shapes() {
        let params = sample_root_params();
        assert!(augment_fragment_va_table_push_block(&[0u32; 3], &params).is_none());

        // Mismatched root params length (struct has 2 guest members, root_params has 1).
        let ps = build_fragment_with_push_block(&params, false, false);
        assert!(augment_fragment_va_table_push_block(&ps, &params[..1]).is_none());

        // Wrong existing `sampler_table` offset decoration.
        let one_const = vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        }];
        let mut bad_off = build_fragment_with_push_block(&one_const, true, false);
        let mut idx = SPIRV_HEADER_WORDS;
        while idx < bad_off.len() {
            let wc = (bad_off[idx] >> 16) as usize;
            if (bad_off[idx] & 0xFFFF) == OP_MEMBER_DECORATE
                && wc == 5
                && bad_off[idx + 1] == 6
                && bad_off[idx + 2] == 1
                && bad_off[idx + 3] == DEC_OFFSET
            {
                bad_off[idx + 4] = 4; // should be 8
            }
            idx += wc;
        }
        assert!(augment_fragment_va_table_push_block(&bad_off, &one_const).is_none());

        // Non-PushConstant `OpTypePointer` aliasing `push_type`.
        let mut shared_ptr = build_fragment_with_push_block(&params, false, false);
        let mut idx = SPIRV_HEADER_WORDS;
        while idx < shared_ptr.len() {
            let wc = (shared_ptr[idx] >> 16) as usize;
            if (shared_ptr[idx] & 0xFFFF) == OP_TYPE_POINTER
                && shared_ptr[idx + 2] == SC_PUSH_CONSTANT
                && shared_ptr[idx + 3] == 6
            {
                let mut extra = Vec::new();
                emit_inst(&mut extra, OP_TYPE_POINTER, &[99, 2 /* Uniform */, 6]);
                shared_ptr.splice(idx..idx, extra);
                break;
            }
            idx += wc;
        }
        assert!(augment_fragment_va_table_push_block(&shared_ptr, &params).is_none());

        // Whole-struct `OpLoad` on `pc_var` when shifting `sampler_table`.
        let mut whole_load = build_fragment_with_push_block(&one_const, true, false);
        let mut idx = SPIRV_HEADER_WORDS;
        while idx < whole_load.len() {
            let wc = (whole_load[idx] >> 16) as usize;
            if (whole_load[idx] & 0xFFFF) == OP_RETURN {
                let mut extra = Vec::new();
                emit_inst(&mut extra, OP_LOAD, &[6, 98, 30]);
                whole_load.splice(idx..idx, extra);
                break;
            }
            idx += wc;
        }
        assert!(augment_fragment_va_table_push_block(&whole_load, &one_const).is_none());
    }

    fn spirv_words_to_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn translate_mesh_rewrites_both_mesh_and_fragment_to_match_augmented_root_sig() {
        use std::collections::HashMap;
        use std::sync::{Arc, Mutex};

        use gantry_host_api::HostGpu;
        use gantry_host_api::mock::MockHost;
        use gantry_host_api::pipeline::RenderTargetState;
        use gantry_host_api::resource::Format;

        use crate::bytecode_intern::SharedBytecode;
        use crate::host_handle::DeferredHostHandleReaper;
        use crate::mesh_translation::{
            MeshMaterializerContext, PendingMeshTranslation, translate_mesh,
        };
        use crate::root_sig::NyrsRootSignature;
        use crate::shader::ShaderCache;

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
        let cache = Arc::new(ShaderCache::new());
        let inline_rs_cache = Arc::new(Mutex::new(HashMap::new()));

        let params = sample_root_params();
        let rs_meta = NyrsRootSignature {
            parameters: params.clone(),
            static_samplers: Vec::new(),
        };
        let (va_rs_meta, va_param_idx) = rs_meta.with_appended_va_table_param();
        let expected_va_members = expected_root_layout_members(&va_rs_meta.parameters, false);
        let base_rs =
            crate::root_sig_host::create_on_host(&rs_meta, &*host).expect("base root sig");

        let ms_in = build_unrooted_psb_module(EXEC_MODEL_MESH_EXT, false, false);
        let ps_in = build_fragment_with_push_block(&params, false, false);
        let ms_bytes = SharedBytecode::from(&spirv_words_to_bytes(&ms_in)[..]);
        let ps_bytes = SharedBytecode::from(&spirv_words_to_bytes(&ps_in)[..]);

        let ctx = MeshMaterializerContext {
            shader_cache: Arc::clone(&cache),
            host: Arc::clone(&host),
            reaper: Arc::clone(&reaper),
            inline_sampler_root_sigs: Arc::clone(&inline_rs_cache),
        };
        let rts = vec![RenderTargetState::new(Format::R8G8B8A8Unorm)];

        // Case 1: paired unrooted MeshEXT + Fragment.
        let paired = translate_mesh(
            &PendingMeshTranslation {
                mem_charge: Default::default(),
                ms_bytes: ms_bytes.clone(),
                ps_bytes: Some(ps_bytes.clone()),
                rs_meta: rs_meta.clone(),
                render_targets: rts.clone(),
                ctx: ctx.clone(),
            },
            base_rs,
            None,
            0,
            None,
        )
        .expect("translate paired mesh PSO");
        assert_ne!(paired.root_signature, base_rs);
        assert!(paired.owned_root_signature.is_some());
        let paired_va = paired.va_table_meta.expect("va_table_meta");
        assert!(paired_va.uses_va_translated_bda);
        assert_eq!(paired_va.va_table_root_param, Some(va_param_idx));
        assert_eq!(
            extract_push_block_members(&paired.ms_words.words().expect("words")),
            vec![Some(expected_va_members.clone())]
        );
        assert_eq!(
            extract_push_block_members(&paired.ps_words.words().expect("words")),
            vec![Some(expected_va_members.clone())]
        );
        validate_spirv_if_available(
            "translate_mesh_paired_ms",
            &paired.ms_words.words().expect("words"),
        );
        validate_spirv_if_available(
            "translate_mesh_paired_ps",
            &paired.ps_words.words().expect("words"),
        );

        // Case 2: depth-only unrooted MeshEXT (synthesized empty Fragment stage).
        let depth_only = translate_mesh(
            &PendingMeshTranslation {
                mem_charge: Default::default(),
                ms_bytes: ms_bytes.clone(),
                ps_bytes: None,
                rs_meta: rs_meta.clone(),
                render_targets: Vec::new(),
                ctx: ctx.clone(),
            },
            base_rs,
            None,
            0,
            None,
        )
        .expect("translate depth-only mesh PSO");
        assert_ne!(depth_only.root_signature, base_rs);
        let depth_va = depth_only.va_table_meta.expect("va_table_meta");
        assert!(depth_va.uses_va_translated_bda);
        assert_eq!(depth_va.va_table_root_param, Some(va_param_idx));
        assert_eq!(
            extract_push_block_members(&depth_only.ms_words.words().expect("words")),
            vec![Some(expected_va_members.clone())]
        );
        assert_eq!(
            extract_push_block_members(&depth_only.ps_words.words().expect("words")),
            vec![Some(expected_va_members)]
        );
        validate_spirv_if_available(
            "translate_mesh_depth_only_ps",
            &depth_only.ps_words.words().expect("words"),
        );

        // Case 3: fail-closed when the paired fragment push block cannot be augmented.
        let bad_ps = build_fragment_with_push_block(&params[..1], false, false);
        let failed_closed = translate_mesh(
            &PendingMeshTranslation {
                mem_charge: Default::default(),
                ms_bytes,
                ps_bytes: Some(spirv_words_to_bytes(&bad_ps)[..].into()),
                rs_meta,
                render_targets: rts,
                ctx,
            },
            base_rs,
            None,
            0,
            None,
        )
        .expect("translate_mesh should fail closed without error");
        assert_eq!(failed_closed.root_signature, base_rs);
        let failed_va = failed_closed.va_table_meta.expect("va_table_meta");
        assert!(!failed_va.uses_va_translated_bda);
        assert_eq!(failed_va.va_table_root_param, None);
        assert_eq!(*failed_closed.ms_words.words().expect("words"), ms_in);
        assert_eq!(*failed_closed.ps_words.words().expect("words"), bad_ps);
    }
}
