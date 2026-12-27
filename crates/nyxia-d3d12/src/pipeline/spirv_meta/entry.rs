use std::collections::HashMap;

use super::parse::parse_spirv_module_for_meta;
use super::psb_analysis::{SpirvPsbFlags, analyze_psb_in_entries};
use crate::root_sig::RootParamMeta;

/// BDA/PSB guard flags of a graphics-family (mesh) pipeline, unioned over its stage modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphicsSpirvMeta {
    /// Whether any stage converts an unrooted address to a `PhysicalStorageBuffer` pointer.
    pub uses_unrooted_bda: bool,
    /// Whether any stage performs a non-PSB -> `PhysicalStorageBuffer` `OpBitcast` that lacks an
    /// exact `#715` bounds guard, reaches an untracked/escaping consumer, or failed convergence.
    /// Always skipped on Xbox command lists.
    pub uses_unguarded_psb_bitcast: bool,
    /// Whether `!uses_unguarded_psb_bitcast` and at least one stage's `#715`-guarded PSB bitcast
    /// reaches a proven mutating memory operation (`OpStore` dest, `OpCopyMemory*` dest, or
    /// mutating `OpAtomic*`). Admitted on Xbox when no bound root descriptor exposes an unclamped
    /// UMA slab remainder.
    pub uses_guarded_mutating_psb_bitcast: bool,
    /// Legacy union (`uses_unguarded_psb_bitcast || uses_guarded_mutating_psb_bitcast`).
    pub uses_unbounded_psb_bitcast: bool,
    /// Bitmask of guest root descriptor parameters (`0..64`) that may flow into a mutating PSB
    /// sink across any stage (including when `uses_unguarded_psb_bitcast` dominates).
    pub mutating_root_param_mask: u64,
    /// `true` when any stage's mutating PSB sink may derive from an unknown/untracked root, when
    /// `root_params` is absent, or when metadata is unavailable.
    pub mutating_unknown_root: bool,
    /// `true` when any stage's mutating PSB sink may derive from a verified `#935` VA-table helper
    /// call (`va_guarded_ids` / `va_guarded_convert_ids`).
    pub mutating_va_translated: bool,
}

impl Default for GraphicsSpirvMeta {
    fn default() -> Self {
        Self {
            uses_unrooted_bda: false,
            uses_unguarded_psb_bitcast: false,
            uses_guarded_mutating_psb_bitcast: false,
            uses_unbounded_psb_bitcast: false,
            mutating_root_param_mask: 0,
            mutating_unknown_root: true,
            mutating_va_translated: false,
        }
    }
}

/// Parsed compute-pipeline metadata scanned directly from compiled SPIR-V words.
///
/// Scanning lives in `pipeline.rs` (outside `TRANSLATOR_FILES`) so persistent
/// shader-cache fingerprints remain unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeSpirvMeta {
    /// Declared compute workgroup dimensions (`LocalSize` / resolved `LocalSizeId`),
    /// guaranteed non-zero per axis (`[1, 1, 1]` when absent, unresolvable, or invalid).
    pub workgroup_size: [u32; 3],
    /// `true` when the `"main"` `GLCompute` entry point (directly or via helper functions)
    /// converts an unrooted address — one not anchored to a host-translated `PushConstant`
    /// `uvec4`/`uvec2` root descriptor, table, heap, or 1-hop descriptor-table/heap V# load — to
    /// a `PhysicalStorageBuffer` (`5349`) pointer via `OpConvertUToPtr` or `OpBitcast`.
    ///
    /// Distinguishes shaders performing raw-guest-VA / second-order BDA dereferences (e.g.
    /// `global_load_*` / `xbox.global_load_*` using addresses loaded from guest buffer memory or
    /// `u32` root constants) from non-BDA shaders whose translators declare unused
    /// `PhysicalStorageBuffer` pointer types or dereference host-translated root descriptors and
    /// 1-hop descriptor-table/heap entries.
    pub uses_unrooted_bda: bool,
    /// `true` when `!uses_unrooted_bda && !uses_unguarded_psb_bitcast` and every non-rooted
    /// `PhysicalStorageBuffer` conversion reachable from `"main"` is structurally proven guarded
    /// by a verified `#934`/`#935` VA->BDA translation helper anchored to the appended private
    /// VA-table root constants.
    pub uses_va_translated_bda: bool,
    /// `true` ONLY when `uses_va_translated_bda` is `true` AND `#935`'s structural verifier
    /// (`va_table_guard`) verified at least one guarded BVH VA-translation hook
    /// (`(u64, u32) -> u64` delegating to a verified VA-table helper and guarding read-only
    /// `OpConvertUToPtr` loads via `translated_addr != 0`, never by debug name).
    ///
    /// Cleanly separates VA builders/refits (`uses_va_translated_bda && !uses_bvh_software_traversal`)
    /// from software BVH traversal passes (`uses_va_translated_bda && uses_bvh_software_traversal`).
    pub uses_bvh_software_traversal: bool,
    /// Appended private root-parameter index carrying the 8-dword `VaTableHeader` push-constant
    /// payload (`Some(guest_root_params.len() as u32)`) whenever `uses_va_translated_bda` is
    /// `true`; `None` otherwise.
    pub va_table_root_param: Option<u32>,
    /// Appended private root-parameter index carrying the 2-dword `#1019` software BVH telemetry
    /// counter BDA (`[lo, hi]`) when compiled with `BvhTelemetry::CountersAt`; `None` otherwise.
    ///
    /// Placed immediately after `va_table_root_param` when VA translation is active, or directly
    /// after guest root parameters otherwise.
    pub bvh_telemetry_root_param: Option<u32>,
    /// `true` when any function reachable from `"main"` executes a non-PSB ->
    /// `PhysicalStorageBuffer` (`5349`) `OpBitcast` that lacks an exact `#715` overflow-safe V#
    /// byte-size bounds check, reaches an untracked/escaping consumer, or fails taint convergence.
    /// Always skipped on Xbox command lists.
    pub uses_unguarded_psb_bitcast: bool,
    /// `true` when `!uses_unguarded_psb_bitcast` and at least one `#715`-guarded PSB bitcast
    /// reachable from `"main"` reaches a proven mutating memory operation (`OpStore` dest,
    /// `OpCopyMemory*` dest, or mutating `OpAtomic*`). Admitted on Xbox when every bound root
    /// descriptor is logically bounded (no unclamped UMA slab remainder).
    pub uses_guarded_mutating_psb_bitcast: bool,
    /// Legacy union (`uses_unguarded_psb_bitcast || uses_guarded_mutating_psb_bitcast`).
    pub uses_unbounded_psb_bitcast: bool,
    /// Bitmask of guest root descriptor parameters (`0..64`) that may flow into a mutating PSB
    /// sink (`OpStore` dest, `OpCopyMemory*` dest, or mutating `OpAtomic*`).
    pub mutating_root_param_mask: u64,
    /// `true` when any mutating PSB sink may derive from an unknown/untracked root, when
    /// `root_params` is absent, or when metadata is unavailable.
    pub mutating_unknown_root: bool,
    /// `true` when any mutating PSB sink may derive from a verified `#935` VA-table helper call
    /// (`va_guarded_ids` / `va_guarded_convert_ids`).
    pub mutating_va_translated: bool,
}

impl Default for ComputeSpirvMeta {
    fn default() -> Self {
        Self {
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: false,
            uses_va_translated_bda: false,
            uses_bvh_software_traversal: false,
            va_table_root_param: None,
            bvh_telemetry_root_param: None,
            uses_unguarded_psb_bitcast: false,
            uses_guarded_mutating_psb_bitcast: false,
            uses_unbounded_psb_bitcast: false,
            mutating_root_param_mask: 0,
            mutating_unknown_root: true,
            mutating_va_translated: false,
        }
    }
}

/// Normalize a workgroup size triple, falling back to `[1, 1, 1]` if any axis is zero.
#[inline]
#[must_use]
pub(crate) const fn sanitize_workgroup_size(size: [u32; 3]) -> [u32; 3] {
    if size[0] == 0 || size[1] == 0 || size[2] == 0 {
        [1, 1, 1]
    } else {
        size
    }
}

fn resolve_local_size_id(
    ids: [u32; 3],
    int32_types: &HashMap<u32, u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
) -> Option<[u32; 3]> {
    let mut out = [0u32; 3];
    for (slot, id) in out.iter_mut().zip(ids) {
        let &(ty_id, raw) = const_u32_words.get(&id)?;
        let &signedness = int32_types.get(&ty_id)?;
        let val = match signedness {
            0 => raw,
            1 => u32::try_from(raw as i32).ok()?,
            _ => return None,
        };
        if val == 0 {
            return None;
        }
        *slot = val;
    }
    Some(out)
}

/// Scan compiled compute SPIR-V `words` for the `"main"` `GLCompute` entry point's
/// workgroup size (`OpExecutionMode LocalSize` or constant-resolved
/// `OpExecutionModeId LocalSizeId`) and whether it performs unrooted
/// `PhysicalStorageBuffer` (`5349`) BDA pointer conversions.
///
/// Forwards to [`parse_compute_spirv_meta_with_roots`] with `root_params = None` (treating every
/// `PushConstant` `uvec4` member as `BufferRooted` and every `uvec2` member as `TableRooted`).
/// Fails closed to [`ComputeSpirvMeta::default`] (`workgroup_size = [1, 1, 1]`,
/// `uses_unrooted_bda = false`) on malformed or truncated SPIR-V.
#[must_use]
pub fn parse_compute_spirv_meta(words: &[u32]) -> ComputeSpirvMeta {
    parse_compute_spirv_meta_with_roots(words, None)
}

/// Scan compiled compute SPIR-V `words` with optional root-signature parameter metadata so
/// `RootParamMeta::ResourceHeap` and `RootParamMeta::SamplerHeap` `uvec4` `PushConstant` members
/// are classified as `TableRooted` while root descriptors (`Cbv`/`Srv`/`Uav`) stay `BufferRooted`.
///
/// Fails closed to [`ComputeSpirvMeta::default`] on malformed or truncated SPIR-V.
#[must_use]
pub fn parse_compute_spirv_meta_with_roots(
    words: &[u32],
    root_params: Option<&[RootParamMeta]>,
) -> ComputeSpirvMeta {
    const EXEC_MODEL_GL_COMPUTE: u32 = 5;

    let Some(parsed) = parse_spirv_module_for_meta(words) else {
        return ComputeSpirvMeta::default();
    };

    let main_entry_id = parsed
        .main_entries
        .iter()
        .find_map(|&(model, id)| (model == EXEC_MODEL_GL_COMPUTE).then_some(id));

    let workgroup_size = if let Some(entry_id) = main_entry_id {
        if let Some(&(_, dims)) = parsed.local_sizes.iter().find(|&&(id, _)| id == entry_id) {
            sanitize_workgroup_size(dims)
        } else if let Some(&(_, id_dims)) = parsed
            .local_size_ids
            .iter()
            .find(|&&(id, _)| id == entry_id)
        {
            resolve_local_size_id(id_dims, &parsed.int32_types, &parsed.const_u32_words)
                .map(sanitize_workgroup_size)
                .unwrap_or([1, 1, 1])
        } else {
            [1, 1, 1]
        }
    } else {
        [1, 1, 1]
    };

    let psb_flags = main_entry_id.map_or_else(SpirvPsbFlags::default, |entry_id| {
        analyze_psb_in_entries(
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
            root_params,
        )
    });

    let va_table_root_param = psb_flags
        .uses_va_translated_bda
        .then(|| root_params.and_then(|p| u32::try_from(p.len()).ok()))
        .flatten();
    let uses_va_translated_bda = va_table_root_param.is_some();
    let uses_bvh_software_traversal =
        uses_va_translated_bda && psb_flags.uses_bvh_software_traversal;
    let bvh_telemetry_root_param = psb_flags
        .uses_bvh_telemetry
        .then(|| {
            root_params.and_then(|p| {
                let idx = p.len() + usize::from(uses_va_translated_bda);
                u32::try_from(idx).ok()
            })
        })
        .flatten();

    let mut mutating_root_param_mask = psb_flags.mutating_root_param_mask;
    let mut mutating_unknown_root = psb_flags.mutating_unknown_root;
    let mut mutating_va_translated = psb_flags.mutating_va_translated;
    if psb_flags.uses_guarded_mutating_psb_bitcast
        && (root_params.is_none()
            || (mutating_root_param_mask == 0 && !mutating_unknown_root && !mutating_va_translated))
    {
        mutating_root_param_mask = 0;
        mutating_unknown_root = true;
        mutating_va_translated = false;
    }

    ComputeSpirvMeta {
        workgroup_size,
        uses_unrooted_bda: psb_flags.uses_unrooted_bda,
        uses_va_translated_bda,
        uses_bvh_software_traversal,
        va_table_root_param,
        bvh_telemetry_root_param,
        uses_unguarded_psb_bitcast: psb_flags.uses_unguarded_psb_bitcast,
        uses_guarded_mutating_psb_bitcast: psb_flags.uses_guarded_mutating_psb_bitcast,
        uses_unbounded_psb_bitcast: psb_flags.uses_unbounded_psb_bitcast,
        mutating_root_param_mask,
        mutating_unknown_root,
        mutating_va_translated,
    }
}

/// Union of the BDA/PSB guard flags over every stage module of a graphics-family pipeline
/// (vertex/mesh plus fragment), scanned with the pipeline's base root-signature layout.
///
/// Lives in `pipeline.rs` (outside `TRANSLATOR_FILES`). Deferred mesh PSOs (#783) compute it
/// inside their single-flight translation, before the first bind completes.
#[must_use]
pub(crate) fn parse_graphics_spirv_meta_with_roots(
    stage_words: &[&[u32]],
    root_params: Option<&[RootParamMeta]>,
) -> GraphicsSpirvMeta {
    let mut meta = GraphicsSpirvMeta {
        mutating_root_param_mask: 0,
        mutating_unknown_root: false,
        mutating_va_translated: false,
        ..GraphicsSpirvMeta::default()
    };
    for words in stage_words {
        let flags = parse_spirv_psb_flags(words, root_params);
        meta.uses_unrooted_bda |= flags.uses_unrooted_bda;
        meta.uses_unguarded_psb_bitcast |= flags.uses_unguarded_psb_bitcast;
        meta.uses_guarded_mutating_psb_bitcast |= flags.uses_guarded_mutating_psb_bitcast;
        meta.mutating_root_param_mask |= flags.mutating_root_param_mask;
        meta.mutating_unknown_root |= flags.mutating_unknown_root;
        meta.mutating_va_translated |= flags.mutating_va_translated;
    }
    if meta.uses_unguarded_psb_bitcast {
        meta.uses_guarded_mutating_psb_bitcast = false;
    }
    if meta.uses_guarded_mutating_psb_bitcast
        && (root_params.is_none()
            || (meta.mutating_root_param_mask == 0
                && !meta.mutating_unknown_root
                && !meta.mutating_va_translated))
    {
        meta.mutating_root_param_mask = 0;
        meta.mutating_unknown_root = true;
        meta.mutating_va_translated = false;
    }
    meta.uses_unbounded_psb_bitcast =
        meta.uses_unguarded_psb_bitcast || meta.uses_guarded_mutating_psb_bitcast;
    meta
}

fn parse_spirv_psb_flags(words: &[u32], root_params: Option<&[RootParamMeta]>) -> SpirvPsbFlags {
    const EXEC_MODEL_VERTEX: u32 = 0;
    const EXEC_MODEL_FRAGMENT: u32 = 4;
    const EXEC_MODEL_GL_COMPUTE: u32 = 5;
    const EXEC_MODEL_MESH_EXT: u32 = 5365;

    let Some(parsed) = parse_spirv_module_for_meta(words) else {
        return SpirvPsbFlags::default();
    };

    let entry_ids: Vec<u32> = parsed
        .main_entries
        .iter()
        .filter_map(|&(model, id)| {
            matches!(
                model,
                EXEC_MODEL_VERTEX
                    | EXEC_MODEL_FRAGMENT
                    | EXEC_MODEL_GL_COMPUTE
                    | EXEC_MODEL_MESH_EXT
            )
            .then_some(id)
        })
        .collect();

    analyze_psb_in_entries(
        words,
        &entry_ids,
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
        root_params,
    )
}

/// Scan compiled SPIR-V `words` across `Vertex` (`0`), `Fragment` (`4`), and `GLCompute` (`5`)
/// `"main"` entry points to determine whether any entry converts an unrooted address to a
/// `PhysicalStorageBuffer` (`5349`) pointer.
///
/// Uses 2-tier host-rooted provenance with optional `root_params` so 1-hop loads from `uvec2`
/// descriptor tables and `ResourceHeap`/`SamplerHeap` `uvec4` roots are classified as
/// `BufferRooted`, while 2-hop buffer pointer chases, root constants, and constants remain
/// `Unrooted`. Fails closed to `false` on malformed or truncated SPIR-V.
#[must_use]
pub fn parse_spirv_unrooted_bda(words: &[u32], root_params: Option<&[RootParamMeta]>) -> bool {
    parse_spirv_psb_flags(words, root_params).uses_unrooted_bda
}

/// Scan compiled SPIR-V `words` across `Vertex` (`0`), `Fragment` (`4`), and `GLCompute` (`5`)
/// `"main"` entry points to determine whether any reachable function executes `OpBitcast`
/// converting a non-`PhysicalStorageBuffer` value directly to a `PhysicalStorageBuffer` (`5349`)
/// pointer type.
///
/// Fails closed to `false` on malformed or truncated SPIR-V.
#[must_use]
pub fn parse_spirv_unbounded_psb_bitcast(words: &[u32]) -> bool {
    parse_spirv_psb_flags(words, None).uses_unbounded_psb_bitcast
}
