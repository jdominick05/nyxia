#![forbid(unsafe_code)]

//! Paired Mesh + Fragment SPIR-V inter-stage interface compaction pass.
//!
//! `gfx10-spv` declares one full `[vec4<f32>; max_vertices]` `Output` array per exported mesh
//! `Location`. When a mesh shader exports 15..17+ per-vertex `Location`s alongside `Position`
//! (and optional `ClipDistance`), Vulkan's *Mesh Shader Output* storage formula
//! (`n_v * 4 * align(m_v, g_v) + n_p * 4 * align(m_p, g_p)`) can exceed the 32,768-byte
//! `maxMeshOutputMemorySize` floor (`VUID-RuntimeSpirv-maxMeshOutputMemorySize-08756`) even when
//! many scalar channels are dead (unread by the paired fragment shader) or unwritten (zero-filled
//! by the mesh store helper).
//!
//! This module compacts the paired `MeshEXT` + `Fragment` inter-stage `Location` interface per
//! PSO (outside `shader.rs`, leaving the persistent `.spvcache` translator fingerprint unchanged):
//!
//! - **Zero-cost fast path (`<= 32,768` bytes):** Scans the `MeshEXT` module's header/declarations
//!   using Vulkan's exact output-memory formula (granularity `1/1`, 32,768-byte floor, counting
//!   `Position`, `PointSize`, `ClipDistance`, `CullDistance`, custom `Location`s, and per-primitive
//!   outputs excluding `Primitive{Point,Line,Triangle}IndicesEXT`). Modules at or below the floor
//!   return `(Cow::Borrowed(ms_words), Cow::Borrowed(ps_words))` immediately without touching
//!   function bodies or `ps_words`.
//! - **Fail-closed paired analysis:** Inventories every use of candidate `Location` variables and
//!   derived access chains in both modules, returning borrowed slices untouched on any unrecognized
//!   shape (`OpCopyMemory`/`OpCopyMemorySized`, dynamic component index, pointer passed as function
//!   argument, `PerPrimitiveEXT`, `Component`, array-typed fragment inputs without `PerVertexKHR`,
//!   a `Location` to be packed that is not `vec4<f32>` (16-bit and integer ones included), a
//!   barycentric built-in declared as a block member, `OpGroupDecorate` on candidate variables,
//!   initializers, or malformed SPIR-V).
//! - **`PerVertexKHR` locations are pinned:** a `Location` that a per-vertex fragment input uses
//!   keeps its number, type and components in both stages; packed variables take the other
//!   numbers. Its element may be any 16- or 32-bit float or integer scalar or vector. The pass
//!   gives up when such an input can span several `Location`s, shares one with another input, or
//!   has no mesh output. A barycentric built-in declared on a variable has no `Location` and does
//!   not affect the pass.
//! - **Dead-output pruning + same-qualifier dense packing:** Live channels are `(old_loc, comp)`
//!   written by MS (recognizing `gfx10-spv`'s zero-fill `OpCompositeConstruct` idiom as well as
//!   direct scalar `OpAccessChain` stores) and read by PS (or empty when `ps_absent`). Live
//!   channels are grouped strictly by equal qualifier-set tuple across **both** MS output
//!   decorations and PS input decorations, packed up to 4 scalars per new `Location`, and rewritten
//!   only when `new_locations_count < old_locations_count` **and** the output-memory formula over
//!   the rewritten mesh module gives at most `32,768` bytes.

mod analyze;
mod header;
mod rewrite;
#[cfg(test)]
mod tests;

#[cfg_attr(not(test), allow(unused_imports))]
pub(crate) use header::mesh_output_memory_bytes;
pub(crate) use rewrite::compact_mesh_fragment_interface;

/// Vulkan minimum `maxMeshOutputMemorySize` conformance floor in bytes.
pub(crate) const MESH_OUTPUT_MEMORY_FLOOR_BYTES: u64 = 32_768;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const MAX_SPIRV_VERSION: u32 = 0x0001_0600;
const HEADER_WORDS: usize = 5;

const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

const EXECUTION_MODE_OUTPUT_VERTICES: u32 = 26;
const EXECUTION_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;

const STORAGE_CLASS_INPUT: u32 = 1;
const STORAGE_CLASS_OUTPUT: u32 = 3;

const BUILTIN_BARY_COORD_KHR: u32 = 5286;
const BUILTIN_BARY_COORD_NO_PERSP_KHR: u32 = 5287;
const BUILTIN_PRIMITIVE_POINT_INDICES_EXT: u32 = 5294;
const BUILTIN_PRIMITIVE_LINE_INDICES_EXT: u32 = 5295;
const BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT: u32 = 5296;

const DECORATION_RELAXED_PRECISION: u32 = 0;
const DECORATION_BUILT_IN: u32 = 11;
const DECORATION_NO_PERSPECTIVE: u32 = 13;
const DECORATION_FLAT: u32 = 14;
const DECORATION_PATCH: u32 = 15;
const DECORATION_CENTROID: u32 = 16;
const DECORATION_SAMPLE: u32 = 17;
const DECORATION_LOCATION: u32 = 30;
const DECORATION_COMPONENT: u32 = 31;
const DECORATION_PER_PRIMITIVE_EXT: u32 = 5271;
const DECORATION_PER_VERTEX_KHR: u32 = 5285;

const OP_NOP: u32 = 0;
const OP_UNDEF: u32 = 1;
const OP_SOURCE_CONTINUED: u32 = 2;
const OP_SOURCE: u32 = 3;
const OP_SOURCE_EXTENSION: u32 = 4;
const OP_NAME: u32 = 5;
const OP_MEMBER_NAME: u32 = 6;
const OP_STRING: u32 = 7;
const OP_LINE: u32 = 8;
const OP_EXTENSION: u32 = 10;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_MATRIX: u32 = 24;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT_TRUE: u32 = 41;
const OP_CONSTANT_FALSE: u32 = 42;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_CONSTANT_SAMPLER: u32 = 45;
const OP_CONSTANT_NULL: u32 = 46;
const OP_SPEC_CONSTANT_TRUE: u32 = 48;
const OP_SPEC_CONSTANT_FALSE: u32 = 49;
const OP_SPEC_CONSTANT: u32 = 50;
const OP_SPEC_CONSTANT_COMPOSITE: u32 = 51;
const OP_SPEC_CONSTANT_OP: u32 = 52;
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
const OP_ARRAY_LENGTH: u32 = 68;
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
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u32 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u32 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u32 = 90;
const OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD: u32 = 91;
const OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD: u32 = 92;
const OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD: u32 = 93;
const OP_IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD: u32 = 94;
const OP_IMAGE_FETCH: u32 = 95;
const OP_IMAGE_GATHER: u32 = 96;
const OP_IMAGE_DREF_GATHER: u32 = 97;
const OP_IMAGE_READ: u32 = 98;
const OP_IMAGE_WRITE: u32 = 99;
const OP_BITCAST: u32 = 124;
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
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u32 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u32 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u32 = 307;
const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u32 = 308;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_IMPLICIT_LOD: u32 = 309;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_EXPLICIT_LOD: u32 = 310;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_IMPLICIT_LOD: u32 = 311;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_EXPLICIT_LOD: u32 = 312;
const OP_IMAGE_SPARSE_FETCH: u32 = 313;
const OP_IMAGE_SPARSE_GATHER: u32 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u32 = 315;
const OP_NO_LINE: u32 = 317;
const OP_IMAGE_SPARSE_READ: u32 = 320;
const OP_MODULE_PROCESSED: u32 = 330;
const OP_EXECUTION_MODE_ID: u32 = 331;
const OP_DECORATE_ID: u32 = 332;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u32 = 342;
const OP_GROUP_NON_UNIFORM_I_ADD: u32 = 349;
const OP_GROUP_NON_UNIFORM_LOGICAL_XOR: u32 = 364;
const OP_TERMINATE_INVOCATION: u32 = 4416;
const OP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5380;
const OP_DECORATE_STRING: u32 = 5632;
const OP_MEMBER_DECORATE_STRING: u32 = 5633;

/// Exact set of interpolation/precision qualifiers on an inter-stage `Location` variable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct InterpQuals(u8);

impl InterpQuals {
    const RELAXED_PRECISION: u8 = 1 << 0;
    const NO_PERSPECTIVE: u8 = 1 << 1;
    const FLAT: u8 = 1 << 2;
    const PATCH: u8 = 1 << 3;
    const CENTROID: u8 = 1 << 4;
    const SAMPLE: u8 = 1 << 5;

    fn try_insert(&mut self, decoration: u32) -> bool {
        let bit = match decoration {
            DECORATION_RELAXED_PRECISION => Self::RELAXED_PRECISION,
            DECORATION_NO_PERSPECTIVE => Self::NO_PERSPECTIVE,
            DECORATION_FLAT => Self::FLAT,
            DECORATION_PATCH => Self::PATCH,
            DECORATION_CENTROID => Self::CENTROID,
            DECORATION_SAMPLE => Self::SAMPLE,
            _ => return false,
        };
        self.0 |= bit;
        true
    }

    fn emit_decorations(self, var_id: u32, out: &mut Vec<u32>) {
        const TABLE: [(u8, u32); 6] = [
            (InterpQuals::RELAXED_PRECISION, DECORATION_RELAXED_PRECISION),
            (InterpQuals::NO_PERSPECTIVE, DECORATION_NO_PERSPECTIVE),
            (InterpQuals::FLAT, DECORATION_FLAT),
            (InterpQuals::PATCH, DECORATION_PATCH),
            (InterpQuals::CENTROID, DECORATION_CENTROID),
            (InterpQuals::SAMPLE, DECORATION_SAMPLE),
        ];
        for (bit, dec) in TABLE {
            if self.0 & bit != 0 {
                out.extend_from_slice(&[encode_word0(3, OP_DECORATE), var_id, dec]);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct InstSpan {
    start: usize,
    len: usize,
    opcode: u32,
}

impl InstSpan {
    #[inline]
    fn operands(self, words: &[u32]) -> &[u32] {
        &words[self.start + 1..self.start + self.len]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpirvType {
    Bool,
    Int { width: u32, signed: bool },
    Float { width: u32 },
    Vector { elem: u32, count: u32 },
    Array { elem: u32, len_const: u32 },
    Pointer { storage: u32, pointee: u32 },
    Struct,
    Other,
}

#[derive(Clone, Copy, Debug)]
struct GlobalVar {
    ptr_ty: u32,
    var_id: u32,
    storage_class: u32,
    has_initializer: bool,
}

#[derive(Clone, Copy, Debug)]
struct MsCandidateVar {
    loc: u32,
    ptr_ty: u32,
    arr_ty: u32,
    quals: InterpQuals,
}

#[derive(Clone, Copy, Debug)]
struct MsV4Ac {
    loc: u32,
    slot_id: u32,
}

#[derive(Clone, Copy, Debug)]
struct MsScalarAc {
    loc: u32,
    slot_id: u32,
    comp: u32,
}

#[derive(Clone, Copy, Debug)]
struct PsCandidateVar {
    loc: u32,
    ptr_ty: u32,
    quals: InterpQuals,
}

#[derive(Clone, Copy, Debug)]
struct PsScalarAc {
    loc: u32,
    comp: u32,
}

#[inline]
const fn encode_word0(word_count: u32, opcode: u32) -> u32 {
    (word_count << 16) | (opcode & 0xFFFF)
}

#[inline]
fn alloc_id(next_id: &mut u32) -> Option<u32> {
    let id = *next_id;
    *next_id = id.checked_add(1)?;
    Some(id)
}

/// Number of 32-bit words consumed by a SPIR-V null-terminated UTF-8 literal string,
/// or `None` if no null terminator exists in `words`.
fn spirv_string_word_len(words: &[u32]) -> Option<usize> {
    for (idx, &word) in words.iter().enumerate() {
        if word.to_le_bytes().contains(&0) {
            return Some(idx + 1);
        }
    }
    None
}

fn validate_spirv_header(words: &[u32]) -> bool {
    words.len() >= HEADER_WORDS
        && words[0] == SPIRV_MAGIC
        && words[1] <= MAX_SPIRV_VERSION
        && (words[1] & 0xFF00_00FF) == 0
        && words[3] != 0
}

fn is_annotation_opcode(opcode: u32) -> bool {
    matches!(
        opcode,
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

/// Frame instructions starting at `start_word`, stopping immediately before the first
/// `OpFunction` if `stop_at_function` is true. Returns `(insts, next_word_offset)`.
fn frame_insts(
    words: &[u32],
    start_word: usize,
    stop_at_function: bool,
) -> Option<(Vec<InstSpan>, usize)> {
    let mut insts = Vec::new();
    let mut at = start_word;
    while at < words.len() {
        let header = words[at];
        let wc = (header >> 16) as usize;
        let end = at.checked_add(wc)?;
        if wc == 0 || end > words.len() {
            return None;
        }
        let opcode = header & 0xFFFF;
        if stop_at_function && opcode == OP_FUNCTION {
            return Some((insts, at));
        }
        insts.push(InstSpan {
            start: at,
            len: wc,
            opcode,
        });
        at = end;
    }
    Some((insts, at))
}

/// Returns `true` if a function-body instruction references any tracked ID in an ID operand slot.
///
/// Literal operand slots (indices in `OpCompositeExtract`/`OpCompositeInsert`/`OpVectorShuffle`,
/// ext-inst opcodes in `OpExtInst`, merge controls, `OpLine` line/col, memory/image operand
/// bitmasks, `OpGroupNonUniform*` group operation literals, etc.) are skipped so numeric literals
/// that happen to equal a tracked ID never cause false positives.
fn function_inst_uses_tracked_id(
    opcode: u32,
    ops: &[u32],
    mut is_tracked: impl FnMut(u32) -> bool,
) -> bool {
    match opcode {
        OP_NOP
        | OP_FUNCTION_END
        | OP_LABEL
        | OP_NO_LINE
        | OP_KILL
        | OP_RETURN
        | OP_UNREACHABLE
        | OP_TERMINATE_INVOCATION
        | OP_DEMOTE_TO_HELPER_INVOCATION => false,
        OP_FUNCTION => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
                || ops.get(3).is_some_and(|&id| is_tracked(id))
        }
        OP_FUNCTION_PARAMETER => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
        }
        OP_VARIABLE => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
                || ops.get(3).is_some_and(|&id| is_tracked(id))
        }
        OP_LOAD => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
        }
        OP_STORE => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
        }
        OP_COPY_MEMORY => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
        }
        OP_COPY_MEMORY_SIZED => ops.iter().take(3).any(|&id| is_tracked(id)),
        OP_EXT_INST => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
                || ops
                    .get(4..)
                    .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
        }
        OP_VECTOR_SHUFFLE => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
                || ops.get(3).is_some_and(|&id| is_tracked(id))
        }
        OP_COMPOSITE_EXTRACT | OP_ARRAY_LENGTH => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
        }
        OP_COMPOSITE_INSERT => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
                || ops.get(3).is_some_and(|&id| is_tracked(id))
        }
        OP_SELECTION_MERGE | OP_BRANCH | OP_RETURN_VALUE | OP_LINE => {
            ops.first().is_some_and(|&id| is_tracked(id))
        }
        OP_LOOP_MERGE | OP_SWITCH => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
        }
        OP_BRANCH_CONDITIONAL => ops.iter().take(3).any(|&id| is_tracked(id)),
        OP_LIFETIME_START | OP_LIFETIME_STOP => ops.first().is_some_and(|&id| is_tracked(id)),
        OP_IMAGE_SAMPLE_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_EXPLICIT_LOD
        | OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD
        | OP_IMAGE_FETCH
        | OP_IMAGE_READ
        | OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_FETCH
        | OP_IMAGE_SPARSE_READ => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
                || ops.get(3).is_some_and(|&id| is_tracked(id))
                || ops
                    .get(5..)
                    .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
        }
        OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD
        | OP_IMAGE_GATHER
        | OP_IMAGE_DREF_GATHER
        | OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_GATHER
        | OP_IMAGE_SPARSE_DREF_GATHER => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
                || ops.get(3).is_some_and(|&id| is_tracked(id))
                || ops.get(4).is_some_and(|&id| is_tracked(id))
                || ops
                    .get(6..)
                    .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
        }
        OP_IMAGE_WRITE => {
            ops.iter().take(3).any(|&id| is_tracked(id))
                || ops
                    .get(4..)
                    .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
        }
        OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
        | OP_GROUP_NON_UNIFORM_I_ADD..=OP_GROUP_NON_UNIFORM_LOGICAL_XOR => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
                || ops
                    .get(4..)
                    .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
        }
        _ => ops.iter().any(|&id| is_tracked(id)),
    }
}

/// Visits every ID operand (excluding literal slots) in a function-body instruction.
fn visit_function_inst_id_operands(opcode: u32, ops: &[u32], mut f: impl FnMut(u32)) {
    let _ = function_inst_uses_tracked_id(opcode, ops, |id| {
        f(id);
        false
    });
}

/// Returns `true` if a header/declaration instruction (before `first_function_idx`) has an
/// unsupported reference to a tracked candidate variable or derived access chain.
fn header_inst_has_disallowed_ref(
    opcode: u32,
    ops: &[u32],
    is_cand_var: impl Fn(u32) -> bool,
    is_cand_ac: impl Fn(u32) -> bool,
) -> bool {
    let is_tracked = |id: u32| is_cand_var(id) || is_cand_ac(id);
    match opcode {
        OP_CAPABILITY | OP_EXTENSION | OP_EXT_INST_IMPORT | OP_MEMORY_MODEL | OP_STRING
        | OP_SOURCE | OP_SOURCE_CONTINUED | OP_SOURCE_EXTENSION | OP_MODULE_PROCESSED | OP_NOP
        | OP_NO_LINE | OP_DECORATION_GROUP | OP_TYPE_VOID | OP_TYPE_BOOL | OP_TYPE_INT
        | OP_TYPE_FLOAT | OP_TYPE_SAMPLER => false,
        OP_LINE
        | OP_CONSTANT_TRUE
        | OP_CONSTANT_FALSE
        | OP_CONSTANT
        | OP_CONSTANT_SAMPLER
        | OP_CONSTANT_NULL
        | OP_SPEC_CONSTANT_TRUE
        | OP_SPEC_CONSTANT_FALSE
        | OP_SPEC_CONSTANT
        | OP_UNDEF
        | OP_MEMBER_NAME
        | OP_MEMBER_DECORATE
        | OP_MEMBER_DECORATE_STRING
        | OP_EXECUTION_MODE => ops.first().is_some_and(|&id| is_tracked(id)),
        OP_ENTRY_POINT => {
            if ops.len() < 3 {
                return true;
            }
            let Some(name_words) = spirv_string_word_len(&ops[2..]) else {
                return true;
            };
            is_tracked(ops[1]) || ops[2 + name_words..].iter().any(|&id| is_cand_ac(id))
        }
        OP_NAME => false,
        OP_DECORATE => {
            if ops.len() < 2 {
                return true;
            }
            // Candidate variables have their decorations validated separately; derived access
            // chains must carry no decorations.
            is_cand_ac(ops[0])
        }
        OP_DECORATE_STRING => ops.first().is_some_and(|&id| is_tracked(id)),
        OP_GROUP_DECORATE => ops.iter().any(|&id| is_tracked(id)),
        OP_GROUP_MEMBER_DECORATE => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops
                    .get(1..)
                    .is_some_and(|s| s.chunks(2).any(|c| is_tracked(c[0])))
        }
        OP_DECORATE_ID | OP_EXECUTION_MODE_ID => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops
                    .get(2..)
                    .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
        }
        OP_CONSTANT_COMPOSITE | OP_SPEC_CONSTANT_COMPOSITE => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops
                    .get(2..)
                    .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
        }
        OP_SPEC_CONSTANT_OP => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops
                    .get(3..)
                    .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
        }
        OP_TYPE_VECTOR
        | OP_TYPE_MATRIX
        | OP_TYPE_RUNTIME_ARRAY
        | OP_TYPE_SAMPLED_IMAGE
        | OP_TYPE_IMAGE => ops.get(1).is_some_and(|&id| is_tracked(id)),
        OP_TYPE_ARRAY => {
            ops.get(1).is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
        }
        OP_TYPE_STRUCT | OP_TYPE_FUNCTION => ops
            .get(1..)
            .is_some_and(|s| s.iter().any(|&id| is_tracked(id))),
        OP_TYPE_POINTER => ops.get(2).is_some_and(|&id| is_tracked(id)),
        OP_VARIABLE => {
            if ops.len() < 3 {
                return true;
            }
            if is_cand_var(ops[1]) {
                ops.len() != 3 || is_tracked(ops[0])
            } else {
                is_tracked(ops[0])
                    || is_tracked(ops[1])
                    || ops.get(3).is_some_and(|&id| is_tracked(id))
            }
        }
        _ => ops.iter().any(|&id| is_tracked(id)),
    }
}
