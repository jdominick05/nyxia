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
//!   argument, `PerPrimitiveEXT`, `Component`, `FragmentBarycentricKHR`/`BaryCoord`/`PerVertexKHR`,
//!   array-typed fragment inputs, non-`vec4<f32>` `Location` types, `OpGroupDecorate` on candidate
//!   variables, initializers, or malformed SPIR-V).
//! - **Dead-output pruning + same-qualifier dense packing:** Live channels are `(old_loc, comp)`
//!   written by MS (recognizing `gfx10-spv`'s zero-fill `OpCompositeConstruct` idiom as well as
//!   direct scalar `OpAccessChain` stores) and read by PS (or empty when `ps_absent`). Live
//!   channels are grouped strictly by equal qualifier-set tuple across **both** MS output
//!   decorations and PS input decorations, packed up to 4 scalars per sequential `new_loc`, and
//!   rewritten only when `new_locations_count < old_locations_count` **and** the post-packing byte
//!   total fits within `32,768` bytes.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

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

const CAPABILITY_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;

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

#[derive(Clone, Copy, Debug)]
struct PackedLocation {
    new_loc: u32,
    ms_quals: InterpQuals,
    ps_quals: InterpQuals,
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
struct MeshHeaderScan {
    header_insts: Vec<InstSpan>,
    fn_start_word: usize,
    output_vertices: u32,
    output_primitives: u32,
    per_vertex_scalars: u32,
    per_primitive_scalars: u32,
    output_memory_bytes: u64,
    mesh_entry_count: usize,
    mesh_entry_inst_idx: usize,
    mesh_interface: HashSet<u32>,
    non_mesh_interface: HashSet<u32>,
    entry_point_fns: HashSet<u32>,
    last_annotation_idx: Option<usize>,
    types: HashMap<u32, SpirvType>,
    structs: HashMap<u32, Vec<u32>>,
    global_vars: Vec<GlobalVar>,
    locations: HashMap<u32, u32>,
    built_ins: HashMap<u32, u32>,
    per_primitive: HashSet<u32>,
    component_decorated: HashSet<u32>,
    decorated_targets: HashSet<u32>,
    group_or_ext_decorated: HashSet<u32>,
    var_decorations: HashMap<u32, Vec<u32>>,
    member_locations: HashSet<(u32, u32)>,
    int32_constants: HashMap<u32, u32>,
    u32_type_id: Option<u32>,
    u32_const_by_val: HashMap<u32, u32>,
    zero_int32_ids: HashSet<u32>,
    zero_f32_ids: HashSet<u32>,
    global_vec4_write_masks: HashMap<u32, u8>,
    max_seen_id: u32,
}

/// Scan `ms_words` header/declarations up to the first `OpFunction` and compute Vulkan's exact
/// *Mesh Shader Output* byte count (`granularity = 1/1`).
fn scan_mesh_header(words: &[u32]) -> Option<MeshHeaderScan> {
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

/// Full analyzed state of `ms_words` ready for compaction and rewrite.
struct MsAnalysis {
    insts: Vec<InstSpan>,
    first_function_idx: usize,
    mesh_entry_inst_idx: usize,
    last_annotation_idx: usize,
    output_vertices: u32,
    output_primitives: u32,
    per_vertex_scalars: u32,
    per_primitive_scalars: u32,
    f32_ty: u32,
    v4f32_ty: u32,
    arr_ty: u32,
    u32_type_id: Option<u32>,
    u32_const_by_val: HashMap<u32, u32>,
    undecorated_out_ptr_by_pointee: HashMap<u32, u32>,
    candidates_by_loc: BTreeMap<u32, MsCandidateVar>,
    candidates_by_id: HashMap<u32, MsCandidateVar>,
    ac_v4: HashMap<u32, MsV4Ac>,
    ac_f32: HashMap<u32, MsScalarAc>,
    write_mask_by_loc: HashMap<u32, u8>,
    max_seen_id: u32,
}

fn analyze_mesh_module(words: &[u32], scan: MeshHeaderScan) -> Option<MsAnalysis> {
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
        output_vertices: scan.output_vertices,
        output_primitives: scan.output_primitives,
        per_vertex_scalars: scan.per_vertex_scalars,
        per_primitive_scalars: scan.per_primitive_scalars,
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
struct PsAnalysis {
    insts: Vec<InstSpan>,
    first_function_idx: usize,
    frag_entry_inst_idx: usize,
    last_annotation_idx: Option<usize>,
    f32_ty: Option<u32>,
    v4f32_ty: Option<u32>,
    f32_zero_id: Option<u32>,
    undecorated_in_v4_ptr: Option<u32>,
    candidates_by_loc: BTreeMap<u32, PsCandidateVar>,
    candidates_by_id: HashMap<u32, PsCandidateVar>,
    ac_f32: HashMap<u32, PsScalarAc>,
    read_mask_by_loc: HashMap<u32, u8>,
    max_seen_id: u32,
}

fn analyze_fragment_module(words: &[u32], ps_absent: bool) -> Option<PsAnalysis> {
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
            OP_CAPABILITY => {
                if ops.first() == Some(&CAPABILITY_FRAGMENT_BARYCENTRIC_KHR) {
                    return None;
                }
            }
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
                        let bi = *ops.get(2)?;
                        if matches!(bi, BUILTIN_BARY_COORD_KHR | BUILTIN_BARY_COORD_NO_PERSP_KHR) {
                            return None;
                        }
                        built_ins.insert(target, bi);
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

    if !per_vertex.is_empty() {
        return None;
    }

    // Validate all `Input` variables in `ps_words`.
    let mut candidates_by_loc: BTreeMap<u32, PsCandidateVar> = BTreeMap::new();
    let mut candidates_by_id: HashMap<u32, PsCandidateVar> = HashMap::new();
    let mut canonical_types: Option<(u32, u32)> = None; // (f32_ty, v4f32_ty)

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
            || per_vertex.contains(&gv.var_id)
            || component_decorated.contains(&gv.var_id)
            || group_or_ext_decorated.contains(&gv.var_id)
            || non_frag_interface.contains(&gv.var_id)
            || entry_point_fns.contains(&gv.var_id)
        {
            return None;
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
        ac_f32,
        read_mask_by_loc,
        max_seen_id,
    })
}

/// Checks whether all 4 components `(loc, 0..4)` map identically to `(new_loc, 0..4)` of one
/// compacted location.
fn whole_location_identity_target(
    channel_map: &HashMap<(u32, u32), (u32, u32)>,
    loc: u32,
) -> Option<u32> {
    let &(new_loc, 0) = channel_map.get(&(loc, 0))? else {
        return None;
    };
    for c in 1..4u32 {
        if channel_map.get(&(loc, c)).copied() != Some((new_loc, c)) {
            return None;
        }
    }
    Some(new_loc)
}

fn rewrite_mesh_module(
    words: &[u32],
    ms: &MsAnalysis,
    packed_locs: &[PackedLocation],
    channel_map: &HashMap<(u32, u32), (u32, u32)>,
) -> Option<Vec<u32>> {
    let min_next_id = ms.max_seen_id.checked_add(1)?;
    let mut next_id = words[3].max(min_next_id);

    let mut new_ms_vars = Vec::with_capacity(packed_locs.len());
    for _ in packed_locs {
        new_ms_vars.push(alloc_id(&mut next_id)?);
    }

    // Determine exactly which helper types and u32 constants are needed by rewritten stores.
    let mut need_ptr_out_arr = !packed_locs.is_empty();
    let mut need_ptr_out_v4 = false;
    let mut need_ptr_out_f32 = false;
    let mut needed_u32_consts = [false; 4];

    for &inst in &ms.insts[ms.first_function_idx..] {
        if inst.opcode != OP_STORE {
            continue;
        }
        let ops = inst.operands(words);
        let ptr = ops[0];
        if let Some(&ac) = ms.ac_v4.get(&ptr) {
            if whole_location_identity_target(channel_map, ac.loc).is_some() {
                need_ptr_out_v4 = true;
            } else {
                for lane in 0..4u32 {
                    if let Some(&(_, new_comp)) = channel_map.get(&(ac.loc, lane)) {
                        need_ptr_out_f32 = true;
                        needed_u32_consts[new_comp as usize] = true;
                    }
                }
            }
        } else if let Some(&ac) = ms.ac_f32.get(&ptr)
            && let Some(&(_, new_comp)) = channel_map.get(&(ac.loc, ac.comp))
        {
            need_ptr_out_f32 = true;
            needed_u32_consts[new_comp as usize] = true;
        }
    }

    let mut new_section9_words: Vec<u32> = Vec::new();

    // Ensure `u32` constants `0..4` for any needed component index.
    let mut u32_const_ids = [0u32; 4];
    let mut u32_ty = ms.u32_type_id;
    for comp in 0..4u32 {
        if !needed_u32_consts[comp as usize] {
            continue;
        }
        if let Some(&existing) = ms.u32_const_by_val.get(&comp) {
            u32_const_ids[comp as usize] = existing;
        } else {
            let ty = match u32_ty {
                Some(ty) => ty,
                None => {
                    let ty = alloc_id(&mut next_id)?;
                    new_section9_words.extend_from_slice(&[
                        encode_word0(4, OP_TYPE_INT),
                        ty,
                        32,
                        0,
                    ]);
                    u32_ty = Some(ty);
                    ty
                }
            };
            let cid = alloc_id(&mut next_id)?;
            new_section9_words.extend_from_slice(&[encode_word0(4, OP_CONSTANT), ty, cid, comp]);
            u32_const_ids[comp as usize] = cid;
        }
    }

    let mut ensure_out_ptr = |pointee: u32, needed: bool| -> Option<u32> {
        if !needed {
            return Some(0);
        }
        if let Some(&existing) = ms.undecorated_out_ptr_by_pointee.get(&pointee) {
            return Some(existing);
        }
        let pid = alloc_id(&mut next_id)?;
        new_section9_words.extend_from_slice(&[
            encode_word0(4, OP_TYPE_POINTER),
            pid,
            STORAGE_CLASS_OUTPUT,
            pointee,
        ]);
        Some(pid)
    };

    let ptr_out_f32 = ensure_out_ptr(ms.f32_ty, need_ptr_out_f32)?;
    let ptr_out_v4 = ensure_out_ptr(ms.v4f32_ty, need_ptr_out_v4)?;
    let ptr_out_arr = ensure_out_ptr(ms.arr_ty, need_ptr_out_arr)?;
    need_ptr_out_arr = need_ptr_out_arr && ptr_out_arr != 0;

    if need_ptr_out_arr {
        for &new_var in &new_ms_vars {
            new_section9_words.extend_from_slice(&[
                encode_word0(4, OP_VARIABLE),
                ptr_out_arr,
                new_var,
                STORAGE_CLASS_OUTPUT,
            ]);
        }
    }

    let mut removed_ids: HashSet<u32> =
        HashSet::with_capacity(ms.candidates_by_id.len() + ms.ac_v4.len() + ms.ac_f32.len());
    removed_ids.extend(ms.candidates_by_id.keys().copied());
    removed_ids.extend(ms.ac_v4.keys().copied());
    removed_ids.extend(ms.ac_f32.keys().copied());

    let mut out = Vec::with_capacity(words.len() + new_section9_words.len() + 64);
    out.extend_from_slice(&words[..HEADER_WORDS]);

    for (idx, &inst) in ms.insts[..ms.first_function_idx].iter().enumerate() {
        let ops = inst.operands(words);
        let mut emit_original = true;

        match inst.opcode {
            OP_ENTRY_POINT if idx == ms.mesh_entry_inst_idx => {
                let name_words = spirv_string_word_len(&ops[2..])?;
                let mut new_ops = Vec::with_capacity(ops.len() + new_ms_vars.len());
                new_ops.extend_from_slice(&ops[..2 + name_words]);
                for &id in &ops[2 + name_words..] {
                    if !ms.candidates_by_id.contains_key(&id) {
                        new_ops.push(id);
                    }
                }
                new_ops.extend_from_slice(&new_ms_vars);
                let wc = u32::try_from(new_ops.len().checked_add(1)?).ok()?;
                out.push(encode_word0(wc, OP_ENTRY_POINT));
                out.extend_from_slice(&new_ops);
                emit_original = false;
            }
            OP_NAME | OP_DECORATE => {
                if ops.first().is_some_and(|id| removed_ids.contains(id)) {
                    emit_original = false;
                }
            }
            OP_VARIABLE => {
                if ops
                    .get(1)
                    .is_some_and(|id| ms.candidates_by_id.contains_key(id))
                {
                    emit_original = false;
                }
            }
            _ => {}
        }

        if emit_original {
            out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
        }

        if idx == ms.last_annotation_idx {
            for (packed, &new_var) in packed_locs.iter().zip(&new_ms_vars) {
                out.extend_from_slice(&[
                    encode_word0(4, OP_DECORATE),
                    new_var,
                    DECORATION_LOCATION,
                    packed.new_loc,
                ]);
                packed.ms_quals.emit_decorations(new_var, &mut out);
            }
        }
    }

    out.extend_from_slice(&new_section9_words);

    for &inst in &ms.insts[ms.first_function_idx..] {
        let ops = inst.operands(words);
        match inst.opcode {
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                if ms.ac_v4.contains_key(&ops[1]) || ms.ac_f32.contains_key(&ops[1]) {
                    continue;
                }
                out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
            }
            OP_STORE => {
                let ptr = ops[0];
                let obj = ops[1];
                if let Some(&ac) = ms.ac_v4.get(&ptr) {
                    if let Some(new_loc) = whole_location_identity_target(channel_map, ac.loc) {
                        let new_ptr = alloc_id(&mut next_id)?;
                        out.extend_from_slice(&[
                            encode_word0(5, OP_ACCESS_CHAIN),
                            ptr_out_v4,
                            new_ptr,
                            new_ms_vars[new_loc as usize],
                            ac.slot_id,
                        ]);
                        out.extend_from_slice(&[encode_word0(3, OP_STORE), new_ptr, obj]);
                    } else {
                        for lane in 0..4u32 {
                            if let Some(&(new_loc, new_comp)) = channel_map.get(&(ac.loc, lane)) {
                                let ext_id = alloc_id(&mut next_id)?;
                                let new_ptr = alloc_id(&mut next_id)?;
                                out.extend_from_slice(&[
                                    encode_word0(5, OP_COMPOSITE_EXTRACT),
                                    ms.f32_ty,
                                    ext_id,
                                    obj,
                                    lane,
                                ]);
                                out.extend_from_slice(&[
                                    encode_word0(6, OP_ACCESS_CHAIN),
                                    ptr_out_f32,
                                    new_ptr,
                                    new_ms_vars[new_loc as usize],
                                    ac.slot_id,
                                    u32_const_ids[new_comp as usize],
                                ]);
                                out.extend_from_slice(&[
                                    encode_word0(3, OP_STORE),
                                    new_ptr,
                                    ext_id,
                                ]);
                            }
                        }
                    }
                    continue;
                }
                if let Some(&ac) = ms.ac_f32.get(&ptr) {
                    if let Some(&(new_loc, new_comp)) = channel_map.get(&(ac.loc, ac.comp)) {
                        let new_ptr = alloc_id(&mut next_id)?;
                        out.extend_from_slice(&[
                            encode_word0(6, OP_ACCESS_CHAIN),
                            ptr_out_f32,
                            new_ptr,
                            new_ms_vars[new_loc as usize],
                            ac.slot_id,
                            u32_const_ids[new_comp as usize],
                        ]);
                        let wc = u32::try_from(ops.len().checked_add(1)?).ok()?;
                        out.push(encode_word0(wc, OP_STORE));
                        out.push(new_ptr);
                        out.push(obj);
                        out.extend_from_slice(&ops[2..]);
                    }
                    continue;
                }
                out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
            }
            _ => {
                out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
            }
        }
    }

    out[3] = next_id;
    Some(out)
}

fn rewrite_fragment_module<'b>(
    words: &'b [u32],
    ps: &PsAnalysis,
    packed_locs: &[PackedLocation],
    channel_map: &HashMap<(u32, u32), (u32, u32)>,
) -> Option<Cow<'b, [u32]>> {
    // If PS has no candidate `Location` inputs (e.g., `ps_absent` or depth-only fragment shader),
    // there can be no live packed locations either, so `ps_words` needs no changes.
    if ps.candidates_by_loc.is_empty() {
        debug_assert!(packed_locs.is_empty());
        return Some(Cow::Borrowed(words));
    }

    let last_annotation_idx = ps.last_annotation_idx?;
    let f32_ty = ps.f32_ty?;
    let v4f32_ty = ps.v4f32_ty?;

    let min_next_id = ps.max_seen_id.checked_add(1)?;
    let mut next_id = words[3].max(min_next_id);

    let mut new_ps_vars = Vec::with_capacity(packed_locs.len());
    for _ in packed_locs {
        new_ps_vars.push(alloc_id(&mut next_id)?);
    }

    // Check whether any rewritten load requires `0.0f` for an unwritten/dead lane.
    let mut need_f32_zero = false;
    for &inst in &ps.insts[ps.first_function_idx..] {
        if inst.opcode != OP_LOAD {
            continue;
        }
        let ops = inst.operands(words);
        let ptr = ops[2];
        if let Some(&cand) = ps.candidates_by_id.get(&ptr) {
            if (0..4u32).any(|lane| !channel_map.contains_key(&(cand.loc, lane))) {
                need_f32_zero = true;
                break;
            }
        } else if let Some(&ac) = ps.ac_f32.get(&ptr)
            && !channel_map.contains_key(&(ac.loc, ac.comp))
        {
            need_f32_zero = true;
            break;
        }
    }

    let mut new_section9_words: Vec<u32> = Vec::new();
    let f32_zero = if need_f32_zero {
        match ps.f32_zero_id {
            Some(id) => id,
            None => {
                let id = alloc_id(&mut next_id)?;
                new_section9_words.extend_from_slice(&[
                    encode_word0(4, OP_CONSTANT),
                    f32_ty,
                    id,
                    0,
                ]);
                id
            }
        }
    } else {
        0
    };

    if !packed_locs.is_empty() {
        let ptr_in_v4 = match ps.undecorated_in_v4_ptr {
            Some(pid) => pid,
            None => {
                let pid = alloc_id(&mut next_id)?;
                new_section9_words.extend_from_slice(&[
                    encode_word0(4, OP_TYPE_POINTER),
                    pid,
                    STORAGE_CLASS_INPUT,
                    v4f32_ty,
                ]);
                pid
            }
        };
        for &new_var in &new_ps_vars {
            new_section9_words.extend_from_slice(&[
                encode_word0(4, OP_VARIABLE),
                ptr_in_v4,
                new_var,
                STORAGE_CLASS_INPUT,
            ]);
        }
    }

    let mut removed_ids: HashSet<u32> =
        HashSet::with_capacity(ps.candidates_by_id.len() + ps.ac_f32.len());
    removed_ids.extend(ps.candidates_by_id.keys().copied());
    removed_ids.extend(ps.ac_f32.keys().copied());

    let mut out = Vec::with_capacity(words.len() + new_section9_words.len() + 64);
    out.extend_from_slice(&words[..HEADER_WORDS]);

    for (idx, &inst) in ps.insts[..ps.first_function_idx].iter().enumerate() {
        let ops = inst.operands(words);
        let mut emit_original = true;

        match inst.opcode {
            OP_ENTRY_POINT if idx == ps.frag_entry_inst_idx => {
                let name_words = spirv_string_word_len(&ops[2..])?;
                let mut new_ops = Vec::with_capacity(ops.len() + new_ps_vars.len());
                new_ops.extend_from_slice(&ops[..2 + name_words]);
                for &id in &ops[2 + name_words..] {
                    if !ps.candidates_by_id.contains_key(&id) {
                        new_ops.push(id);
                    }
                }
                new_ops.extend_from_slice(&new_ps_vars);
                let wc = u32::try_from(new_ops.len().checked_add(1)?).ok()?;
                out.push(encode_word0(wc, OP_ENTRY_POINT));
                out.extend_from_slice(&new_ops);
                emit_original = false;
            }
            OP_NAME | OP_DECORATE => {
                if ops.first().is_some_and(|id| removed_ids.contains(id)) {
                    emit_original = false;
                }
            }
            OP_VARIABLE => {
                if ops
                    .get(1)
                    .is_some_and(|id| ps.candidates_by_id.contains_key(id))
                {
                    emit_original = false;
                }
            }
            _ => {}
        }

        if emit_original {
            out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
        }

        if idx == last_annotation_idx {
            for (packed, &new_var) in packed_locs.iter().zip(&new_ps_vars) {
                out.extend_from_slice(&[
                    encode_word0(4, OP_DECORATE),
                    new_var,
                    DECORATION_LOCATION,
                    packed.new_loc,
                ]);
                packed.ps_quals.emit_decorations(new_var, &mut out);
            }
        }
    }

    out.extend_from_slice(&new_section9_words);

    for &inst in &ps.insts[ps.first_function_idx..] {
        let ops = inst.operands(words);
        match inst.opcode {
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                if ps.ac_f32.contains_key(&ops[1]) {
                    continue;
                }
                out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
            }
            OP_LOAD => {
                let res_id = ops[1];
                let ptr = ops[2];
                if let Some(&cand) = ps.candidates_by_id.get(&ptr) {
                    if let Some(new_loc) = whole_location_identity_target(channel_map, cand.loc) {
                        out.extend_from_slice(&[
                            encode_word0(4, OP_LOAD),
                            v4f32_ty,
                            res_id,
                            new_ps_vars[new_loc as usize],
                        ]);
                    } else {
                        // Load each referenced new location at most once per `OpLoad` site.
                        let mut loaded_new_vars: HashMap<u32, u32> = HashMap::new();
                        let mut comps = [f32_zero; 4];
                        for lane in 0..4u32 {
                            if let Some(&(new_loc, new_comp)) = channel_map.get(&(cand.loc, lane)) {
                                let loaded_vec = match loaded_new_vars.get(&new_loc) {
                                    Some(&id) => id,
                                    None => {
                                        let id = alloc_id(&mut next_id)?;
                                        out.extend_from_slice(&[
                                            encode_word0(4, OP_LOAD),
                                            v4f32_ty,
                                            id,
                                            new_ps_vars[new_loc as usize],
                                        ]);
                                        loaded_new_vars.insert(new_loc, id);
                                        id
                                    }
                                };
                                let ext_id = alloc_id(&mut next_id)?;
                                out.extend_from_slice(&[
                                    encode_word0(5, OP_COMPOSITE_EXTRACT),
                                    f32_ty,
                                    ext_id,
                                    loaded_vec,
                                    new_comp,
                                ]);
                                comps[lane as usize] = ext_id;
                            }
                        }
                        out.extend_from_slice(&[
                            encode_word0(7, OP_COMPOSITE_CONSTRUCT),
                            v4f32_ty,
                            res_id,
                            comps[0],
                            comps[1],
                            comps[2],
                            comps[3],
                        ]);
                    }
                    continue;
                }
                if let Some(&ac) = ps.ac_f32.get(&ptr) {
                    if let Some(&(new_loc, new_comp)) = channel_map.get(&(ac.loc, ac.comp)) {
                        let loaded_vec = alloc_id(&mut next_id)?;
                        out.extend_from_slice(&[
                            encode_word0(4, OP_LOAD),
                            v4f32_ty,
                            loaded_vec,
                            new_ps_vars[new_loc as usize],
                        ]);
                        out.extend_from_slice(&[
                            encode_word0(5, OP_COMPOSITE_EXTRACT),
                            f32_ty,
                            res_id,
                            loaded_vec,
                            new_comp,
                        ]);
                    } else {
                        out.extend_from_slice(&[
                            encode_word0(4, OP_COPY_OBJECT),
                            f32_ty,
                            res_id,
                            f32_zero,
                        ]);
                    }
                    continue;
                }
                out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
            }
            _ => {
                out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
            }
        }
    }

    out[3] = next_id;
    Some(Cow::Owned(out))
}

/// Compact dead and sparsely-written per-vertex `Location` channels across a paired `MeshEXT` +
/// `Fragment` SPIR-V module pair whenever the mesh stage's declared output memory exceeds
/// [`MESH_OUTPUT_MEMORY_FLOOR_BYTES`] (32,768 bytes).
///
/// Returns `(Cow::Borrowed(ms_words), Cow::Borrowed(ps_words))` whenever:
/// - `ms_words`'s output memory is already `<= 32,768` bytes (fast path),
/// - either module is malformed or uses an unrecognized interface/access shape (fail-closed), or
/// - compaction would not strictly reduce the `Location` count or would still exceed `32,768` B.
pub(crate) fn compact_mesh_fragment_interface<'a, 'b>(
    ms_words: &'a [u32],
    ps_words: &'b [u32],
    ps_absent: bool,
) -> (Cow<'a, [u32]>, Cow<'b, [u32]>) {
    // Fast path: scan MS header/declarations only; bail borrowed if already within 32 KiB.
    let Some(ms_scan) = scan_mesh_header(ms_words) else {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    };
    if ms_scan.output_memory_bytes <= MESH_OUTPUT_MEMORY_FLOOR_BYTES {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    }

    // Fail-closed paired analysis of both modules.
    let Some(ms) = analyze_mesh_module(ms_words, ms_scan) else {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    };
    let Some(ps) = analyze_fragment_module(ps_words, ps_absent) else {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    };

    // Group live `(old_loc, comp)` channels strictly by equal `(ms_quals, ps_quals)` tuple.
    let mut groups: BTreeMap<(InterpQuals, InterpQuals), Vec<(u32, u32)>> = BTreeMap::new();
    for (&loc, ms_var) in &ms.candidates_by_loc {
        let ms_mask = ms.write_mask_by_loc.get(&loc).copied().unwrap_or(0);
        let Some(ps_var) = ps.candidates_by_loc.get(&loc) else {
            continue;
        };
        let ps_mask = ps.read_mask_by_loc.get(&loc).copied().unwrap_or(0);
        let live_mask = ms_mask & ps_mask;
        if live_mask == 0 {
            continue;
        }
        let bucket = groups.entry((ms_var.quals, ps_var.quals)).or_default();
        for comp in 0..4u32 {
            if (live_mask >> comp) & 1 != 0 {
                bucket.push((loc, comp));
            }
        }
    }

    let mut packed_locs: Vec<PackedLocation> = Vec::new();
    let mut channel_map: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    for ((ms_quals, ps_quals), channels) in groups {
        for chunk in channels.chunks(4) {
            let new_loc = packed_locs.len() as u32;
            packed_locs.push(PackedLocation {
                new_loc,
                ms_quals,
                ps_quals,
            });
            for (new_comp, &(old_loc, old_comp)) in chunk.iter().enumerate() {
                channel_map.insert((old_loc, old_comp), (new_loc, new_comp as u32));
            }
        }
    }

    let old_locations_count = ms.candidates_by_loc.len() as u32;
    let new_locations_count = packed_locs.len() as u32;
    if new_locations_count >= old_locations_count {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    }

    let removed_scalars = (old_locations_count - new_locations_count).saturating_mul(4);
    let new_per_vertex_scalars = ms.per_vertex_scalars.saturating_sub(removed_scalars);
    let new_output_memory_bytes = u64::from(new_per_vertex_scalars)
        .saturating_mul(4)
        .saturating_mul(u64::from(ms.output_vertices))
        .saturating_add(
            u64::from(ms.per_primitive_scalars)
                .saturating_mul(4)
                .saturating_mul(u64::from(ms.output_primitives)),
        );
    if new_output_memory_bytes > MESH_OUTPUT_MEMORY_FLOOR_BYTES {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    }

    let Some(new_ms) = rewrite_mesh_module(ms_words, &ms, &packed_locs, &channel_map) else {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    };
    let Some(new_ps) = rewrite_fragment_module(ps_words, &ps, &packed_locs, &channel_map) else {
        return (Cow::Borrowed(ms_words), Cow::Borrowed(ps_words));
    };

    (Cow::Owned(new_ms), new_ps)
}

#[cfg(test)]
mod tests {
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
}
