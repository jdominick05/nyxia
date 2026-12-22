#![forbid(unsafe_code)]

//! Per-PSO SPIR-V fragment output adapter for integer render targets.
//!
//! Shader translators such as `gfx10-spv` emit GFX10 `exp mrtN` exports as
//! `vec4<f32>` (or scalar `f32`) fragment outputs because render-target formats
//! are known only when a graphics PSO is created. Vulkan and Gantry's
//! `check_outputs_slots` require each fragment `Output` variable at
//! `Location N` to have an integer numeric class (`u32`/`uvecK` for `Uint`,
//! `i32`/`ivecK` for `Sint`) whenever `render_targets[N]` is an integer format.
//!
//! This module rewrites fragment SPIR-V words per PSO (outside
//! `TRANSLATOR_FILES`, leaving persistent shader-cache fingerprints unchanged):
//! - Zero-allocation fast path (`Cow::Borrowed`) when no render target has an
//!   integer format or no fragment `Output` at an integer location is a 32-bit
//!   float scalar/vector.
//! - Fail-closed (`Cow::Borrowed`, zero panics) on malformed/truncated input or
//!   any unexpected use of an adapted variable or derived access chain (such as
//!   `OpLoad`, `OpCopyMemory`, function-call argument, or non-scalar
//!   `OpAccessChain`).
//! - Reuses existing 32-bit integer, vector, and undecorated `Output` pointer
//!   types without creating duplicate non-aggregate types or forward
//!   references, updates header `bound`, and inserts `OpBitcast` before each
//!   `OpStore` to preserve exact 32-bit bit patterns.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use gantry_host_api::pipeline::RenderTargetState;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const HEADER_WORDS: usize = 5;

const EXEC_MODEL_FRAGMENT: u32 = 4;
const STORAGE_CLASS_OUTPUT: u32 = 3;

const DECORATION_RELAXED_PRECISION: u32 = 0;
const DECORATION_BUILT_IN: u32 = 11;
const DECORATION_LOCATION: u32 = 30;
const DECORATION_COMPONENT: u32 = 31;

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
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COMPOSITE_INSERT: u32 = 82;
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
const OP_GROUP_NON_UNIFORM_I_ADD: u32 = 349;
const OP_GROUP_NON_UNIFORM_LOGICAL_XOR: u32 = 364;
const OP_TERMINATE_INVOCATION: u32 = 4416;
const OP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5380;
const OP_DECORATE_STRING: u32 = 5632;
const OP_MEMBER_DECORATE_STRING: u32 = 5633;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Signedness {
    Unsigned,
    Signed,
}

impl Signedness {
    const fn as_spirv(self) -> u32 {
        match self {
            Self::Unsigned => 0,
            Self::Signed => 1,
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

#[derive(Clone, Copy, Debug)]
struct GlobalVar {
    inst_idx: usize,
    ptr_ty: u32,
    var_id: u32,
    storage_class: u32,
    has_initializer: bool,
}

#[derive(Clone, Copy, Debug)]
struct AdaptedVar {
    inst_idx: usize,
    signedness: Signedness,
    /// `None` for scalar `f32`, `Some(k)` (`2..=4`) for `vecK<f32>`.
    vec_count: Option<u32>,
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

/// Returns `true` if a non-`OpStore` / non-`OpAccessChain` instruction inside a function
/// body references any tracked ID (`adapted_vars` or `adapted_acs`) in an ID operand slot.
///
/// Literal operand slots (indices in `OpCompositeExtract`/`OpCompositeInsert`/`OpVectorShuffle`,
/// ext-inst opcodes in `OpExtInst`, merge controls, `OpLine` line/col, memory/image operand
/// bitmasks, `OpGroupNonUniform*` group operation literals, etc.) are skipped so numeric
/// literals that happen to equal a variable ID never cause false-positive bailouts.
fn function_inst_uses_tracked_id(
    opcode: u32,
    ops: &[u32],
    is_tracked: impl Fn(u32) -> bool,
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
                || ops.get(3).is_some_and(|&id| is_tracked(id))
        }
        OP_FUNCTION_PARAMETER => ops.first().is_some_and(|&id| is_tracked(id)),
        OP_VARIABLE => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
                || ops.get(3).is_some_and(|&id| is_tracked(id))
        }
        OP_LOAD => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
        }
        OP_COPY_MEMORY => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(1).is_some_and(|&id| is_tracked(id))
        }
        OP_COPY_MEMORY_SIZED => ops.iter().take(3).any(|&id| is_tracked(id)),
        OP_EXT_INST => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
                || ops
                    .get(4..)
                    .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
        }
        OP_VECTOR_SHUFFLE => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
                || ops.get(3).is_some_and(|&id| is_tracked(id))
        }
        OP_COMPOSITE_EXTRACT | OP_ARRAY_LENGTH => {
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
        }
        OP_COMPOSITE_INSERT => {
            ops.first().is_some_and(|&id| is_tracked(id))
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
            // [res_ty, res_id, img, coord, (img_operands_lit, extra_ids...)]
            ops.first().is_some_and(|&id| is_tracked(id))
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
            // [res_ty, res_id, img, coord, dref_or_comp, (img_operands_lit, extra_ids...)]
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
                || ops.get(3).is_some_and(|&id| is_tracked(id))
                || ops.get(4).is_some_and(|&id| is_tracked(id))
                || ops
                    .get(6..)
                    .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
        }
        OP_IMAGE_WRITE => {
            // [img, coord, texel, (img_operands_lit, extra_ids...)]
            ops.iter().take(3).any(|&id| is_tracked(id))
                || ops
                    .get(4..)
                    .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
        }
        OP_GROUP_NON_UNIFORM_I_ADD..=OP_GROUP_NON_UNIFORM_LOGICAL_XOR => {
            // [res_ty, res_id, scope_id, group_op_lit, value_id, (cluster_size_id)]
            ops.first().is_some_and(|&id| is_tracked(id))
                || ops.get(2).is_some_and(|&id| is_tracked(id))
                || ops
                    .get(4..)
                    .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
        }
        _ => ops.iter().any(|&id| is_tracked(id)),
    }
}

/// Adapt float-typed fragment `Output` variables in `words` to 32-bit unsigned or
/// signed integer types for any integer render target in `render_targets`, inserting
/// `OpBitcast` before each `OpStore` to preserve exact 32-bit bit patterns.
///
/// Returns `Cow::Borrowed(words)` with zero allocation whenever:
/// - No entry in `render_targets` is an integer (`Uint` or `Sint`) format.
/// - No fragment entry-point `Output` variable at an integer location has type
///   `f32` or `vecK<f32>` (e.g. already integer-typed, guaranteeing idempotence).
/// - `words` is malformed or truncated, or any adapted variable / derived access
///   chain has an unsupported use (fail-closed, zero panics).
pub(crate) fn adapt_fragment_outputs_for_render_targets<'a>(
    words: &'a [u32],
    render_targets: &[RenderTargetState],
) -> Cow<'a, [u32]> {
    // Zero-allocation fast path when no render target has an integer format.
    if !render_targets
        .iter()
        .any(|rt| rt.format.is_unsigned_integer() || rt.format.is_signed_integer())
    {
        return Cow::Borrowed(words);
    }

    // Validate SPIR-V header and instruction framing.
    if words.len() < HEADER_WORDS || words[0] != SPIRV_MAGIC || words[3] == 0 {
        return Cow::Borrowed(words);
    }

    let mut insts = Vec::new();
    let mut at = HEADER_WORDS;
    while at < words.len() {
        let header = words[at];
        let wc = (header >> 16) as usize;
        let Some(end) = at.checked_add(wc) else {
            return Cow::Borrowed(words);
        };
        if wc == 0 || end > words.len() {
            return Cow::Borrowed(words);
        }
        insts.push(InstSpan {
            start: at,
            len: wc,
            opcode: header & 0xFFFF,
        });
        at = end;
    }

    let first_function_idx = insts
        .iter()
        .position(|inst| inst.opcode == OP_FUNCTION)
        .unwrap_or(insts.len());

    // Pass 1: collect entry points, decorations, types, and global variables.
    let mut fragment_interface: HashSet<u32> = HashSet::new();
    let mut non_fragment_interface: HashSet<u32> = HashSet::new();
    let mut entry_point_fns: HashSet<u32> = HashSet::new();
    let mut locations: HashMap<u32, u32> = HashMap::new();
    let mut component_decorated: HashSet<u32> = HashSet::new();
    let mut builtin_decorated: HashSet<u32> = HashSet::new();
    let mut decorated_targets: HashSet<u32> = HashSet::new();
    let mut group_decorates: Vec<(u32, Vec<u32>)> = Vec::new();

    let mut float32_types: HashSet<u32> = HashSet::new();
    let mut int32_types: HashMap<Signedness, (u32, usize)> = HashMap::new();
    let mut vector_types: HashMap<u32, (u32, u32, usize)> = HashMap::new();
    let mut vector_by_key: HashMap<(u32, u32), (u32, usize)> = HashMap::new();
    let mut pointer_types: HashMap<u32, (u32, u32, usize)> = HashMap::new();
    let mut global_vars: Vec<GlobalVar> = Vec::new();
    let mut max_seen_id: u32 = 0;

    for (idx, &inst) in insts[..first_function_idx].iter().enumerate() {
        let ops = inst.operands(words);
        match inst.opcode {
            OP_ENTRY_POINT => {
                if ops.len() < 3 {
                    return Cow::Borrowed(words);
                }
                let exec_model = ops[0];
                let fn_id = ops[1];
                let Some(name_words) = spirv_string_word_len(&ops[2..]) else {
                    return Cow::Borrowed(words);
                };
                let interface = &ops[2 + name_words..];
                entry_point_fns.insert(fn_id);
                if exec_model == EXEC_MODEL_FRAGMENT {
                    fragment_interface.extend(interface.iter().copied());
                } else {
                    non_fragment_interface.extend(interface.iter().copied());
                }
            }
            OP_DECORATE => {
                if ops.len() < 2 {
                    return Cow::Borrowed(words);
                }
                let target = ops[0];
                let dec = ops[1];
                decorated_targets.insert(target);
                match dec {
                    DECORATION_LOCATION => {
                        if ops.len() < 3 {
                            return Cow::Borrowed(words);
                        }
                        let loc = ops[2];
                        if locations
                            .insert(target, loc)
                            .is_some_and(|prev| prev != loc)
                        {
                            return Cow::Borrowed(words);
                        }
                    }
                    DECORATION_COMPONENT => {
                        component_decorated.insert(target);
                    }
                    DECORATION_BUILT_IN => {
                        builtin_decorated.insert(target);
                    }
                    _ => {}
                }
            }
            OP_GROUP_DECORATE => {
                if ops.is_empty() {
                    return Cow::Borrowed(words);
                }
                let group = ops[0];
                let targets = &ops[1..];
                for &t in targets {
                    decorated_targets.insert(t);
                }
                group_decorates.push((group, targets.to_vec()));
            }
            OP_DECORATE_ID | OP_DECORATE_STRING => {
                if let Some(&target) = ops.first() {
                    decorated_targets.insert(target);
                }
            }
            OP_TYPE_INT => {
                if ops.len() != 3 {
                    return Cow::Borrowed(words);
                }
                let res_id = ops[0];
                let width = ops[1];
                let signedness = ops[2];
                max_seen_id = max_seen_id.max(res_id);
                if width == 32 {
                    match signedness {
                        0 => {
                            int32_types
                                .entry(Signedness::Unsigned)
                                .or_insert((res_id, idx));
                        }
                        1 => {
                            int32_types
                                .entry(Signedness::Signed)
                                .or_insert((res_id, idx));
                        }
                        _ => {}
                    }
                }
            }
            OP_TYPE_FLOAT => {
                if ops.len() != 2 {
                    return Cow::Borrowed(words);
                }
                let res_id = ops[0];
                let width = ops[1];
                max_seen_id = max_seen_id.max(res_id);
                if width == 32 {
                    float32_types.insert(res_id);
                }
            }
            OP_TYPE_VECTOR => {
                if ops.len() != 3 {
                    return Cow::Borrowed(words);
                }
                let res_id = ops[0];
                let elem_ty = ops[1];
                let count = ops[2];
                max_seen_id = max_seen_id.max(res_id);
                vector_types.insert(res_id, (elem_ty, count, idx));
                vector_by_key
                    .entry((elem_ty, count))
                    .or_insert((res_id, idx));
            }
            OP_TYPE_POINTER => {
                if ops.len() != 3 {
                    return Cow::Borrowed(words);
                }
                let res_id = ops[0];
                let storage = ops[1];
                let pointee = ops[2];
                max_seen_id = max_seen_id.max(res_id);
                pointer_types.insert(res_id, (storage, pointee, idx));
            }
            OP_VARIABLE => {
                if ops.len() < 3 {
                    return Cow::Borrowed(words);
                }
                let ptr_ty = ops[0];
                let var_id = ops[1];
                let storage_class = ops[2];
                max_seen_id = max_seen_id.max(var_id);
                global_vars.push(GlobalVar {
                    inst_idx: idx,
                    ptr_ty,
                    var_id,
                    storage_class,
                    has_initializer: ops.len() > 3,
                });
            }
            OP_EXT_INST_IMPORT
            | OP_STRING
            | OP_DECORATION_GROUP
            | OP_TYPE_VOID
            | OP_TYPE_BOOL
            | OP_TYPE_MATRIX
            | OP_TYPE_IMAGE
            | OP_TYPE_SAMPLER
            | OP_TYPE_SAMPLED_IMAGE
            | OP_TYPE_ARRAY
            | OP_TYPE_RUNTIME_ARRAY
            | OP_TYPE_STRUCT
            | OP_TYPE_FUNCTION => {
                if let Some(&res_id) = ops.first() {
                    max_seen_id = max_seen_id.max(res_id);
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
                if let Some(&res_id) = ops.get(1) {
                    max_seen_id = max_seen_id.max(res_id);
                }
            }
            _ => {}
        }
    }

    // Resolve `OpGroupDecorate` onto member targets.
    for (group, targets) in &group_decorates {
        let group_loc = locations.get(group).copied();
        let group_comp = component_decorated.contains(group);
        let group_builtin = builtin_decorated.contains(group);
        for &target in targets {
            if let Some(loc) = group_loc
                && locations
                    .insert(target, loc)
                    .is_some_and(|prev| prev != loc)
            {
                return Cow::Borrowed(words);
            }
            if group_comp {
                component_decorated.insert(target);
            }
            if group_builtin {
                builtin_decorated.insert(target);
            }
        }
    }

    if fragment_interface.is_empty() {
        return Cow::Borrowed(words);
    }

    // Identify fragment Output variables at integer render-target locations whose pointee
    // type is `f32` or `vecK<f32>` (`K` in 2..=4).
    let mut adapted_vars: HashMap<u32, AdaptedVar> = HashMap::new();
    for gv in &global_vars {
        if gv.storage_class != STORAGE_CLASS_OUTPUT || !fragment_interface.contains(&gv.var_id) {
            continue;
        }
        if component_decorated.contains(&gv.var_id) || builtin_decorated.contains(&gv.var_id) {
            continue;
        }
        let Some(&loc) = locations.get(&gv.var_id) else {
            continue;
        };
        let Some(rt) = render_targets.get(loc as usize) else {
            continue;
        };
        let signedness = if rt.format.is_unsigned_integer() {
            Signedness::Unsigned
        } else if rt.format.is_signed_integer() {
            Signedness::Signed
        } else {
            continue;
        };
        let Some(&(ptr_storage, pointee_ty, _)) = pointer_types.get(&gv.ptr_ty) else {
            continue;
        };
        if ptr_storage != STORAGE_CLASS_OUTPUT {
            continue;
        }
        let vec_count = if float32_types.contains(&pointee_ty) {
            None
        } else if let Some(&(elem_ty, count, _)) = vector_types.get(&pointee_ty)
            && float32_types.contains(&elem_ty)
            && matches!(count, 2..=4)
        {
            Some(count)
        } else {
            continue;
        };

        // Fail closed on initializers or cross-stage interface sharing.
        if gv.has_initializer
            || non_fragment_interface.contains(&gv.var_id)
            || entry_point_fns.contains(&gv.var_id)
        {
            return Cow::Borrowed(words);
        }
        if adapted_vars
            .insert(
                gv.var_id,
                AdaptedVar {
                    inst_idx: gv.inst_idx,
                    signedness,
                    vec_count,
                },
            )
            .is_some()
        {
            return Cow::Borrowed(words);
        }
    }

    if adapted_vars.is_empty() {
        return Cow::Borrowed(words);
    }

    // Pass 2a: discover scalar `OpAccessChain` / `OpInBoundsAccessChain` derivations from
    // adapted vector output variables inside function bodies.
    let mut adapted_acs: HashMap<u32, Signedness> = HashMap::new();
    for &inst in &insts[first_function_idx..] {
        let ops = inst.operands(words);
        match inst.opcode {
            OP_LABEL => {
                if let Some(&id) = ops.first() {
                    max_seen_id = max_seen_id.max(id);
                }
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                if ops.len() < 3 {
                    return Cow::Borrowed(words);
                }
                let res_ptr_ty = ops[0];
                let ac_id = ops[1];
                let base_id = ops[2];
                max_seen_id = max_seen_id.max(ac_id);
                if let Some(&av) = adapted_vars.get(&base_id) {
                    // Only single-index scalar access chains on vector outputs are rewritable.
                    if ops.len() != 4 || av.vec_count.is_none() {
                        return Cow::Borrowed(words);
                    }
                    let Some(&(storage, pointee, _)) = pointer_types.get(&res_ptr_ty) else {
                        return Cow::Borrowed(words);
                    };
                    if storage != STORAGE_CLASS_OUTPUT || !float32_types.contains(&pointee) {
                        return Cow::Borrowed(words);
                    }
                    if adapted_vars.contains_key(&ac_id)
                        || adapted_acs.insert(ac_id, av.signedness).is_some()
                    {
                        return Cow::Borrowed(words);
                    }
                }
            }
            OP_FUNCTION
            | OP_FUNCTION_PARAMETER
            | OP_VARIABLE
            | OP_LOAD
            | OP_BITCAST
            | OP_EXT_INST
            | OP_VECTOR_SHUFFLE
            | OP_COMPOSITE_EXTRACT
            | OP_COMPOSITE_INSERT => {
                if let Some(&id) = ops.get(1) {
                    max_seen_id = max_seen_id.max(id);
                }
            }
            _ => {}
        }
    }

    // Pass 2b: fail-closed check of EVERY use of every adapted variable and derived access chain
    // across the entire module.
    let is_tracked = |id: u32| adapted_vars.contains_key(&id) || adapted_acs.contains_key(&id);

    for (idx, &inst) in insts.iter().enumerate() {
        let ops = inst.operands(words);
        if idx < first_function_idx {
            match inst.opcode {
                OP_CAPABILITY | OP_EXTENSION | OP_EXT_INST_IMPORT | OP_MEMORY_MODEL | OP_STRING
                | OP_SOURCE | OP_SOURCE_CONTINUED | OP_SOURCE_EXTENSION | OP_MODULE_PROCESSED
                | OP_NOP | OP_NO_LINE | OP_DECORATION_GROUP | OP_TYPE_VOID | OP_TYPE_BOOL
                | OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_SAMPLER => {}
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
                | OP_EXECUTION_MODE => {
                    if ops.first().is_some_and(|&id| is_tracked(id)) {
                        return Cow::Borrowed(words);
                    }
                }
                OP_ENTRY_POINT => {
                    // `fn_id` and non-fragment interface variables were checked in Pass 1;
                    // additionally ensure no derived `ac_id` appears anywhere here.
                    let Some(name_words) = spirv_string_word_len(&ops[2..]) else {
                        return Cow::Borrowed(words);
                    };
                    if adapted_acs.contains_key(&ops[1])
                        || ops[2 + name_words..]
                            .iter()
                            .any(|&id| adapted_acs.contains_key(&id))
                    {
                        return Cow::Borrowed(words);
                    }
                }
                OP_NAME => {
                    // Debug name metadata is permitted on adapted vars and access chains.
                }
                OP_DECORATE => {
                    let target = ops[0];
                    let dec = ops[1];
                    if adapted_acs.contains_key(&target) && dec != DECORATION_RELAXED_PRECISION {
                        return Cow::Borrowed(words);
                    }
                }
                OP_DECORATE_STRING => {
                    if ops.first().is_some_and(|&id| adapted_acs.contains_key(&id)) {
                        return Cow::Borrowed(words);
                    }
                }
                OP_GROUP_DECORATE => {
                    if is_tracked(ops[0])
                        || ops[1..].iter().any(|&id| adapted_acs.contains_key(&id))
                    {
                        return Cow::Borrowed(words);
                    }
                }
                OP_GROUP_MEMBER_DECORATE => {
                    if ops.first().is_some_and(|&id| is_tracked(id))
                        || ops
                            .get(1..)
                            .is_some_and(|s| s.chunks(2).any(|c| is_tracked(c[0])))
                    {
                        return Cow::Borrowed(words);
                    }
                }
                OP_DECORATE_ID => {
                    if ops.first().is_some_and(|&id| is_tracked(id))
                        || ops
                            .get(2..)
                            .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
                    {
                        return Cow::Borrowed(words);
                    }
                }
                OP_EXECUTION_MODE_ID => {
                    if ops.first().is_some_and(|&id| is_tracked(id))
                        || ops
                            .get(2..)
                            .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
                    {
                        return Cow::Borrowed(words);
                    }
                }
                OP_CONSTANT_COMPOSITE | OP_SPEC_CONSTANT_COMPOSITE => {
                    if ops.first().is_some_and(|&id| is_tracked(id))
                        || ops
                            .get(2..)
                            .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
                    {
                        return Cow::Borrowed(words);
                    }
                }
                OP_SPEC_CONSTANT_OP => {
                    if ops.first().is_some_and(|&id| is_tracked(id))
                        || ops
                            .get(3..)
                            .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
                    {
                        return Cow::Borrowed(words);
                    }
                }
                OP_TYPE_VECTOR
                | OP_TYPE_MATRIX
                | OP_TYPE_RUNTIME_ARRAY
                | OP_TYPE_SAMPLED_IMAGE
                | OP_TYPE_IMAGE => {
                    if ops.get(1).is_some_and(|&id| is_tracked(id)) {
                        return Cow::Borrowed(words);
                    }
                }
                OP_TYPE_ARRAY => {
                    if ops.get(1).is_some_and(|&id| is_tracked(id))
                        || ops.get(2).is_some_and(|&id| is_tracked(id))
                    {
                        return Cow::Borrowed(words);
                    }
                }
                OP_TYPE_STRUCT | OP_TYPE_FUNCTION => {
                    if ops
                        .get(1..)
                        .is_some_and(|s| s.iter().any(|&id| is_tracked(id)))
                    {
                        return Cow::Borrowed(words);
                    }
                }
                OP_TYPE_POINTER => {
                    if ops.get(2).is_some_and(|&id| is_tracked(id)) {
                        return Cow::Borrowed(words);
                    }
                }
                OP_VARIABLE => {
                    if adapted_vars.contains_key(&ops[1]) {
                        if ops.len() != 3 || is_tracked(ops[0]) {
                            return Cow::Borrowed(words);
                        }
                    } else if is_tracked(ops[0])
                        || is_tracked(ops[1])
                        || ops.get(3).is_some_and(|&id| is_tracked(id))
                    {
                        return Cow::Borrowed(words);
                    }
                }
                _ => {
                    if ops.iter().any(|&id| is_tracked(id)) {
                        return Cow::Borrowed(words);
                    }
                }
            }
        } else {
            match inst.opcode {
                OP_STORE => {
                    if ops.len() < 2 {
                        return Cow::Borrowed(words);
                    }
                    // Pointer (`ops[0]`) may be an adapted var or derived access chain;
                    // stored value (`ops[1]`) must not be.
                    if is_tracked(ops[1]) {
                        return Cow::Borrowed(words);
                    }
                }
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                    if ops.len() < 3 {
                        return Cow::Borrowed(words);
                    }
                    if adapted_vars.contains_key(&ops[2]) {
                        // Already validated in Pass 2a (`ops.len() == 4`, `ops[1]` in `adapted_acs`).
                        if is_tracked(ops[0]) || is_tracked(ops[3]) {
                            return Cow::Borrowed(words);
                        }
                    } else if is_tracked(ops[0])
                        || is_tracked(ops[1])
                        || is_tracked(ops[2])
                        || ops[3..].iter().any(|&id| is_tracked(id))
                    {
                        return Cow::Borrowed(words);
                    }
                }
                _ => {
                    if function_inst_uses_tracked_id(inst.opcode, ops, is_tracked) {
                        return Cow::Borrowed(words);
                    }
                }
            }
        }
    }

    // Build lookup map of existing undecorated `OpTypePointer Output <pointee>` types.
    let mut out_ptr_by_pointee: HashMap<u32, (u32, usize)> = HashMap::new();
    for (&ptr_id, &(storage, pointee, idx)) in &pointer_types {
        if storage == STORAGE_CLASS_OUTPUT && !decorated_targets.contains(&ptr_id) {
            out_ptr_by_pointee.entry(pointee).or_insert((ptr_id, idx));
        }
    }

    let Some(min_next_id) = max_seen_id.checked_add(1) else {
        return Cow::Borrowed(words);
    };
    let mut next_id = words[3].max(min_next_id);

    struct TypeAllocator {
        int32_types: HashMap<Signedness, (u32, usize)>,
        vector_by_key: HashMap<(u32, u32), (u32, usize)>,
        out_ptr_by_pointee: HashMap<u32, (u32, usize)>,
        new_type_words: Vec<u32>,
        max_reused_type_idx: Option<usize>,
    }

    impl TypeAllocator {
        fn record_reused(&mut self, idx: usize) {
            if idx != usize::MAX {
                self.max_reused_type_idx = Some(match self.max_reused_type_idx {
                    Some(prev) => prev.max(idx),
                    None => idx,
                });
            }
        }

        fn ensure_int32(&mut self, signedness: Signedness, next_id: &mut u32) -> Option<u32> {
            if let Some(&(ty_id, idx)) = self.int32_types.get(&signedness) {
                self.record_reused(idx);
                return Some(ty_id);
            }
            let ty_id = alloc_id(next_id)?;
            self.new_type_words.extend_from_slice(&[
                encode_word0(4, OP_TYPE_INT),
                ty_id,
                32,
                signedness.as_spirv(),
            ]);
            self.int32_types.insert(signedness, (ty_id, usize::MAX));
            Some(ty_id)
        }

        fn ensure_vector(&mut self, elem_ty: u32, count: u32, next_id: &mut u32) -> Option<u32> {
            if let Some(&(vec_ty, idx)) = self.vector_by_key.get(&(elem_ty, count)) {
                self.record_reused(idx);
                return Some(vec_ty);
            }
            let vec_ty = alloc_id(next_id)?;
            self.new_type_words.extend_from_slice(&[
                encode_word0(4, OP_TYPE_VECTOR),
                vec_ty,
                elem_ty,
                count,
            ]);
            self.vector_by_key
                .insert((elem_ty, count), (vec_ty, usize::MAX));
            Some(vec_ty)
        }

        fn ensure_out_ptr(&mut self, pointee_ty: u32, next_id: &mut u32) -> Option<u32> {
            if let Some(&(pid, idx)) = self.out_ptr_by_pointee.get(&pointee_ty) {
                self.record_reused(idx);
                return Some(pid);
            }
            let pid = alloc_id(next_id)?;
            self.new_type_words.extend_from_slice(&[
                encode_word0(4, OP_TYPE_POINTER),
                pid,
                STORAGE_CLASS_OUTPUT,
                pointee_ty,
            ]);
            self.out_ptr_by_pointee
                .insert(pointee_ty, (pid, usize::MAX));
            Some(pid)
        }
    }

    let mut alloc = TypeAllocator {
        int32_types,
        vector_by_key,
        out_ptr_by_pointee,
        new_type_words: Vec::new(),
        max_reused_type_idx: None,
    };

    // Deterministic ordering by `var_id` ensures byte-identical output across runs.
    let mut sorted_vars: Vec<(u32, AdaptedVar)> =
        adapted_vars.iter().map(|(&id, &v)| (id, v)).collect();
    sorted_vars.sort_by_key(|&(id, _)| id);

    let mut var_target_types: HashMap<u32, (u32, u32)> = HashMap::with_capacity(sorted_vars.len());
    for &(var_id, av) in &sorted_vars {
        let Some(scalar_ty) = alloc.ensure_int32(av.signedness, &mut next_id) else {
            return Cow::Borrowed(words);
        };
        let target_ty = if let Some(count) = av.vec_count {
            let Some(vec_ty) = alloc.ensure_vector(scalar_ty, count, &mut next_id) else {
                return Cow::Borrowed(words);
            };
            vec_ty
        } else {
            scalar_ty
        };
        let Some(ptr_ty) = alloc.ensure_out_ptr(target_ty, &mut next_id) else {
            return Cow::Borrowed(words);
        };
        var_target_types.insert(var_id, (target_ty, ptr_ty));
    }

    // Ensure scalar `OpTypePointer Output <scalar_int>` for any `OpAccessChain` signedness used.
    let mut ac_signednesses: Vec<Signedness> = adapted_acs.values().copied().collect();
    ac_signednesses.sort();
    ac_signednesses.dedup();
    let mut scalar_types_by_sign: HashMap<Signedness, (u32, u32)> = HashMap::new();
    for signedness in ac_signednesses {
        let Some(scalar_ty) = alloc.ensure_int32(signedness, &mut next_id) else {
            return Cow::Borrowed(words);
        };
        let Some(ptr_ty) = alloc.ensure_out_ptr(scalar_ty, &mut next_id) else {
            return Cow::Borrowed(words);
        };
        scalar_types_by_sign.insert(signedness, (scalar_ty, ptr_ty));
    }

    let TypeAllocator {
        new_type_words,
        max_reused_type_idx,
        ..
    } = alloc;

    let first_adapted_var_idx = adapted_vars
        .values()
        .map(|v| v.inst_idx)
        .min()
        .unwrap_or(first_function_idx);

    // If any reused existing type appeared after an adapted `OpVariable` in section 9,
    // relocate the adapted `OpVariable` declarations together with `new_type_words` right
    // before the first `OpFunction` so there are never forward type references or duplicate
    // scalar/vector type declarations.
    let relocate_vars_before_functions =
        max_reused_type_idx.is_some_and(|idx| idx >= first_adapted_var_idx);

    let mut out: Vec<u32> = Vec::with_capacity(words.len() + new_type_words.len() + 32);
    out.extend_from_slice(&words[..HEADER_WORDS]);

    let mut relocated_var_words: Vec<u32> = Vec::new();
    for (idx, &inst) in insts[..first_function_idx].iter().enumerate() {
        if !relocate_vars_before_functions && idx == first_adapted_var_idx {
            out.extend_from_slice(&new_type_words);
        }
        if inst.opcode == OP_VARIABLE {
            let ops = inst.operands(words);
            if let Some(&(_, new_ptr_ty)) = var_target_types.get(&ops[1]) {
                let rewritten = [words[inst.start], new_ptr_ty, ops[1], ops[2]];
                if relocate_vars_before_functions {
                    relocated_var_words.extend_from_slice(&rewritten);
                } else {
                    out.extend_from_slice(&rewritten);
                }
                continue;
            }
        }
        out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
    }

    if relocate_vars_before_functions {
        out.extend_from_slice(&new_type_words);
        out.extend_from_slice(&relocated_var_words);
    }

    // Rewrite function body instructions (`OpAccessChain` result pointer types and `OpStore`
    // bitcasts).
    for &inst in &insts[first_function_idx..] {
        let ops = inst.operands(words);
        match inst.opcode {
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                if let Some(&av) = adapted_vars.get(&ops[2]) {
                    let &(_, scalar_ptr_ty) = &scalar_types_by_sign[&av.signedness];
                    out.extend_from_slice(&[
                        words[inst.start],
                        scalar_ptr_ty,
                        ops[1],
                        ops[2],
                        ops[3],
                    ]);
                    continue;
                }
                out.extend_from_slice(&words[inst.start..inst.start + inst.len]);
            }
            OP_STORE => {
                let ptr_id = ops[0];
                let target_ty = if let Some(&(ty, _)) = var_target_types.get(&ptr_id) {
                    Some(ty)
                } else if let Some(&signedness) = adapted_acs.get(&ptr_id) {
                    Some(scalar_types_by_sign[&signedness].0)
                } else {
                    None
                };
                if let Some(bitcast_ty) = target_ty {
                    let Some(tmp_id) = alloc_id(&mut next_id) else {
                        return Cow::Borrowed(words);
                    };
                    out.extend_from_slice(&[
                        encode_word0(4, OP_BITCAST),
                        bitcast_ty,
                        tmp_id,
                        ops[1],
                    ]);
                    out.push(words[inst.start]);
                    out.push(ptr_id);
                    out.push(tmp_id);
                    out.extend_from_slice(&ops[2..]);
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
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::resource::Format;

    const OP_F_CONSTANT_VAL_A: u32 = 0x4123_4567;
    const OP_F_CONSTANT_VAL_B: u32 = 0xC123_4567;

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

    /// Run `spirv-val` on `words` when available on `PATH` (best-effort local check,
    /// mirrors the workspace `validate_with_spirv_val` pattern).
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
            "spirv-val rejected adapted SPIR-V:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    /// Minimal valid SPIR-V 1.3 fragment shader writing `vec4<f32>` outputs at the given
    /// locations (either direct `OpStore` or component `OpAccessChain` stores).
    struct FragBuilder {
        locations: Vec<u32>,
        use_access_chain: bool,
        scalar_f32: bool,
        predeclare_u32: bool,
        predeclare_u32_after_var: bool,
        use_group_decorate: bool,
        include_extra_load: bool,
        include_ac_load: bool,
        include_copy_memory: bool,
        include_fn_call_arg: bool,
        store_mem_operands: Vec<u32>,
        extra_vertex_entry_sharing_var: bool,
    }

    impl Default for FragBuilder {
        fn default() -> Self {
            Self {
                locations: vec![0],
                use_access_chain: false,
                scalar_f32: false,
                predeclare_u32: false,
                predeclare_u32_after_var: false,
                use_group_decorate: false,
                include_extra_load: false,
                include_ac_load: false,
                include_copy_memory: false,
                include_fn_call_arg: false,
                store_mem_operands: Vec::new(),
                extra_vertex_entry_sharing_var: false,
            }
        }
    }

    impl FragBuilder {
        fn build(&self) -> (Vec<u32>, Vec<u32>) {
            let mut next_id = 1u32;
            let mut alloc = || {
                let id = next_id;
                next_id += 1;
                id
            };

            let void_ty = alloc();
            let fn_ty = alloc();
            let main_fn = alloc();
            let f32_ty = alloc();
            let v4f32_ty = alloc();
            let out_ty = if self.scalar_f32 { f32_ty } else { v4f32_ty };
            let ptr_out_ty = alloc();
            let ptr_out_f32_ty = if self.use_access_chain {
                Some(alloc())
            } else {
                None
            };
            let u32_ty =
                if self.predeclare_u32 || self.predeclare_u32_after_var || self.use_access_chain {
                    Some(alloc())
                } else {
                    None
                };
            let c_idx0 = if self.use_access_chain {
                Some(alloc())
            } else {
                None
            };
            let c_f32_a = alloc();
            let c_f32_b = alloc();
            let c_v4 = if self.scalar_f32 { None } else { Some(alloc()) };

            let mut var_ids = Vec::new();
            for _ in &self.locations {
                var_ids.push(alloc());
            }
            let dec_group = if self.use_group_decorate {
                Some(alloc())
            } else {
                None
            };
            let extra_var = if self.include_copy_memory {
                Some(alloc())
            } else {
                None
            };
            let helper_fn_ty = if self.include_fn_call_arg {
                Some(alloc())
            } else {
                None
            };
            let helper_fn = if self.include_fn_call_arg {
                Some(alloc())
            } else {
                None
            };
            let helper_param = if self.include_fn_call_arg {
                Some(alloc())
            } else {
                None
            };
            let helper_label = if self.include_fn_call_arg {
                Some(alloc())
            } else {
                None
            };
            let entry_label = alloc();
            let vs_fn = if self.extra_vertex_entry_sharing_var {
                Some(alloc())
            } else {
                None
            };
            let vs_label = if self.extra_vertex_entry_sharing_var {
                Some(alloc())
            } else {
                None
            };

            let mut w = vec![SPIRV_MAGIC, 0x0001_0300, 0, 0, 0];
            push_inst(&mut w, OP_CAPABILITY, &[1]); // Shader
            push_inst(&mut w, OP_MEMORY_MODEL, &[0, 1]); // Logical GLSL450
            push_entry_point(&mut w, EXEC_MODEL_FRAGMENT, main_fn, "main", &var_ids);
            if let Some(vs) = vs_fn {
                push_entry_point(&mut w, 0, vs, "vs_main", &[var_ids[0]]);
            }
            push_inst(&mut w, OP_EXECUTION_MODE, &[main_fn, 7]); // OriginUpperLeft

            // Debug OpName on first var
            if let Some(&v0) = var_ids.first() {
                let mut name_ops = vec![v0];
                name_ops.extend(encode_string("out0"));
                push_inst(&mut w, OP_NAME, &name_ops);
            }

            // Decorations
            if let Some(grp) = dec_group {
                push_inst(&mut w, OP_DECORATION_GROUP, &[grp]);
                push_inst(
                    &mut w,
                    OP_DECORATE,
                    &[grp, DECORATION_LOCATION, self.locations[0]],
                );
                push_inst(&mut w, OP_GROUP_DECORATE, &[grp, var_ids[0]]);
                for (&var_id, &loc) in var_ids.iter().zip(&self.locations).skip(1) {
                    push_inst(&mut w, OP_DECORATE, &[var_id, DECORATION_LOCATION, loc]);
                }
            } else {
                for (&var_id, &loc) in var_ids.iter().zip(&self.locations) {
                    push_inst(&mut w, OP_DECORATE, &[var_id, DECORATION_LOCATION, loc]);
                }
            }

            // Types & Constants
            push_inst(&mut w, OP_TYPE_VOID, &[void_ty]);
            push_inst(&mut w, OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
            if let Some(hfty) = helper_fn_ty {
                push_inst(&mut w, OP_TYPE_FUNCTION, &[hfty, void_ty, ptr_out_ty]);
            }
            push_inst(&mut w, OP_TYPE_FLOAT, &[f32_ty, 32]);
            push_inst(&mut w, OP_TYPE_VECTOR, &[v4f32_ty, f32_ty, 4]);
            push_inst(
                &mut w,
                OP_TYPE_POINTER,
                &[ptr_out_ty, STORAGE_CLASS_OUTPUT, out_ty],
            );
            if let Some(pf) = ptr_out_f32_ty {
                push_inst(&mut w, OP_TYPE_POINTER, &[pf, STORAGE_CLASS_OUTPUT, f32_ty]);
            }
            if !self.predeclare_u32_after_var
                && let Some(u32_id) = u32_ty
            {
                push_inst(&mut w, OP_TYPE_INT, &[u32_id, 32, 0]);
            }
            if let (Some(u32_id), Some(c0)) = (u32_ty, c_idx0) {
                push_inst(&mut w, OP_CONSTANT, &[u32_id, c0, 0]);
            }
            push_inst(&mut w, OP_CONSTANT, &[f32_ty, c_f32_a, OP_F_CONSTANT_VAL_A]);
            push_inst(&mut w, OP_CONSTANT, &[f32_ty, c_f32_b, OP_F_CONSTANT_VAL_B]);
            if let Some(cv4) = c_v4 {
                push_inst(
                    &mut w,
                    OP_CONSTANT_COMPOSITE,
                    &[v4f32_ty, cv4, c_f32_a, c_f32_b, c_f32_a, c_f32_b],
                );
            }

            for &var_id in &var_ids {
                push_inst(
                    &mut w,
                    OP_VARIABLE,
                    &[ptr_out_ty, var_id, STORAGE_CLASS_OUTPUT],
                );
            }
            if let Some(ev) = extra_var {
                push_inst(&mut w, OP_VARIABLE, &[ptr_out_ty, ev, STORAGE_CLASS_OUTPUT]);
            }
            if self.predeclare_u32_after_var
                && let Some(u32_id) = u32_ty
            {
                push_inst(&mut w, OP_TYPE_INT, &[u32_id, 32, 0]);
            }

            // Optional helper function
            if let (Some(hfn), Some(hfty), Some(hparam), Some(hlabel)) =
                (helper_fn, helper_fn_ty, helper_param, helper_label)
            {
                push_inst(&mut w, OP_FUNCTION, &[void_ty, hfn, 0, hfty]);
                push_inst(&mut w, OP_FUNCTION_PARAMETER, &[ptr_out_ty, hparam]);
                push_inst(&mut w, OP_LABEL, &[hlabel]);
                push_inst(&mut w, OP_RETURN, &[]);
                push_inst(&mut w, OP_FUNCTION_END, &[]);
            }

            // Main fragment function
            push_inst(&mut w, OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
            push_inst(&mut w, OP_LABEL, &[entry_label]);

            let store_val = c_v4.unwrap_or(c_f32_a);
            for &var_id in &var_ids {
                if self.use_access_chain {
                    let ac_id = alloc();
                    push_inst(
                        &mut w,
                        OP_ACCESS_CHAIN,
                        &[ptr_out_f32_ty.unwrap(), ac_id, var_id, c_idx0.unwrap()],
                    );
                    let mut store_ops = vec![ac_id, c_f32_a];
                    store_ops.extend_from_slice(&self.store_mem_operands);
                    push_inst(&mut w, OP_STORE, &store_ops);
                    if self.include_ac_load {
                        let loaded = alloc();
                        push_inst(&mut w, OP_LOAD, &[f32_ty, loaded, ac_id]);
                    }
                } else {
                    let mut store_ops = vec![var_id, store_val];
                    store_ops.extend_from_slice(&self.store_mem_operands);
                    push_inst(&mut w, OP_STORE, &store_ops);
                }
            }

            if self.include_extra_load {
                let loaded = alloc();
                push_inst(&mut w, OP_LOAD, &[out_ty, loaded, var_ids[0]]);
            }
            if let Some(ev) = extra_var {
                push_inst(&mut w, OP_COPY_MEMORY, &[ev, var_ids[0]]);
            }
            if let Some(hfn) = helper_fn {
                let call_res = alloc();
                push_inst(
                    &mut w,
                    57, /* OpFunctionCall */
                    &[void_ty, call_res, hfn, var_ids[0]],
                );
            }

            push_inst(&mut w, OP_RETURN, &[]);
            push_inst(&mut w, OP_FUNCTION_END, &[]);

            if let (Some(vs), Some(vl)) = (vs_fn, vs_label) {
                push_inst(&mut w, OP_FUNCTION, &[void_ty, vs, 0, fn_ty]);
                push_inst(&mut w, OP_LABEL, &[vl]);
                push_inst(&mut w, OP_RETURN, &[]);
                push_inst(&mut w, OP_FUNCTION_END, &[]);
            }

            w[3] = next_id;
            (w, var_ids)
        }
    }

    #[derive(Debug)]
    struct InspectedOutput {
        var_id: u32,
        pointee_is_int: Option<(u32, u32, Option<u32>)>, // (width, signedness, vec_count)
    }

    fn inspect_outputs_and_bitcasts(words: &[u32]) -> (Vec<InspectedOutput>, usize, usize) {
        let mut int_types: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut vec_types: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut ptr_types: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut vars: Vec<(u32, u32)> = Vec::new();
        let mut bitcasts = 0usize;
        let mut int32_decl_count = 0usize;

        let mut at = HEADER_WORDS;
        while at < words.len() {
            let wc = (words[at] >> 16) as usize;
            let op = words[at] & 0xFFFF;
            let ops = &words[at + 1..at + wc];
            match op {
                OP_TYPE_INT => {
                    int_types.insert(ops[0], (ops[1], ops[2]));
                    if ops[1] == 32 {
                        int32_decl_count += 1;
                    }
                }
                OP_TYPE_VECTOR => {
                    vec_types.insert(ops[0], (ops[1], ops[2]));
                }
                OP_TYPE_POINTER => {
                    ptr_types.insert(ops[0], (ops[1], ops[2]));
                }
                OP_VARIABLE if ops[2] == STORAGE_CLASS_OUTPUT => {
                    vars.push((ops[1], ops[0]));
                }
                OP_BITCAST => {
                    bitcasts += 1;
                }
                _ => {}
            }
            at += wc;
        }

        let inspected = vars
            .into_iter()
            .map(|(var_id, ptr_ty)| {
                let &(_, pointee) = &ptr_types[&ptr_ty];
                let pointee_is_int = if let Some(&(w, s)) = int_types.get(&pointee) {
                    Some((w, s, None))
                } else if let Some(&(elem, count)) = vec_types.get(&pointee) {
                    int_types.get(&elem).map(|&(w, s)| (w, s, Some(count)))
                } else {
                    None
                };
                InspectedOutput {
                    var_id,
                    pointee_is_int,
                }
            })
            .collect();
        (inspected, bitcasts, int32_decl_count)
    }

    #[test]
    fn float_only_render_targets_take_zero_alloc_borrowed_fast_path() {
        let (spv, _) = FragBuilder {
            locations: vec![0, 1],
            ..Default::default()
        }
        .build();
        let rts = [
            RenderTargetState::new(Format::R8G8B8A8Unorm),
            RenderTargetState::new(Format::R16G16B16A16Float),
        ];
        let res = adapt_fragment_outputs_for_render_targets(&spv, &rts);
        assert!(matches!(res, Cow::Borrowed(_)));
        assert!(std::ptr::eq(res.as_ptr(), spv.as_ptr()));
    }

    #[test]
    fn single_integer_formats_rewrite_outputs_and_are_idempotent() {
        let cases = [
            (Format::R8Uint, 0u32),
            (Format::R16Uint, 0u32),
            (Format::R32Uint, 0u32),
            (Format::R32G32Uint, 0u32),
            (Format::R32G32B32A32Uint, 0u32),
            (Format::R8Sint, 1u32),
            (Format::R32Sint, 1u32),
            (Format::R32G32B32A32Sint, 1u32),
        ];

        let (spv, vars) = FragBuilder::default().build();
        validate_with_spirv_val_if_present(&spv);

        for (fmt, expected_sign) in cases {
            let rts = [RenderTargetState::new(fmt)];
            let adapted = adapt_fragment_outputs_for_render_targets(&spv, &rts);
            let Cow::Owned(ref words) = adapted else {
                panic!("expected Owned rewrite for {fmt:?}");
            };
            validate_with_spirv_val_if_present(words);
            assert!(words[3] > spv[3], "header bound must increase for {fmt:?}");

            let (outputs, bitcasts, _) = inspect_outputs_and_bitcasts(words);
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0].var_id, vars[0]);
            assert_eq!(
                outputs[0].pointee_is_int,
                Some((32, expected_sign, Some(4))),
                "format {fmt:?} should keep 32-bit int width"
            );
            assert_eq!(bitcasts, 1);

            // Idempotence: a second pass returns Borrowed unchanged.
            let second = adapt_fragment_outputs_for_render_targets(words, &rts);
            assert!(matches!(second, Cow::Borrowed(_)));
            assert!(std::ptr::eq(second.as_ptr(), words.as_ptr()));
        }
    }

    #[test]
    fn mixed_mrt_adapts_only_integer_slots_and_preserves_float_slots() {
        let (spv, vars) = FragBuilder {
            locations: vec![0, 1, 2],
            ..Default::default()
        }
        .build();
        let rts = [
            RenderTargetState::new(Format::R16G16B16A16Float),
            RenderTargetState::new(Format::R32Uint),
            RenderTargetState::new(Format::R32Sint),
        ];

        let adapted = adapt_fragment_outputs_for_render_targets(&spv, &rts);
        let Cow::Owned(ref words) = adapted else {
            panic!("expected Owned rewrite for mixed MRT");
        };
        validate_with_spirv_val_if_present(words);

        let (outputs, bitcasts, _) = inspect_outputs_and_bitcasts(words);
        assert_eq!(outputs.len(), 3);
        assert_eq!(outputs[0].var_id, vars[0]);
        assert_eq!(
            outputs[0].pointee_is_int, None,
            "loc 0 float RT stays float"
        );
        assert_eq!(outputs[1].var_id, vars[1]);
        assert_eq!(outputs[1].pointee_is_int, Some((32, 0, Some(4))));
        assert_eq!(outputs[2].var_id, vars[2]);
        assert_eq!(outputs[2].pointee_is_int, Some((32, 1, Some(4))));
        assert_eq!(bitcasts, 2);
    }

    #[test]
    fn scalar_f32_output_adapts_to_scalar_int32() {
        let (spv, vars) = FragBuilder {
            scalar_f32: true,
            ..Default::default()
        }
        .build();
        let rts = [RenderTargetState::new(Format::R32Uint)];
        let adapted = adapt_fragment_outputs_for_render_targets(&spv, &rts);
        let Cow::Owned(ref words) = adapted else {
            panic!("expected Owned rewrite for scalar output");
        };
        validate_with_spirv_val_if_present(words);

        let (outputs, bitcasts, _) = inspect_outputs_and_bitcasts(words);
        assert_eq!(outputs[0].var_id, vars[0]);
        assert_eq!(outputs[0].pointee_is_int, Some((32, 0, None)));
        assert_eq!(bitcasts, 1);
    }

    #[test]
    fn access_chain_scalar_stores_rewrite_pointer_and_preserve_mem_operands() {
        let (spv, vars) = FragBuilder {
            use_access_chain: true,
            store_mem_operands: vec![0x2, 4], // Aligned 4
            ..Default::default()
        }
        .build();
        validate_with_spirv_val_if_present(&spv);
        let rts = [RenderTargetState::new(Format::R32Uint)];
        let adapted = adapt_fragment_outputs_for_render_targets(&spv, &rts);
        let Cow::Owned(ref words) = adapted else {
            panic!("expected Owned rewrite for access-chain store");
        };
        validate_with_spirv_val_if_present(words);

        let (outputs, bitcasts, int32_decls) = inspect_outputs_and_bitcasts(words);
        assert_eq!(outputs[0].var_id, vars[0]);
        assert_eq!(outputs[0].pointee_is_int, Some((32, 0, Some(4))));
        assert_eq!(bitcasts, 1);
        assert_eq!(int32_decls, 1, "must reuse predeclared OpTypeInt 32 0");

        // Verify OpStore preserved the trailing Aligned 4 memory operands.
        let mut saw_aligned_store = false;
        let mut at = HEADER_WORDS;
        while at < words.len() {
            let wc = (words[at] >> 16) as usize;
            let op = words[at] & 0xFFFF;
            let ops = &words[at + 1..at + wc];
            if op == OP_STORE && ops.len() == 4 && ops[2] == 0x2 && ops[3] == 4 {
                saw_aligned_store = true;
            }
            at += wc;
        }
        assert!(
            saw_aligned_store,
            "OpStore memory operands must be preserved"
        );
    }

    #[test]
    fn reuses_interleaved_int32_declared_after_output_var_without_forward_refs() {
        let (spv, vars) = FragBuilder {
            predeclare_u32_after_var: true,
            ..Default::default()
        }
        .build();
        validate_with_spirv_val_if_present(&spv);
        let rts = [RenderTargetState::new(Format::R32Uint)];
        let adapted = adapt_fragment_outputs_for_render_targets(&spv, &rts);
        let Cow::Owned(ref words) = adapted else {
            panic!("expected Owned rewrite for interleaved OpTypeInt");
        };
        validate_with_spirv_val_if_present(words);

        let (outputs, bitcasts, int32_decls) = inspect_outputs_and_bitcasts(words);
        assert_eq!(outputs[0].var_id, vars[0]);
        assert_eq!(outputs[0].pointee_is_int, Some((32, 0, Some(4))));
        assert_eq!(bitcasts, 1);
        assert_eq!(
            int32_decls, 1,
            "must not duplicate OpTypeInt 32 0 even when declared after OpVariable"
        );
    }

    #[test]
    fn group_decorate_location_is_adapted() {
        let (spv, vars) = FragBuilder {
            use_group_decorate: true,
            ..Default::default()
        }
        .build();
        let rts = [RenderTargetState::new(Format::R32Uint)];
        let adapted = adapt_fragment_outputs_for_render_targets(&spv, &rts);
        let Cow::Owned(ref words) = adapted else {
            panic!("expected Owned rewrite for OpGroupDecorate location");
        };
        let (outputs, bitcasts, _) = inspect_outputs_and_bitcasts(words);
        assert_eq!(outputs[0].var_id, vars[0]);
        assert_eq!(outputs[0].pointee_is_int, Some((32, 0, Some(4))));
        assert_eq!(bitcasts, 1);
    }

    #[test]
    fn fail_closed_on_unsupported_uses_of_adapted_var_or_access_chain() {
        let rts = [RenderTargetState::new(Format::R32Uint)];

        // Direct OpLoad of output variable.
        let (spv_load, _) = FragBuilder {
            include_extra_load: true,
            ..Default::default()
        }
        .build();
        assert!(matches!(
            adapt_fragment_outputs_for_render_targets(&spv_load, &rts),
            Cow::Borrowed(_)
        ));

        // OpLoad through derived OpAccessChain.
        let (spv_ac_load, _) = FragBuilder {
            use_access_chain: true,
            include_ac_load: true,
            ..Default::default()
        }
        .build();
        assert!(matches!(
            adapt_fragment_outputs_for_render_targets(&spv_ac_load, &rts),
            Cow::Borrowed(_)
        ));

        // OpCopyMemory referencing output variable.
        let (spv_copy, _) = FragBuilder {
            include_copy_memory: true,
            ..Default::default()
        }
        .build();
        assert!(matches!(
            adapt_fragment_outputs_for_render_targets(&spv_copy, &rts),
            Cow::Borrowed(_)
        ));

        // OpFunctionCall passing output variable as argument.
        let (spv_call, _) = FragBuilder {
            include_fn_call_arg: true,
            ..Default::default()
        }
        .build();
        assert!(matches!(
            adapt_fragment_outputs_for_render_targets(&spv_call, &rts),
            Cow::Borrowed(_)
        ));

        // Output variable shared with a non-Fragment entry point.
        let (spv_shared, _) = FragBuilder {
            extra_vertex_entry_sharing_var: true,
            ..Default::default()
        }
        .build();
        assert!(matches!(
            adapt_fragment_outputs_for_render_targets(&spv_shared, &rts),
            Cow::Borrowed(_)
        ));
    }

    #[test]
    fn literal_operand_matching_var_id_does_not_false_positive_bail() {
        // Construct a valid shader whose adapted output variable has ID `2`, and also
        // includes `OpCompositeExtract %f32 %x %v 2` (literal index `2` == var ID!).
        let mut w = vec![SPIRV_MAGIC, 0x0001_0300, 0, 15, 0];
        push_inst(&mut w, OP_CAPABILITY, &[1]);
        push_inst(&mut w, OP_MEMORY_MODEL, &[0, 1]);
        push_entry_point(&mut w, EXEC_MODEL_FRAGMENT, 1, "main", &[2]);
        push_inst(&mut w, OP_EXECUTION_MODE, &[1, 7]);
        push_inst(&mut w, OP_DECORATE, &[2, DECORATION_LOCATION, 0]);
        push_inst(&mut w, OP_TYPE_VOID, &[3]);
        push_inst(&mut w, OP_TYPE_FUNCTION, &[4, 3]);
        push_inst(&mut w, OP_TYPE_FLOAT, &[5, 32]);
        push_inst(&mut w, OP_TYPE_VECTOR, &[6, 5, 4]);
        push_inst(&mut w, OP_TYPE_POINTER, &[7, STORAGE_CLASS_OUTPUT, 6]);
        push_inst(&mut w, OP_CONSTANT, &[5, 8, OP_F_CONSTANT_VAL_A]);
        push_inst(&mut w, OP_CONSTANT_COMPOSITE, &[6, 9, 8, 8, 8, 8]);
        // Output variable intentionally gets ID `2`!
        push_inst(&mut w, OP_VARIABLE, &[7, 2, STORAGE_CLASS_OUTPUT]);
        push_inst(&mut w, OP_FUNCTION, &[3, 1, 0, 4]);
        push_inst(&mut w, OP_LABEL, &[10]);
        // Literal component index `2` equals adapted `var_id == 2`!
        push_inst(&mut w, OP_COMPOSITE_EXTRACT, &[5, 11, 9, 2]);
        push_inst(
            &mut w,
            80, /* OpCompositeConstruct */
            &[6, 12, 11, 11, 11, 11],
        );
        push_inst(&mut w, OP_STORE, &[2, 12]);
        push_inst(&mut w, OP_RETURN, &[]);
        push_inst(&mut w, OP_FUNCTION_END, &[]);
        validate_with_spirv_val_if_present(&w);

        let rts = [RenderTargetState::new(Format::R32Uint)];
        let adapted = adapt_fragment_outputs_for_render_targets(&w, &rts);
        let Cow::Owned(ref words) = adapted else {
            panic!("literal operand equal to var_id must not trigger false-positive bail");
        };
        validate_with_spirv_val_if_present(words);
    }

    #[test]
    fn malformed_or_truncated_inputs_return_borrowed_without_panicking() {
        let rts = [RenderTargetState::new(Format::R32Uint)];

        let bad_cases: Vec<Vec<u32>> = vec![
            vec![],
            vec![SPIRV_MAGIC, 0x0001_0300, 0, 10], // < 5 words
            vec![0xDEAD_BEEF, 0x0001_0300, 0, 10, 0], // wrong magic
            vec![SPIRV_MAGIC, 0x0001_0300, 0, 0, 0], // zero bound
            vec![SPIRV_MAGIC, 0x0001_0300, 0, 10, 0, 0x0000_0011], // wc == 0
            vec![
                SPIRV_MAGIC,
                0x0001_0300,
                0,
                10,
                0,
                (10 << 16) | OP_CAPABILITY,
            ], // truncated inst
            vec![
                SPIRV_MAGIC,
                0x0001_0300,
                0,
                10,
                0,
                (4 << 16) | OP_ENTRY_POINT,
                EXEC_MODEL_FRAGMENT,
                1,
                0x4141_4141, // unterminated string
            ],
            vec![
                SPIRV_MAGIC,
                0x0001_0300,
                0,
                10,
                0,
                (2 << 16) | OP_DECORATE,
                1, // missing decoration word
            ],
        ];

        for bad in &bad_cases {
            let res = adapt_fragment_outputs_for_render_targets(bad, &rts);
            assert!(matches!(res, Cow::Borrowed(_)));
            assert_eq!(res.as_ref(), bad.as_slice());
        }

        // Bound at u32::MAX must fail closed rather than overflow.
        let (mut spv_max_bound, _) = FragBuilder::default().build();
        spv_max_bound[3] = u32::MAX;
        let res = adapt_fragment_outputs_for_render_targets(&spv_max_bound, &rts);
        assert!(matches!(res, Cow::Borrowed(_)));
    }

    #[test]
    fn in_bounds_access_chain_and_unmatched_locations_or_builtins_handled_cleanly() {
        // Shader with:
        // - Location 0 (R32Uint) written via OpInBoundsAccessChain
        // - Location 2 (out of range of render_targets.len() == 1) stays float
        // - BuiltIn FragDepth stays float
        let mut w = vec![SPIRV_MAGIC, 0x0001_0300, 0, 22, 0];
        push_inst(&mut w, OP_CAPABILITY, &[1]);
        push_inst(&mut w, OP_MEMORY_MODEL, &[0, 1]);
        push_entry_point(&mut w, EXEC_MODEL_FRAGMENT, 3, "main", &[11, 12, 13]);
        push_inst(&mut w, OP_EXECUTION_MODE, &[3, 7]); // OriginUpperLeft
        push_inst(&mut w, OP_EXECUTION_MODE, &[3, 12]); // DepthReplacing
        push_inst(&mut w, OP_DECORATE, &[11, DECORATION_LOCATION, 0]);
        push_inst(&mut w, OP_DECORATE, &[12, DECORATION_LOCATION, 2]);
        push_inst(
            &mut w,
            OP_DECORATE,
            &[13, DECORATION_BUILT_IN, 22 /* FragDepth */],
        );
        push_inst(&mut w, OP_TYPE_VOID, &[1]);
        push_inst(&mut w, OP_TYPE_FUNCTION, &[2, 1]);
        push_inst(&mut w, OP_TYPE_FLOAT, &[4, 32]);
        push_inst(&mut w, OP_TYPE_VECTOR, &[5, 4, 4]);
        push_inst(&mut w, OP_TYPE_POINTER, &[6, STORAGE_CLASS_OUTPUT, 5]);
        push_inst(&mut w, OP_TYPE_POINTER, &[7, STORAGE_CLASS_OUTPUT, 4]);
        push_inst(&mut w, OP_TYPE_INT, &[8, 32, 0]);
        push_inst(&mut w, OP_CONSTANT, &[8, 9, 0]);
        push_inst(&mut w, OP_CONSTANT, &[4, 10, OP_F_CONSTANT_VAL_A]);
        push_inst(&mut w, OP_CONSTANT_COMPOSITE, &[5, 14, 10, 10, 10, 10]);
        push_inst(&mut w, OP_VARIABLE, &[6, 11, STORAGE_CLASS_OUTPUT]);
        push_inst(&mut w, OP_VARIABLE, &[6, 12, STORAGE_CLASS_OUTPUT]);
        push_inst(&mut w, OP_VARIABLE, &[7, 13, STORAGE_CLASS_OUTPUT]);
        push_inst(&mut w, OP_FUNCTION, &[1, 3, 0, 2]);
        push_inst(&mut w, OP_LABEL, &[15]);
        push_inst(&mut w, OP_IN_BOUNDS_ACCESS_CHAIN, &[7, 16, 11, 9]);
        push_inst(&mut w, OP_STORE, &[16, 10]);
        push_inst(&mut w, OP_STORE, &[12, 14]);
        push_inst(&mut w, OP_STORE, &[13, 10]);
        push_inst(&mut w, OP_RETURN, &[]);
        push_inst(&mut w, OP_FUNCTION_END, &[]);
        validate_with_spirv_val_if_present(&w);

        let rts = [RenderTargetState::new(Format::R32Uint)];
        let adapted = adapt_fragment_outputs_for_render_targets(&w, &rts);
        let Cow::Owned(ref words) = adapted else {
            panic!("expected Owned rewrite for OpInBoundsAccessChain");
        };
        validate_with_spirv_val_if_present(words);
        let (outputs, bitcasts, int32_decls) = inspect_outputs_and_bitcasts(words);
        assert_eq!(outputs.len(), 3);
        assert_eq!(outputs[0].pointee_is_int, Some((32, 0, Some(4))));
        assert_eq!(
            outputs[1].pointee_is_int, None,
            "out-of-range Location 2 stays float"
        );
        assert_eq!(
            outputs[2].pointee_is_int, None,
            "BuiltIn FragDepth stays float"
        );
        assert_eq!(bitcasts, 1);
        assert_eq!(int32_decls, 1);
    }

    #[test]
    fn fail_closed_on_zero_index_access_chain_and_variable_initializer() {
        let rts = [RenderTargetState::new(Format::R32Uint)];

        // 1. OpAccessChain with 0 indices (returns vector pointer, not scalar pointer).
        let mut w_zero_idx = vec![SPIRV_MAGIC, 0x0001_0300, 0, 15, 0];
        push_inst(&mut w_zero_idx, OP_CAPABILITY, &[1]);
        push_inst(&mut w_zero_idx, OP_MEMORY_MODEL, &[0, 1]);
        push_entry_point(&mut w_zero_idx, EXEC_MODEL_FRAGMENT, 3, "main", &[8]);
        push_inst(&mut w_zero_idx, OP_EXECUTION_MODE, &[3, 7]);
        push_inst(&mut w_zero_idx, OP_DECORATE, &[8, DECORATION_LOCATION, 0]);
        push_inst(&mut w_zero_idx, OP_TYPE_VOID, &[1]);
        push_inst(&mut w_zero_idx, OP_TYPE_FUNCTION, &[2, 1]);
        push_inst(&mut w_zero_idx, OP_TYPE_FLOAT, &[4, 32]);
        push_inst(&mut w_zero_idx, OP_TYPE_VECTOR, &[5, 4, 4]);
        push_inst(
            &mut w_zero_idx,
            OP_TYPE_POINTER,
            &[6, STORAGE_CLASS_OUTPUT, 5],
        );
        push_inst(&mut w_zero_idx, OP_CONSTANT, &[4, 7, OP_F_CONSTANT_VAL_A]);
        push_inst(&mut w_zero_idx, OP_CONSTANT_COMPOSITE, &[5, 9, 7, 7, 7, 7]);
        push_inst(&mut w_zero_idx, OP_VARIABLE, &[6, 8, STORAGE_CLASS_OUTPUT]);
        push_inst(&mut w_zero_idx, OP_FUNCTION, &[1, 3, 0, 2]);
        push_inst(&mut w_zero_idx, OP_LABEL, &[10]);
        push_inst(&mut w_zero_idx, OP_ACCESS_CHAIN, &[6, 11, 8]); // 0 indices!
        push_inst(&mut w_zero_idx, OP_STORE, &[11, 9]);
        push_inst(&mut w_zero_idx, OP_RETURN, &[]);
        push_inst(&mut w_zero_idx, OP_FUNCTION_END, &[]);
        assert!(matches!(
            adapt_fragment_outputs_for_render_targets(&w_zero_idx, &rts),
            Cow::Borrowed(_)
        ));

        // 2. OpVariable with initializer operand.
        let mut w_init = vec![SPIRV_MAGIC, 0x0001_0300, 0, 15, 0];
        push_inst(&mut w_init, OP_CAPABILITY, &[1]);
        push_inst(&mut w_init, OP_MEMORY_MODEL, &[0, 1]);
        push_entry_point(&mut w_init, EXEC_MODEL_FRAGMENT, 3, "main", &[8]);
        push_inst(&mut w_init, OP_EXECUTION_MODE, &[3, 7]);
        push_inst(&mut w_init, OP_DECORATE, &[8, DECORATION_LOCATION, 0]);
        push_inst(&mut w_init, OP_TYPE_VOID, &[1]);
        push_inst(&mut w_init, OP_TYPE_FUNCTION, &[2, 1]);
        push_inst(&mut w_init, OP_TYPE_FLOAT, &[4, 32]);
        push_inst(&mut w_init, OP_TYPE_VECTOR, &[5, 4, 4]);
        push_inst(&mut w_init, OP_TYPE_POINTER, &[6, STORAGE_CLASS_OUTPUT, 5]);
        push_inst(&mut w_init, OP_CONSTANT, &[4, 7, OP_F_CONSTANT_VAL_A]);
        push_inst(&mut w_init, OP_CONSTANT_COMPOSITE, &[5, 9, 7, 7, 7, 7]);
        push_inst(&mut w_init, OP_VARIABLE, &[6, 8, STORAGE_CLASS_OUTPUT, 9]); // initializer!
        push_inst(&mut w_init, OP_FUNCTION, &[1, 3, 0, 2]);
        push_inst(&mut w_init, OP_LABEL, &[10]);
        push_inst(&mut w_init, OP_STORE, &[8, 9]);
        push_inst(&mut w_init, OP_RETURN, &[]);
        push_inst(&mut w_init, OP_FUNCTION_END, &[]);
        assert!(matches!(
            adapt_fragment_outputs_for_render_targets(&w_init, &rts),
            Cow::Borrowed(_)
        ));
    }
}
