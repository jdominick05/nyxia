//! Structural verification of Gantry's software BVH ray recorder.
//!
//! `BvhTelemetry::CountersAndRaySamplesAt` adds one function per module that writes sampled rays
//! through the telemetry device address and reads the node at an already translated address. It is
//! accepted only when it matches, instruction for instruction, the recorder the pinned `gfx10-spv`
//! emits for a canned BVH program, and only when every call passes the translation hook's result (or
//! zero) as the address to read. A verified recorder is opaque to the guest-address analysis: its
//! accesses are neither guest accesses nor sites to translate.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use gfx10_spv::io::Io;
use gfx10_spv::ir;
use gfx10_spv::spirv::{
    BvhAddressMode, BvhFloatMode, BvhMode, BvhSpec, BvhTelemetry, EmitOptions, RootBlock,
    RootShape, SgprBinding, emit_compute_root_with,
};

const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_U_CONVERT: u16 = 113;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_PHI: u16 = 245;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;
const OP_ATOMIC_LOAD: u16 = 227;
const OP_ATOMIC_I_ADD: u16 = 234;

/// Position of the telemetry address among the recorder's arguments.
const RECORDER_ARG_TELEMETRY: usize = 0;
/// Position of the translated node address among the recorder's arguments.
const RECORDER_ARG_RESOLVED: usize = 6;
/// The recorder's parameter count.
const RECORDER_PARAMS: usize = 26;

/// Stands for "any 32-bit constant" in the reference: the shader tag differs per module.
const TAG_SENTINEL: u32 = 0x5AFE_7A60;

/// One operand of a canonical instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Tok {
    Op(u16),
    Lit(u32),
    /// An id defined in the function, numbered in order of first appearance.
    Local(u32),
    Const(String, u64),
    Type(String),
    Global(String),
    ExtSet,
}

struct Inst<'a> {
    op: u16,
    ops: &'a [u32],
}

fn instructions(words: &[u32]) -> Option<Vec<Inst<'_>>> {
    let mut out = Vec::new();
    let mut at = 5usize;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return None;
        }
        out.push(Inst {
            op: (words[at] & 0xFFFF) as u16,
            ops: &words[at + 1..at + count],
        });
        at += count;
    }
    Some(out)
}

/// The module-level definitions a function body refers to.
#[derive(Default)]
struct Globals {
    types: HashMap<u32, String>,
    /// `id -> (type signature, value)`.
    constants: HashMap<u32, (String, u64)>,
    /// `id -> "storage class:pointer type"`.
    variables: HashMap<u32, String>,
    ext_sets: HashSet<u32>,
}

fn globals(insts: &[Inst<'_>]) -> Globals {
    let mut g = Globals::default();
    for inst in insts {
        let ops = inst.ops;
        let ty = |g: &Globals, id: u32| g.types.get(&id).cloned().unwrap_or_default();
        match inst.op {
            OP_FUNCTION => break,
            OP_TYPE_VOID if ops.len() == 1 => {
                g.types.insert(ops[0], "void".into());
            }
            OP_TYPE_BOOL if ops.len() == 1 => {
                g.types.insert(ops[0], "bool".into());
            }
            OP_TYPE_INT if ops.len() == 3 => {
                g.types.insert(ops[0], format!("i{}:{}", ops[1], ops[2]));
            }
            OP_TYPE_FLOAT if ops.len() >= 2 => {
                g.types.insert(ops[0], format!("f{}", ops[1]));
            }
            OP_TYPE_VECTOR if ops.len() == 3 => {
                let sig = format!("v({})x{}", ty(&g, ops[1]), ops[2]);
                g.types.insert(ops[0], sig);
            }
            OP_TYPE_STRUCT if !ops.is_empty() => {
                let members: Vec<String> = ops[1..].iter().map(|&m| ty(&g, m)).collect();
                g.types
                    .insert(ops[0], format!("s{{{}}}", members.join(",")));
            }
            OP_TYPE_POINTER if ops.len() == 3 => {
                let sig = format!("p{}({})", ops[1], ty(&g, ops[2]));
                g.types.insert(ops[0], sig);
            }
            OP_CONSTANT_TRUE | OP_CONSTANT_FALSE if ops.len() == 2 => {
                let value = u64::from(inst.op == OP_CONSTANT_TRUE);
                g.constants.insert(ops[1], (ty(&g, ops[0]), value));
            }
            OP_CONSTANT if ops.len() == 3 => {
                g.constants
                    .insert(ops[1], (ty(&g, ops[0]), u64::from(ops[2])));
            }
            OP_CONSTANT if ops.len() == 4 => {
                let value = u64::from(ops[2]) | (u64::from(ops[3]) << 32);
                g.constants.insert(ops[1], (ty(&g, ops[0]), value));
            }
            OP_VARIABLE if ops.len() >= 3 => {
                let sig = format!("{}:{}", ops[2], ty(&g, ops[0]));
                g.variables.insert(ops[1], sig);
            }
            OP_EXT_INST_IMPORT if !ops.is_empty() => {
                g.ext_sets.insert(ops[0]);
            }
            _ => {}
        }
    }
    g
}

/// `(function id, body)` of every function with the recorder's signature.
fn candidates<'a, 'b>(insts: &'b [Inst<'a>], g: &Globals) -> Vec<(u32, &'b [Inst<'a>])> {
    let mut expected: Vec<&str> =
        vec!["i64:0", "bool", "i32:0", "i64:0", "i32:0", "i64:0", "i64:0"];
    expected.extend(["bool"; 4]);
    expected.extend(["i32:0"; 14]);
    expected.push("s{i32:0,i32:0,i32:0,i32:0}");
    debug_assert_eq!(expected.len(), RECORDER_PARAMS);

    let mut out = Vec::new();
    let mut start = None;
    for (i, inst) in insts.iter().enumerate() {
        match inst.op {
            OP_FUNCTION => start = Some(i),
            OP_FUNCTION_END => {
                let Some(from) = start.take() else { continue };
                let body = &insts[from..i];
                let header = body[0].ops;
                if header.len() != 4 || g.types.get(&header[0]).map(String::as_str) != Some("void")
                {
                    continue;
                }
                let params = body[1..]
                    .iter()
                    .take_while(|p| p.op == OP_FUNCTION_PARAMETER);
                let matches = params.clone().count() == RECORDER_PARAMS
                    && params.zip(&expected).all(|(p, want)| {
                        p.ops.len() == 2
                            && g.types.get(&p.ops[0]).map(String::as_str) == Some(*want)
                    });
                if matches {
                    out.push((header[1], body));
                }
            }
            _ => {}
        }
    }
    out
}

/// What each operand of an instruction is.
#[derive(Clone, Copy)]
enum Kind {
    Ty,
    /// An id: a result, a local value, a label, a constant or a global variable.
    Id,
    Lit,
    Set,
}

/// Operand kinds of the instructions a recorder may contain; anything else is not one.
fn operand_kinds(op: u16, len: usize) -> Option<Vec<Kind>> {
    use Kind::{Id, Lit, Set, Ty};
    let pad = |mut head: Vec<Kind>, rest: Kind| {
        while head.len() < len {
            head.push(rest);
        }
        head
    };
    let kinds = match op {
        OP_FUNCTION_PARAMETER => vec![Ty, Id],
        OP_LABEL | OP_BRANCH => vec![Id],
        OP_RETURN => vec![],
        OP_SELECTION_MERGE => vec![Id, Lit],
        OP_BRANCH_CONDITIONAL if len == 3 => vec![Id, Id, Id],
        OP_LOAD => pad(vec![Ty, Id, Id], Lit),
        OP_STORE => pad(vec![Id, Id], Lit),
        OP_ATOMIC_LOAD => vec![Ty, Id, Id, Id, Id],
        OP_ATOMIC_I_ADD => vec![Ty, Id, Id, Id, Id, Id],
        OP_PHI => pad(vec![Ty, Id], Id),
        OP_COMPOSITE_EXTRACT => pad(vec![Ty, Id, Id], Lit),
        OP_EXT_INST => pad(vec![Ty, Id, Set, Lit], Id),
        // OpUConvert, OpConvertUToPtr, OpBitcast, OpLogicalNot.
        113 | 120 | 124 | 168 => vec![Ty, Id, Id],
        // OpSelect.
        169 => vec![Ty, Id, Id, Id, Id],
        // Integer add/sub/mul/div/mod, comparisons, logical and bitwise binary operations.
        128 | 130 | 132 | 134 | 137 | 166 | 167 | 170..=179 | 194..=199 => vec![Ty, Id, Id, Id],
        _ => return None,
    };
    (kinds.len() == len).then_some(kinds)
}

/// The function's instructions with every id replaced by what it stands for.
fn canonical(body: &[Inst<'_>], g: &Globals) -> Option<Vec<Tok>> {
    let mut locals: HashMap<u32, u32> = HashMap::new();
    let mut out = Vec::with_capacity(body.len() * 4);
    for inst in &body[1..] {
        out.push(Tok::Op(inst.op));
        let kinds = operand_kinds(inst.op, inst.ops.len())?;
        for (&word, kind) in inst.ops.iter().zip(kinds) {
            out.push(match kind {
                Kind::Lit => Tok::Lit(word),
                Kind::Ty => Tok::Type(g.types.get(&word)?.clone()),
                Kind::Set => {
                    g.ext_sets.contains(&word).then_some(())?;
                    Tok::ExtSet
                }
                Kind::Id => {
                    if let Some((ty, value)) = g.constants.get(&word) {
                        Tok::Const(ty.clone(), *value)
                    } else if let Some(var) = g.variables.get(&word) {
                        Tok::Global(var.clone())
                    } else {
                        let next = u32::try_from(locals.len()).ok()?;
                        Tok::Local(*locals.entry(word).or_insert(next))
                    }
                }
            });
        }
    }
    Some(out)
}

/// The ray sampling telemetry of the reference.
fn sampling() -> BvhTelemetry {
    BvhTelemetry::CountersAndRaySamplesAt {
        field: 1,
        lo_dword: 0,
        sample_offset: crate::rt_control::BVH_RAY_SAMPLE_OFFSET,
        shader_tag: TAG_SENTINEL,
    }
}

/// The words of a canned traversal program compiled the way FSSM compute shaders are.
fn canned_module(telemetry: BvhTelemetry) -> Option<Vec<u32>> {
    // v0..v11 = 0, then image_bvh64_intersect_ray v[0:3], v[0:11], s[0:3] and s_endpgm.
    let mut isa: Vec<u32> = (0..12u32).map(|r| 0x7E00_0280 | (r << 17)).collect();
    isa.extend([
        0xF000_0000 | ((0xE7 & 0x7F) << 18) | (1 << 15) | (1 << 12) | (0xF << 8) | 1,
        0,
    ]);
    isa.push(0xBF81_0000);
    emit_traversal(&isa, false, BvhFloatMode::CheckedPortable, telemetry)
}

/// A traversal program compiled with the options of an FSSM compute shader that bear on what the
/// recorder looks like.
fn emit_traversal(
    isa: &[u32],
    wave64: bool,
    float_mode: BvhFloatMode,
    telemetry: BvhTelemetry,
) -> Option<Vec<u32>> {
    let bytes: Vec<u8> = isa.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = ir::build(&bytes, wave64, 256).ok()?;
    let root =
        RootBlock::layout(&[RootShape::Constants(4), RootShape::Constants(2)], false).ok()?;
    let bindings: Vec<(u8, SgprBinding)> = (0..4)
        .map(|r| {
            (
                r,
                SgprBinding::Constant {
                    field: 0,
                    dword: u32::from(r),
                },
            )
        })
        .collect();
    let options = EmitOptions::default()
        .with_bvh_mode(BvhMode::Software(BvhSpec::rdna2_public_spec()))
        .with_bvh_address_mode(BvhAddressMode::GuestVaHook)
        .with_bvh_float_mode(float_mode)
        .with_bvh_telemetry(telemetry);
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    emit_compute_root_with(&program, &io, &root, &bindings, [1, 1, 1], 0, options)
        .ok()
        .map(|module| module.words)
}

fn reference() -> Option<&'static [Tok]> {
    static REFERENCE: OnceLock<Option<Vec<Tok>>> = OnceLock::new();
    REFERENCE
        .get_or_init(|| {
            let words = canned_module(sampling())?;
            let insts = instructions(&words)?;
            let g = globals(&insts);
            let found = candidates(&insts, &g);
            match found.as_slice() {
                [(_, body)] => canonical(body, &g),
                _ => None,
            }
        })
        .as_deref()
}

fn matches_reference(candidate: &[Tok], reference: &[Tok]) -> bool {
    candidate.len() == reference.len()
        && candidate.iter().zip(reference).all(|(c, r)| match r {
            Tok::Const(ty, value) if *value == u64::from(TAG_SENTINEL) => {
                matches!(c, Tok::Const(t, _) if t == ty)
            }
            _ => c == r,
        })
}

/// Whether `value` is the hook's result: a call to a hook, zero, or a phi of those.
fn is_hook_result(
    value: u32,
    defs: &HashMap<u32, &Inst<'_>>,
    hooks: &HashSet<u32>,
    g: &Globals,
) -> bool {
    let call_or_zero = |id: u32| {
        g.constants.get(&id).is_some_and(|(_, v)| *v == 0)
            || defs.get(&id).is_some_and(|d| {
                d.op == OP_FUNCTION_CALL && d.ops.len() >= 3 && hooks.contains(&d.ops[2])
            })
    };
    call_or_zero(value)
        || defs.get(&value).is_some_and(|d| {
            d.op == OP_PHI && d.ops.len() >= 4 && d.ops[2..].chunks(2).all(|p| call_or_zero(p[0]))
        })
}

/// The functions of a module whose bodies are the reference recorder. What their callers pass is
/// checked separately: the telemetry address by [`recorders_write_through_telemetry`], the node
/// address by [`with_hook_addresses`].
pub(crate) fn matching_ray_recorders(words: &[u32]) -> HashSet<u32> {
    let none = HashSet::new();
    let Some(insts) = instructions(words) else {
        return none;
    };
    let g = globals(&insts);
    let found = candidates(&insts, &g);
    if found.is_empty() {
        return none;
    }
    let Some(reference) = reference() else {
        return none;
    };
    found
        .into_iter()
        .filter(|(_, body)| canonical(body, &g).is_some_and(|c| matches_reference(&c, reference)))
        .map(|(id, _)| id)
        .collect()
}

/// A function as far as following the telemetry address needs it.
struct Body<'a, 'b> {
    id: u32,
    params: Vec<u32>,
    insts: &'b [Inst<'a>],
}

fn bodies<'a, 'b>(insts: &'b [Inst<'a>]) -> Vec<Body<'a, 'b>> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, inst) in insts.iter().enumerate() {
        match inst.op {
            OP_FUNCTION => start = Some(i),
            OP_FUNCTION_END => {
                let Some(from) = start.take() else { continue };
                let body = &insts[from..i];
                let Some(&id) = body[0].ops.get(1) else {
                    continue;
                };
                out.push(Body {
                    id,
                    params: body[1..]
                        .iter()
                        .take_while(|p| p.op == OP_FUNCTION_PARAMETER)
                        .filter_map(|p| p.ops.get(1).copied())
                        .collect(),
                    insts: body,
                });
            }
            _ => {}
        }
    }
    out
}

/// The values of `body` that are the telemetry address: the two push-constant words of `slot`
/// joined into 64 bits, or a parameter in `from_callers`.
fn telemetry_addresses(
    body: &Body<'_, '_>,
    g: &Globals,
    slot: (u32, usize),
    from_callers: &HashSet<(u32, usize)>,
) -> HashSet<u32> {
    let (push_constants, member) = slot;
    let constant = |id: u32| g.constants.get(&id).map(|(_, value)| *value);
    let is_u64 = |ty: u32| g.types.get(&ty).is_some_and(|t| t == "i64:0");
    // Which half of the address an id holds or points at: 0 low, 1 high.
    let mut pointers = HashMap::<u32, u64>::new();
    let mut words = HashMap::<u32, u64>::new();
    let mut wide = HashMap::<u32, u64>::new();
    let mut shifted = HashSet::<u32>::new();
    let mut addresses: HashSet<u32> = body
        .params
        .iter()
        .enumerate()
        .filter(|(i, _)| from_callers.contains(&(body.id, *i)))
        .map(|(_, &id)| id)
        .collect();
    for inst in body.insts {
        let ops = inst.ops;
        match inst.op {
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN
                if ops.len() == 4 && ops[2] == push_constants =>
            {
                if let Some(half) = constant(ops[3]).and_then(|m| m.checked_sub(member as u64))
                    && half < 2
                {
                    pointers.insert(ops[1], half);
                }
            }
            OP_LOAD if ops.len() >= 3 => {
                if let Some(&half) = pointers.get(&ops[2]) {
                    words.insert(ops[1], half);
                }
            }
            OP_U_CONVERT if ops.len() == 3 && is_u64(ops[0]) => {
                if let Some(&half) = words.get(&ops[2]) {
                    wide.insert(ops[1], half);
                }
            }
            OP_SHIFT_LEFT_LOGICAL
                if ops.len() == 4
                    && wide.get(&ops[2]) == Some(&1)
                    && constant(ops[3]) == Some(32) =>
            {
                shifted.insert(ops[1]);
            }
            OP_BITWISE_OR if ops.len() == 4 => {
                let joins =
                    |low: u32, high: u32| wide.get(&low) == Some(&0) && shifted.contains(&high);
                if joins(ops[2], ops[3]) || joins(ops[3], ops[2]) {
                    addresses.insert(ops[1]);
                }
            }
            _ => {}
        }
    }
    addresses
}

/// Whether every call of a recorder in `matched` passes, as the address it writes through, the
/// telemetry address: built from the push-constant words at `slot` (variable, first member), here
/// or by every caller of the helpers it was passed down through.
pub(super) fn recorders_write_through_telemetry(
    words: &[u32],
    matched: &HashSet<u32>,
    slot: Option<(u32, usize)>,
) -> bool {
    if matched.is_empty() {
        return true;
    }
    let (Some(insts), Some(slot)) = (instructions(words), slot) else {
        return false;
    };
    let g = globals(&insts);
    let bodies = bodies(&insts);
    // Parameters every call fills with the address. Grown from none, so that nothing vouches for
    // itself.
    let mut from_callers = HashSet::<(u32, usize)>::new();
    loop {
        // (callee, argument position) to whether every call so far passes the address.
        let mut passed = HashMap::<(u32, usize), bool>::new();
        let mut recorders_ok = true;
        for body in &bodies {
            let addresses = telemetry_addresses(body, &g, slot, &from_callers);
            for call in body.insts.iter().filter(|i| i.op == OP_FUNCTION_CALL) {
                let Some(&callee) = call.ops.get(2) else {
                    return false;
                };
                let arguments = &call.ops[3..];
                for (i, argument) in arguments.iter().enumerate() {
                    *passed.entry((callee, i)).or_insert(true) &= addresses.contains(argument);
                }
                if matched.contains(&callee) {
                    recorders_ok &= arguments
                        .get(RECORDER_ARG_TELEMETRY)
                        .is_some_and(|a| addresses.contains(a));
                }
            }
        }
        let before = from_callers.len();
        from_callers.extend(passed.into_iter().filter(|&(_, all)| all).map(|(at, _)| at));
        if from_callers.len() == before {
            return recorders_ok;
        }
    }
}

/// The recorders of `matched` whose every call passes a result of one of `hooks`, or zero, as the
/// node address to read.
pub(super) fn with_hook_addresses(
    words: &[u32],
    matched: &HashSet<u32>,
    hooks: &HashSet<u32>,
) -> HashSet<u32> {
    if matched.is_empty() {
        return HashSet::new();
    }
    let Some(insts) = instructions(words) else {
        return HashSet::new();
    };
    let g = globals(&insts);
    let mut out = matched.clone();
    let mut defs: HashMap<u32, &Inst<'_>> = HashMap::new();
    let mut calls: Vec<&Inst<'_>> = Vec::new();
    for inst in &insts {
        match inst.op {
            OP_FUNCTION_CALL if inst.ops.len() >= 3 => {
                defs.insert(inst.ops[1], inst);
                calls.push(inst);
            }
            OP_PHI if inst.ops.len() >= 2 => {
                defs.insert(inst.ops[1], inst);
            }
            _ => {}
        }
    }
    for call in calls {
        let callee = call.ops[2];
        if out.contains(&callee)
            && !(call.ops.len() == 3 + RECORDER_PARAMS
                && is_hook_result(call.ops[3 + RECORDER_ARG_RESOLVED], &defs, hooks, &g))
        {
            out.remove(&callee);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every function of the module, so that whichever one is the translation hook is in the set.
    fn every_function(words: &[u32]) -> HashSet<u32> {
        instructions(words)
            .expect("well formed")
            .iter()
            .filter(|i| i.op == OP_FUNCTION)
            .map(|i| i.ops[1])
            .collect()
    }

    #[test]
    fn only_the_reference_recorder_with_a_hook_address_is_accepted() {
        let words = canned_module(sampling()).expect("canned traversal program compiles");
        let matched = matching_ray_recorders(&words);
        assert_eq!(matched.len(), 1, "one recorder");
        assert_eq!(
            with_hook_addresses(&words, &matched, &every_function(&words)),
            matched
        );
        // Without a hook the node address cannot be vouched for.
        assert!(with_hook_addresses(&words, &matched, &HashSet::new()).is_empty());

        // Any one changed instruction is no longer the recorder: every store's value and every
        // address addition in turn.
        let recorder = *matched.iter().next().expect("recorder");
        let mut at = 5usize;
        let mut inside = false;
        let mut tampered = 0usize;
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            let op = (words[at] & 0xFFFF) as u16;
            if op == OP_FUNCTION {
                inside = words[at + 2] == recorder;
            }
            // Swap the two operands of an addition, or the pointer and value of a store.
            let operands = match op {
                OP_STORE if inside => Some((at + 1, at + 2)),
                128 if inside && words[at + 3] != words[at + 4] => Some((at + 3, at + 4)),
                _ => None,
            };
            if let Some((a, b)) = operands {
                let mut changed = words.clone();
                changed.swap(a, b);
                assert!(
                    matching_ray_recorders(&changed).is_empty(),
                    "instruction at word {at}"
                );
                tampered += 1;
            }
            at += count;
        }
        assert!(tampered > 60, "{tampered}");
    }

    /// Word offsets of the calls in `words`, with the function each is in.
    fn calls(words: &[u32]) -> Vec<(usize, u32)> {
        let (mut at, mut function) = (5usize, 0u32);
        let mut out = Vec::new();
        while at < words.len() {
            match (words[at] & 0xFFFF) as u16 {
                OP_FUNCTION => function = words[at + 2],
                OP_FUNCTION_CALL => out.push((at, function)),
                _ => {}
            }
            at += (words[at] >> 16) as usize;
        }
        out
    }

    /// The recorder writes through its first argument, so a module that hands it a guest address
    /// must not be accepted, whether the recorder's caller does it or a caller further up.
    #[test]
    fn a_guest_address_given_to_the_recorder_refuses_the_module() {
        use crate::pipeline::{FssmVaRewriteOutcome, parse_compute_spirv_meta_with_roots};
        use crate::root_sig::RootParamMeta;

        let params = [RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }];
        let rewrite = |words: &[u32]| {
            super::super::rewrite_fssm_compute_va_table_tagged(words, &params, Some(7))
        };
        let raw = canned_module(sampling()).expect("compile");
        let FssmVaRewriteOutcome::Rewritten { words: good, .. } = rewrite(&raw) else {
            panic!("the untouched module is rewritten");
        };
        assert!(!parse_compute_spirv_meta_with_roots(&good, Some(&params)).uses_unrooted_bda);

        for module in [&raw, &good] {
            let recorder = *matching_ray_recorders(module)
                .iter()
                .next()
                .expect("recorder");
            // An OpFunctionCall is [opcode, type, result, callee, arguments...].
            let (at, helper) = calls(module)
                .into_iter()
                .find(|&(at, _)| module[at + 3] == recorder)
                .expect("recorder call");
            let arguments = |at: usize, words: &[u32]| (words[at] >> 16) as usize - 4;

            // The recorder's caller passes the node's guest address (its sixth argument).
            let mut direct = module.clone();
            direct[at + 4] = module[at + 4 + 5];
            assert_ne!(direct[at + 4], module[at + 4]);

            // Or the helper's own caller does: every 64-bit argument it passes besides the
            // telemetry address is the guest's.
            let insts = instructions(module).expect("well formed");
            let params_of_helper = bodies(&insts)
                .into_iter()
                .find(|b| b.id == helper)
                .expect("helper")
                .params;
            let position = params_of_helper
                .iter()
                .position(|&p| p == module[at + 4])
                .expect("the telemetry address is a parameter of the helper");
            let (outer, _) = calls(module)
                .into_iter()
                .find(|&(at, _)| module[at + 3] == helper)
                .expect("helper call");
            let g = globals(&insts);
            let ty = |id: u32| {
                insts
                    .iter()
                    .find(|i| i.op == OP_FUNCTION_PARAMETER && i.ops[1] == id)
                    .and_then(|i| g.types.get(&i.ops[0]))
                    .cloned()
            };
            let guest = (0..arguments(outer, module))
                .find(|&i| i != position && ty(params_of_helper[i]).as_deref() == Some("i64:0"))
                .expect("another 64-bit argument");
            let mut through_helper = module.clone();
            through_helper[outer + 4 + position] = module[outer + 4 + guest];

            for (name, tampered) in [("direct", direct), ("through a helper", through_helper)] {
                assert!(
                    matches!(rewrite(&tampered), FssmVaRewriteOutcome::LeftUnrewritten),
                    "{name}"
                );
                assert!(
                    parse_compute_spirv_meta_with_roots(&tampered, Some(&params)).uses_unrooted_bda,
                    "{name}"
                );
            }
        }
    }

    /// `sites` intersect instructions of one encoding: a 32 or 64-bit node pointer, 16 or 32-bit
    /// directions, and sequential or scattered (NSA) address registers.
    fn intersect_isa(wide: bool, a16: bool, nsa: bool, sites: u32) -> Vec<u32> {
        let operands: u32 = match (wide, a16) {
            (false, false) => 11,
            (false, true) => 8,
            (true, false) => 12,
            (true, true) => 9,
        };
        let registers: Vec<u32> = (0..operands)
            .map(|i| if nsa { 2 + 2 * i } else { 1 + i })
            .collect();
        // v_mov_b32 v[r], 0
        let mut isa: Vec<u32> = registers.iter().map(|&r| 0x7E00_0280 | (r << 17)).collect();
        let op: u32 = if wide { 0xE7 } else { 0xE6 };
        let extra_words = if nsa {
            (operands - 1).div_ceil(4).min(3)
        } else {
            0
        };
        for site in 0..sites {
            let w0 = 0xF000_0000
                | ((op & 0x7F) << 18)
                | (1 << 15)
                | (1 << 12)
                | (0xF << 8)
                | (extra_words << 1)
                | (op >> 7);
            let vdata = 32 + 4 * site;
            isa.extend([w0, (u32::from(a16) << 30) | (vdata << 8) | registers[0]]);
            let mut extra = vec![0u32; extra_words as usize];
            for (i, &r) in registers.iter().skip(1).enumerate() {
                if let Some(word) = extra.get_mut(i / 4) {
                    *word |= r << (8 * (i % 4));
                }
            }
            isa.extend(extra);
        }
        isa.push(0xBF81_0000);
        isa
    }

    /// A refused traversal module is not measured at all, so every shape a title's shader can
    /// take has to be recognised, not only the one the reference was built from.
    #[test]
    fn every_traversal_shape_keeps_one_recognised_recorder_and_is_rewritten() {
        use crate::pipeline::FssmVaRewriteOutcome;
        use crate::root_sig::RootParamMeta;

        let params = [RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }];
        let mut shapes = 0u32;
        for bits in 0..16u32 {
            let [wide, a16, nsa, wave64] = std::array::from_fn(|i| bits & (1 << i) != 0);
            for float_mode in [
                BvhFloatMode::CheckedPortable,
                BvhFloatMode::NativeFloatPreserve,
            ] {
                for sites in [1, 3] {
                    let shape = format!(
                        "wide={wide} a16={a16} nsa={nsa} wave64={wave64} {float_mode:?} sites={sites}"
                    );
                    let isa = intersect_isa(wide, a16, nsa, sites);
                    let words = emit_traversal(&isa, wave64, float_mode, sampling())
                        .unwrap_or_else(|| panic!("compile {shape}"));
                    assert_eq!(matching_ray_recorders(&words).len(), 1, "{shape}");
                    assert!(
                        matches!(
                            super::super::rewrite_fssm_compute_va_table_tagged(
                                &words,
                                &params,
                                Some(7)
                            ),
                            FssmVaRewriteOutcome::Rewritten { .. }
                        ),
                        "{shape}"
                    );
                    shapes += 1;
                }
            }
        }
        assert_eq!(shapes, 64);
    }

    #[test]
    fn the_rewrite_leaves_the_recorder_alone_and_its_stores_are_not_guest_writes() {
        use crate::pipeline::FssmVaRewriteOutcome;
        use crate::root_sig::RootParamMeta;

        let params = [RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }];
        let rewritten = |telemetry| {
            let raw = canned_module(telemetry).expect("compile");
            match super::super::rewrite_fssm_compute_va_table_tagged(&raw, &params, Some(7)) {
                FssmVaRewriteOutcome::Rewritten { words, .. } => words,
                other => panic!("expected a rewrite, got {other:?}"),
            }
        };
        let counters = rewritten(BvhTelemetry::CountersAt {
            field: 1,
            lo_dword: 0,
        });
        let sampled = rewritten(sampling());
        // Still the recorder, so no address translation was added inside it.
        assert_eq!(matching_ray_recorders(&sampled).len(), 1);
        assert!(matching_ray_recorders(&counters).is_empty());
        assert_eq!(
            crate::pipeline::scan_mutating_va_sources(&counters, &params),
            crate::pipeline::scan_mutating_va_sources(&sampled, &params)
        );

        // A recorder that is not the reference leaves the whole module unrewritten, and counted.
        let mut tampered = canned_module(sampling()).expect("compile");
        let recorder = matching_ray_recorders(&tampered);
        let (mut at, mut inside) = (5usize, false);
        while at < tampered.len() {
            let op = (tampered[at] & 0xFFFF) as u16;
            if op == OP_FUNCTION {
                inside = recorder.contains(&tampered[at + 2]);
            }
            if inside && op == OP_STORE {
                tampered.swap(at + 1, at + 2);
                break;
            }
            at += (tampered[at] >> 16) as usize;
        }
        let before = crate::rt_control::unrewritten_bvh_modules();
        assert!(matches!(
            super::super::rewrite_fssm_compute_va_table_tagged(&tampered, &params, Some(7)),
            FssmVaRewriteOutcome::LeftUnrewritten
        ));
        assert!(crate::rt_control::unrewritten_bvh_modules() > before);
    }
}
