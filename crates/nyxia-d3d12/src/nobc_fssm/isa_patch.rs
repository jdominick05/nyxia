use super::*;

fn sop_touches_scalar_mask(dst: Option<Operand>, src: &[Operand], expected_dwords: u8) -> bool {
    dst.into_iter().chain(src.iter().copied()).any(|op| {
        matches!(
            op,
            Operand::Scalar {
                code: 106 | 126,
                dwords,
            } if dwords == expected_dwords
        )
    })
}

fn fields_has_exec_hi_mask(fields: &Fields) -> bool {
    let is_exec_hi = |op: Operand| matches!(op, Operand::Scalar { code: 127, .. });
    match fields {
        Fields::Sop { dst, src, .. } => {
            dst.is_some_and(is_exec_hi) || src.iter().copied().any(is_exec_hi)
        }
        Fields::Sopp { .. } => false,
        Fields::Smem {
            data,
            base,
            soffset,
            ..
        } => data.is_some_and(is_exec_hi) || is_exec_hi(*base) || is_exec_hi(*soffset),
        Fields::Valu(v) => {
            v.dst.is_some_and(is_exec_hi)
                || v.carry.is_some_and(is_exec_hi)
                || v.src.iter().copied().any(is_exec_hi)
        }
        Fields::Vintrp { dst, src, attr } => {
            is_exec_hi(*dst) || is_exec_hi(*src) || is_exec_hi(*attr)
        }
        Fields::Ds {
            dst, addr, data, ..
        } => {
            dst.is_some_and(is_exec_hi)
                || addr.is_some_and(is_exec_hi)
                || data.iter().copied().any(is_exec_hi)
        }
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            ..
        } => {
            data.is_some_and(is_exec_hi)
                || is_exec_hi(*addr)
                || is_exec_hi(*rsrc)
                || is_exec_hi(*soffset)
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            ..
        } => {
            is_exec_hi(*data)
                || addr.iter().copied().any(is_exec_hi)
                || is_exec_hi(*rsrc)
                || sampler.is_some_and(is_exec_hi)
        }
        Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            ..
        } => {
            dst.is_some_and(is_exec_hi)
                || addr.is_some_and(is_exec_hi)
                || data.is_some_and(is_exec_hi)
                || saddr.is_some_and(is_exec_hi)
        }
        Fields::Exp { src, .. } => src.iter().flatten().copied().any(is_exec_hi),
    }
}

/// Detect whether a decoded vertex, fragment, or compute shader executes in Wave64 mode.
///
/// Scans all instruction encodings for explicit `exec_hi` (`127`) mask operands
/// and classifies SALU mask ops:
/// - Explicit `exec_hi` (`has_exec_hi`): any operand referencing `127` (`exec_hi`)
///   in any encoding (unambiguous Wave64 register usage). Note that `vcc_hi` (`107`)
///   is intentionally excluded because in Wave32 on GFX10.3 (and `gfx10-spv`),
///   `vcc_hi` is a legal ordinary scratch SGPR (`Ty::U32`).
/// - Strong Wave32 (`has_strong_w32`): `s_*_saveexec_b32`, `s_*_wrexec_b32`, `s_wqm_b32`.
/// - 64-bit exec/wqm (`has_b64_saveexec_wqm`): `s_*_saveexec_b64`, `s_*_wrexec_b64`,
///   `s_wqm_b64` (modeled by `gfx10-spv` in both Wave32 and Wave64, so Wave32-only
///   ops take precedence when no explicit `exec_hi` register is used).
/// - Pair Wave64 (`has_pair_w64`): any `Fields::Sop` op touching
///   `Operand::Scalar { code: 106 | 126, dwords: 2 }` (regardless of suffix, covering
///   `_b64`, `_i64`, `_u64`, `s_cmp_*_u64`, etc.).
/// - Low-half 32-bit (`has_lo_b32`): any `Fields::Sop` op touching
///   `Operand::Scalar { code: 106 | 126, dwords: 1 }`.
///
/// SOPP branch ops (`s_cbranch_vccz`, `s_cbranch_vccnz`, `s_cbranch_execz`,
/// `s_cbranch_execnz`) are wave-width-neutral in GFX10.3 (identical opcode in
/// Wave32 and Wave64) and are intentionally not treated as Wave64-only evidence.
/// Fails closed when explicit `exec_hi` contradicts Wave32-only ops or when
/// 32-bit and 64-bit mask ops mix without an unambiguous wave-width indicator.
pub fn detect_wave64(decoded: &[gfx10::Instruction]) -> Result<bool, ShaderBridgeError> {
    let mut has_exec_hi = false;
    let mut has_b64_saveexec_wqm = false;
    let mut has_strong_w32 = false;
    let mut has_pair_w64 = false;
    let mut has_lo_b32 = false;
    for inst in decoded {
        let fields = inst.fields(false);
        if fields_has_exec_hi_mask(&fields) {
            has_exec_hi = true;
        }
        let Some(name) = inst.name() else {
            continue;
        };
        let Fields::Sop { dst, src, .. } = fields else {
            continue;
        };
        if name.ends_with("_saveexec_b64") || name.ends_with("_wrexec_b64") || name == "s_wqm_b64" {
            has_b64_saveexec_wqm = true;
        }
        if name.ends_with("_saveexec_b32") || name.ends_with("_wrexec_b32") || name == "s_wqm_b32" {
            has_strong_w32 = true;
        }
        if sop_touches_scalar_mask(dst, &src, 2) {
            has_pair_w64 = true;
        }
        if sop_touches_scalar_mask(dst, &src, 1) {
            has_lo_b32 = true;
        }
    }
    if has_exec_hi && has_strong_w32 {
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM shader mixes hi-half Wave64 mask registers with Wave32-only mask operations",
        ));
    }
    if has_exec_hi {
        return Ok(true);
    }
    if has_strong_w32 {
        return Ok(false);
    }
    if has_b64_saveexec_wqm {
        return Ok(true);
    }
    if has_pair_w64 && has_lo_b32 {
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM shader mixes 32-bit and 64-bit mask operations without unambiguous wave width",
        ));
    }
    Ok(has_pair_w64)
}

/// Whether every use of the entry scalar `start` is a way into an `m0` that only
/// interpolation reads: a 32-bit scalar move (which is also what a save to and a restore
/// from a VGPR lane are in the IR) or a phi, ending in at least one such `m0`. Vulkan
/// interpolation takes no `m0`, so what the register holds then does not matter.
fn reaches_only_interpolation_m0(
    program: &ir::Program,
    start: Value,
    m0_only_interpolates: &dyn Fn(Value) -> bool,
) -> bool {
    let mut reached = HashSet::from([start]);
    let mut pending = vec![start];
    let mut into_m0 = false;
    while let Some(value) = pending.pop() {
        let mut next = Vec::new();
        for block in &program.blocks {
            for phi in &block.phis {
                if phi.args.contains(&value) {
                    if !matches!(phi.reg, Reg::S(_)) {
                        return false;
                    }
                    next.push(phi.value);
                }
            }
            for inst in &block.insts {
                if !inst.reads.iter().any(|&(_, v)| v == value) {
                    continue;
                }
                let is_move =
                    inst.name() == "s_mov_b32" && inst.reads.len() == 1 && inst.writes.len() == 1;
                match inst.writes.first() {
                    Some(&(Reg::S(M0_SGPR), m0)) if is_move && m0_only_interpolates(m0) => {
                        into_m0 = true;
                    }
                    Some(&(Reg::S(c), copy)) if is_move && c != M0_SGPR => next.push(copy),
                    _ => return false,
                }
            }
        }
        pending.extend(next.into_iter().filter(|&v| reached.insert(v)));
    }
    into_m0
}

fn is_vintrp_m0_user(inst: &ir::Inst) -> bool {
    matches!(inst.fields, Fields::Vintrp { .. })
        || matches!(
            (&inst.fields, inst.name()),
            (
                Fields::Valu(_),
                "v_interp_p1ll_f16" | "v_interp_p1lv_f16" | "v_interp_p2_f16"
            )
        )
}

/// Attempt in-place IR elision of proved-dead 4-byte `s_swappc_b64` and
/// fragment `s_mov_b32 m0, s<N>` prolog instructions without running a second
/// `ir::build`.
///
/// Matches instructions strictly by `machine.offset` (never byte-index
/// arithmetic, guarding against synthetic `unspill` moves whose `offset` is
/// borrowed from an 8-byte VALU instruction) and checks exact opcode and
/// `words.len() == 1`. Because pinned `gfx10-spv` `StageEmit` rejects `s_nop`
/// inside `block.insts` (only `ir::build` drops `s_nop`), eligible instructions
/// are removed from `block.insts` only after verifying the equivalence invariant:
/// - Every offset matches exactly once (loop-cloned blocks fall back).
/// - Written values of elided `s_swappc_b64` instructions have zero reads
///   anywhere in `program` (instructions or phis).
/// - Written `m0` values of elided `s_mov_b32 m0, s<N>` instructions are read
///   only by `v_interp_*` instructions (never phis or other instructions),
///   `Reg::S(M0_SGPR)` is not already an entry input, and at most one distinct
///   live `m0` value exists.
/// - Entry inputs that become unreferenced after removal are pruned from
///   `program.inputs` to match `ir::build(&patched_isa)`.
///
/// Returns `true` if in-place elision succeeded; returns `false` without
/// mutating `program` when any invariant does not hold so the caller falls
/// back cleanly to the existing patch-and-rebuild path.
pub(super) fn elide_prolog_insts_in_place(
    program: &mut ir::Program,
    prim_mask_m0_inits: &[usize],
    elided_swappcs: &[usize],
) -> bool {
    if prim_mask_m0_inits.is_empty() && elided_swappcs.is_empty() {
        return true;
    }
    let m0_set: HashSet<usize> = prim_mask_m0_inits.iter().copied().collect();
    let swappc_set: HashSet<usize> = elided_swappcs.iter().copied().collect();
    if m0_set.len() != prim_mask_m0_inits.len()
        || swappc_set.len() != elided_swappcs.len()
        || m0_set.iter().any(|off| swappc_set.contains(off))
    {
        return false;
    }

    let mut matched_m0 = 0usize;
    let mut matched_swappc = 0usize;
    let mut elided_m0_vals: HashSet<Value> = HashSet::new();
    let mut elided_swappc_vals: HashSet<Value> = HashSet::new();

    for block in &program.blocks {
        for inst in &block.insts {
            let off = inst.machine.offset;
            if m0_set.contains(&off) {
                if inst.name() != "s_mov_b32"
                    || inst.machine.words.len() != 1
                    || inst.reads.len() != 1
                    || inst.writes.len() != 1
                    || inst.writes[0].0 != Reg::S(M0_SGPR)
                {
                    return false;
                }
                matched_m0 += 1;
                elided_m0_vals.insert(inst.writes[0].1);
            } else if swappc_set.contains(&off) {
                if inst.name() != "s_swappc_b64"
                    || inst.machine.words.len() != 1
                    || inst.reads.len() != 2
                    || inst.writes.len() != 2
                {
                    return false;
                }
                matched_swappc += 1;
                for &(_, val) in &inst.writes {
                    elided_swappc_vals.insert(val);
                }
            }
        }
    }

    if matched_m0 != m0_set.len() || matched_swappc != swappc_set.len() {
        return false;
    }

    // Validate equivalence invariant across all surviving instructions and phis.
    let mut surviving_reads: HashSet<Value> = HashSet::new();
    let mut live_m0_vals: HashSet<Value> = HashSet::new();
    for block in &program.blocks {
        for phi in &block.phis {
            for &arg in &phi.args {
                if elided_swappc_vals.contains(&arg) || elided_m0_vals.contains(&arg) {
                    return false;
                }
                surviving_reads.insert(arg);
            }
        }
        for inst in &block.insts {
            let off = inst.machine.offset;
            if m0_set.contains(&off) || swappc_set.contains(&off) {
                continue;
            }
            let is_vintrp = is_vintrp_m0_user(inst);
            for &(reg, val) in &inst.reads {
                if elided_swappc_vals.contains(&val) {
                    return false;
                }
                if elided_m0_vals.contains(&val) {
                    if !is_vintrp || reg != Reg::S(M0_SGPR) {
                        return false;
                    }
                    live_m0_vals.insert(val);
                }
                surviving_reads.insert(val);
            }
        }
    }

    let single_live_m0 = match live_m0_vals.len() {
        0 => None,
        1 => {
            if program
                .inputs
                .iter()
                .any(|&(reg, _)| reg == Reg::S(M0_SGPR))
            {
                return false;
            }
            live_m0_vals.into_iter().next()
        }
        _ => return false,
    };

    for block in &mut program.blocks {
        block.insts.retain(|inst| {
            let off = inst.machine.offset;
            !m0_set.contains(&off) && !swappc_set.contains(&off)
        });
    }
    program
        .inputs
        .retain(|&(_, val)| surviving_reads.contains(&val));
    if let Some(m0_val) = single_live_m0 {
        program.inputs.push((Reg::S(M0_SGPR), m0_val));
    }
    true
}

fn is_control_flow_name(name: &str) -> bool {
    name.starts_with("s_branch")
        || name.starts_with("s_cbranch")
        || name.starts_with("s_setpc")
        || name.starts_with("s_call")
        || name.starts_with("s_rfe")
        || name.starts_with("s_endpgm")
}

/// Identify dead prolog vertex fetch-shader `s_swappc_b64 s[dst:dst+1], s[src:src+1]`
/// instructions in entry block 0 that may be safely patched to `s_nop 0`.
///
/// Soundness premise: patching `s_swappc_b64` to `s_nop 0` drops the external
/// fetch-subroutine call itself. This is sound because Vulkan fixed-function
/// vertex input replaces the RDNA2 software fetch shader via
/// `Input::Attribute { row, channel }`, while downstream reads remain strictly
/// fail-closed:
/// - `derive_stage_inputs` restricts vertex entry VGPR reads to host-supplied
///   `v0` (`SV_VertexID`), `v3` (`SV_InstanceId`), and declared `ISG1` user
///   attribute channels (`v[4 + register * 4 + channel]`), rejecting any other
///   entry VGPR.
/// - `build_root_layout_and_bindings` rejects any uncovered entry SGPR read.
///
/// Returns `(elided_offsets, skip_reason)`, failing closed (empty vector)
/// unless ALL invariants hold:
/// 1. `stage == ShaderStage::Vertex`, entry block 0 exists with no predecessors
///    (not a loop header, no block exit targets block 0), and no `s_swappc_b64`
///    appears in any non-entry block or after a control-flow instruction.
/// 2. Each candidate instruction is decoded at its exact byte offset in `decoded`
///    as `s_swappc_b64` with `words.len() == 1` (4 bytes, no literal) and
///    `[offset..offset+4]` in bounds of `isa_len`.
/// 3. Source is an even-aligned entry-level general-purpose SGPR pair
///    `s[src:src+1]` (`src % 2 == 0`, `src + 1 < FIRST_SPECIAL_SGPR`, present in
///    `program.inputs`), and neither `s[src]` nor `s[src+1]` has any other read
///    anywhere in the program (instructions or `phi.args`). Because both pairs
///    are even-aligned, `dst` and `src` are either disjoint or identical
///    in-place `s_swappc_b64 s[N:N+1], s[N:N+1]`, where SSA produces distinct
///    new destination values while reading the entry source values.
/// 4. Destination return-PC SGPR pair `s[dst:dst+1]` (all SSA values written by
///    the instruction) is distinct from the source SSA values, has zero uses
///    anywhere in the program (instructions or `phi.args`), and no two candidates
///    share any destination SGPR.
///
/// When at least one `s_swappc_b64` exists and elision is rejected, `skip_reason`
/// carries a static, privacy-safe token explaining why; otherwise it is `None`.
pub(super) fn collect_elidable_vs_prolog_swappcs(
    program: &ir::Program,
    decoded: &[gfx10::Instruction],
    isa_len: usize,
    stage: ShaderStage,
) -> (Vec<usize>, Option<&'static str>) {
    let any_swappc = || {
        program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|inst| inst.name() == "s_swappc_b64")
    };
    if stage != ShaderStage::Vertex {
        let reason = if any_swappc() {
            Some("non_vertex")
        } else {
            None
        };
        return (Vec::new(), reason);
    }
    let Some(entry) = program.blocks.first() else {
        return (Vec::new(), None);
    };
    if !entry.preds.is_empty()
        || !entry.phis.is_empty()
        || program
            .blocks
            .iter()
            .any(|b| b.exit.successors().contains(&0))
    {
        let reason = if any_swappc() {
            Some("entry_has_preds")
        } else {
            None
        };
        return (Vec::new(), reason);
    }
    // Fail closed if any `s_swappc_b64` appears outside the entry block.
    if program.blocks[1..]
        .iter()
        .flat_map(|b| &b.insts)
        .any(|inst| inst.name() == "s_swappc_b64")
    {
        return (Vec::new(), Some("outside_entry_block"));
    }

    let mut entry_sgprs: HashMap<Value, u8> = HashMap::new();
    for &(reg, val) in &program.inputs {
        if let Reg::S(c) = reg
            && c < FIRST_SPECIAL_SGPR
        {
            entry_sgprs.insert(val, c);
        }
    }

    // Count all SSA value uses across every instruction read and phi argument.
    let mut use_counts: HashMap<Value, usize> = HashMap::new();
    for block in &program.blocks {
        for phi in &block.phis {
            for &arg in &phi.args {
                *use_counts.entry(arg).or_insert(0) += 1;
            }
        }
        for inst in &block.insts {
            for &(_, val) in &inst.reads {
                *use_counts.entry(val).or_insert(0) += 1;
            }
        }
    }

    let mut decoded_by_off: HashMap<usize, &gfx10::Instruction> = HashMap::new();
    for d in decoded {
        decoded_by_off.insert(d.offset, d);
    }

    let mut elided = Vec::new();
    let mut seen_offsets = HashSet::new();
    let mut seen_dsts = HashSet::new();
    let mut seen_control_flow = false;
    for inst in &entry.insts {
        let name = inst.name();
        if name != "s_swappc_b64" {
            if is_control_flow_name(name) {
                seen_control_flow = true;
            }
            continue;
        }
        if seen_control_flow {
            return (Vec::new(), Some("after_control_flow"));
        }
        let off = inst.machine.offset;
        if off % 4 != 0
            || inst.machine.words.len() != 1
            || off.checked_add(4).is_none_or(|end| end > isa_len)
            || !seen_offsets.insert(off)
        {
            return (Vec::new(), Some("non_4byte_or_oob"));
        }
        let Some(dec) = decoded_by_off.get(&off) else {
            return (Vec::new(), Some("non_4byte_or_oob"));
        };
        if dec.name() != Some("s_swappc_b64") || dec.words.len() != 1 {
            return (Vec::new(), Some("non_4byte_or_oob"));
        }
        let Fields::Sop {
            dst:
                Some(Operand::Scalar {
                    code: dst,
                    dwords: 2,
                }),
            src,
            imm: None,
        } = &inst.fields
        else {
            return (Vec::new(), Some("bad_operands"));
        };
        let [
            Operand::Scalar {
                code: src,
                dwords: 2,
            },
        ] = src.as_slice()
        else {
            return (Vec::new(), Some("bad_operands"));
        };
        let (dst, src) = (*dst, *src);
        if dst % 2 != 0
            || src % 2 != 0
            || dst.checked_add(1).is_none_or(|hi| hi >= FIRST_SPECIAL_SGPR)
            || src.checked_add(1).is_none_or(|hi| hi >= FIRST_SPECIAL_SGPR)
        {
            return (Vec::new(), Some("odd_or_special_sgpr"));
        }
        if inst.reads.len() != 2 || inst.writes.len() != 2 {
            return (Vec::new(), Some("bad_operands"));
        }
        let (Some(src_lo), Some(src_hi)) = (inst.read(Reg::S(src)), inst.read(Reg::S(src + 1)))
        else {
            return (Vec::new(), Some("bad_operands"));
        };
        if entry_sgprs.get(&src_lo) != Some(&src) || entry_sgprs.get(&src_hi) != Some(&(src + 1)) {
            return (Vec::new(), Some("non_entry_src"));
        }
        // Source entry SGPR pair must have zero other reads anywhere (including
        // other `s_swappc_b64` instructions and `phi.args`).
        if use_counts.get(&src_lo).copied().unwrap_or(0) != 1
            || use_counts.get(&src_hi).copied().unwrap_or(0) != 1
        {
            return (Vec::new(), Some("reused_src"));
        }
        // Destination return-PC pair must be unique across candidates, carry
        // fresh SSA values distinct from the entry source pair, and have zero
        // uses anywhere in the program.
        if !seen_dsts.insert(dst) || !seen_dsts.insert(dst + 1) {
            return (Vec::new(), Some("dup_dst"));
        }
        let (Some(dst_lo), Some(dst_hi)) = (inst.write(Reg::S(dst)), inst.write(Reg::S(dst + 1)))
        else {
            return (Vec::new(), Some("bad_operands"));
        };
        if dst_lo == src_lo || dst_lo == src_hi || dst_hi == src_lo || dst_hi == src_hi {
            return (Vec::new(), Some("bad_operands"));
        }
        if inst
            .writes
            .iter()
            .any(|&(_, val)| use_counts.get(&val).copied().unwrap_or(0) != 0)
        {
            return (Vec::new(), Some("live_dst"));
        }
        elided.push(off);
    }

    (elided, None)
}

fn is_wave32_lane_mask_b64_op(name: &str) -> bool {
    matches!(
        name,
        "s_mov_b64"
            | "s_not_b64"
            | "s_wqm_b64"
            | "s_and_b64"
            | "s_or_b64"
            | "s_xor_b64"
            | "s_andn2_b64"
            | "s_orn2_b64"
            | "s_nand_b64"
            | "s_nor_b64"
            | "s_xnor_b64"
            | "s_cselect_b64"
            | "s_and_saveexec_b64"
            | "s_or_saveexec_b64"
            | "s_xor_saveexec_b64"
            | "s_andn2_saveexec_b64"
            | "s_orn2_saveexec_b64"
            | "s_nand_saveexec_b64"
            | "s_nor_saveexec_b64"
            | "s_xnor_saveexec_b64"
            | "s_andn1_saveexec_b64"
            | "s_orn1_saveexec_b64"
            | "s_andn1_wrexec_b64"
            | "s_andn2_wrexec_b64"
    )
}

pub(super) struct RealSourceReads {
    pub(super) vgprs: BTreeSet<u8>,
    pub(super) sgprs: BTreeSet<u8>,
    pub(super) proven_scratch_sgprs: BTreeSet<u8>,
    pub(super) prim_mask_m0_inits: Vec<usize>,
    pub(super) m0_other: Option<&'static str>,
    pub(super) prim_skips: HashMap<u8, String>,
}

/// Compute the exclusive upper bound of the hardware-initialized GP SGPR
/// prefix (`s0..init`) from covered user-data/Table 1 SGPRs and, for compute,
/// `meta.system_sgpr_end`. Returns `None` when neither source declares a prefix.
///
/// Using one past the highest covered/system SGPR is intentionally conservative
/// for non-contiguous coverage: any uncovered gap below that upper bound has
/// `c < init`, so both this scratch proof and `gfx10-spv` keep it fail-closed
/// instead of treating a potentially hardware-initialized slot as `OpUndef`.
pub(super) fn compute_initialized_sgprs(
    covered_sgprs: &[bool; FIRST_SPECIAL_SGPR as usize],
    compute_system_sgpr_end: Option<u8>,
) -> Option<u8> {
    let covered_end = covered_sgprs
        .iter()
        .rposition(|&c| c)
        .map(|idx| (idx + 1).min(FIRST_SPECIAL_SGPR as usize) as u8);
    match (covered_end, compute_system_sgpr_end) {
        (Some(a), Some(b)) => Some(a.max(b).min(FIRST_SPECIAL_SGPR)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b.min(FIRST_SPECIAL_SGPR)),
        (None, None) => None,
    }
}

pub(super) fn compute_covered_sgprs(
    user_data: &[FssmUserDataEntry],
    table1: &[FssmTable1Entry],
) -> [bool; FIRST_SPECIAL_SGPR as usize] {
    let mut covered = [false; FIRST_SPECIAL_SGPR as usize];
    if !table1.is_empty() {
        for &entry in table1 {
            if let Some((sgpr_start, dword_count)) = entry.sgpr_span() {
                let start = u32::from(sgpr_start);
                let end = start
                    .saturating_add(dword_count)
                    .min(u32::from(FIRST_SPECIAL_SGPR));
                for sgpr in start..end {
                    covered[sgpr as usize] = true;
                }
            }
        }
    } else {
        for entry in user_data {
            let end = entry
                .sgpr_start
                .saturating_add(entry.dword_count)
                .min(u32::from(FIRST_SPECIAL_SGPR));
            for sgpr in entry.sgpr_start..end {
                covered[sgpr as usize] = true;
            }
        }
    }
    covered
}

/// Identify entry input VGPRs and user SGPRs (`s0..s105`) that are actually read
/// as source operands before being overwritten. This avoids rejecting registers
/// that appear in `program.inputs` solely as inactive-lane old values of a
/// destination write (e.g. `v_mov_b32 v0, 1.0`).
pub(super) fn collect_real_source_reads(
    program: &ir::Program,
    decoded: &[gfx10::Instruction],
    isa_len: usize,
    stage: ShaderStage,
    elided_swappcs: &[usize],
    covered_sgprs: &[bool; FIRST_SPECIAL_SGPR as usize],
) -> (
    BTreeSet<u8>,
    BTreeSet<u8>,
    Vec<usize>,
    Option<&'static str>,
    HashMap<u8, String>,
) {
    let reads = collect_real_source_reads_inner(
        program,
        decoded,
        isa_len,
        stage,
        elided_swappcs,
        covered_sgprs,
    );
    (
        reads.vgprs,
        reads.sgprs,
        reads.prim_mask_m0_inits,
        reads.m0_other,
        reads.prim_skips,
    )
}

pub(super) fn collect_real_source_reads_inner(
    program: &ir::Program,
    decoded: &[gfx10::Instruction],
    isa_len: usize,
    stage: ShaderStage,
    elided_swappcs: &[usize],
    covered_sgprs: &[bool; FIRST_SPECIAL_SGPR as usize],
) -> RealSourceReads {
    collect_real_source_reads_with_init(
        program,
        decoded,
        isa_len,
        stage,
        elided_swappcs,
        covered_sgprs,
        None,
    )
}

pub(super) fn collect_real_source_reads_with_init(
    program: &ir::Program,
    decoded: &[gfx10::Instruction],
    isa_len: usize,
    stage: ShaderStage,
    elided_swappcs: &[usize],
    covered_sgprs: &[bool; FIRST_SPECIAL_SGPR as usize],
    initialized_sgprs: Option<u8>,
) -> RealSourceReads {
    const MAX_PRIM_MASK_FIXPOINT_ITERS: usize = 16;

    #[derive(Clone, Copy)]
    enum PrimConsumer {
        M0Init(Value),
        Copy(Value),
        Phi(Value),
        Other(&'static str),
    }

    struct PrimCopyDef {
        offset: usize,
        src_val: Value,
    }

    struct PrimM0Init {
        offset: usize,
        src_val: Value,
    }

    let mut decoded_by_off: HashMap<usize, &gfx10::Instruction> = HashMap::new();
    for d in decoded {
        decoded_by_off.insert(d.offset, d);
    }
    // Verify the IR instruction matches an original 4-byte `s_mov_b32` in the
    // decoded machine stream (rejects synthetic unspill moves with mismatched offsets/words).
    let is_verified_4byte_s_mov = |inst: &ir::Inst| -> bool {
        let off = inst.machine.offset;
        inst.name() == "s_mov_b32"
            && inst.machine.words.len() == 1
            && off % 4 == 0
            && off.checked_add(4).is_some_and(|end| end <= isa_len)
            && decoded_by_off
                .get(&off)
                .is_some_and(|d| d.name() == Some("s_mov_b32") && d.words.len() == 1)
    };

    // Count all SSA value uses across every instruction read and phi argument.
    let mut use_counts: HashMap<Value, usize> = HashMap::new();
    for block in &program.blocks {
        for phi in &block.phis {
            for &arg in &phi.args {
                *use_counts.entry(arg).or_insert(0) += 1;
            }
        }
        for inst in &block.insts {
            for &(_, val) in &inst.reads {
                *use_counts.entry(val).or_insert(0) += 1;
            }
        }
    }

    // In GFX10.3 fragment shaders, the hardware passes `PRIM_MASK` in an entry
    // SGPR and the prolog copies it into `m0` solely for `v_interp_*`. Track
    // consumers per SSA value of `m0` so a later overwrite of `m0` for
    // `v_movreld_b32`/`v_movrels_b32` does not block eliding a distinct entry
    // `s_mov_b32 m0, s<N>` whose value feeds only `v_interp_*`.
    #[derive(Clone, Copy)]
    enum M0Consumer {
        Vintrp,
        Phi(Value),
        Other(&'static str),
    }

    let is_vintrp_m0_user = is_vintrp_m0_user;

    let mut m0_consumers: HashMap<Value, Vec<M0Consumer>> = HashMap::new();
    if stage == ShaderStage::Fragment {
        for block in &program.blocks {
            for phi in &block.phis {
                if phi.reg == Reg::S(M0_SGPR) {
                    for &arg in &phi.args {
                        m0_consumers
                            .entry(arg)
                            .or_default()
                            .push(M0Consumer::Phi(phi.value));
                    }
                } else {
                    for &arg in &phi.args {
                        m0_consumers
                            .entry(arg)
                            .or_default()
                            .push(M0Consumer::Other("phi_non_m0"));
                    }
                }
            }
            for inst in &block.insts {
                if let Some(val) = inst.read(Reg::S(M0_SGPR)) {
                    let consumer = if is_vintrp_m0_user(inst) {
                        M0Consumer::Vintrp
                    } else {
                        M0Consumer::Other(inst.name())
                    };
                    m0_consumers.entry(val).or_default().push(consumer);
                }
            }
        }
    }

    let m0_val_other = |start: Value| -> Option<&'static str> {
        let mut visited = HashSet::new();
        let mut stack = vec![start];
        while let Some(val) = stack.pop() {
            if !visited.insert(val) {
                continue;
            }
            let Some(cons) = m0_consumers.get(&val) else {
                continue;
            };
            for &c in cons {
                match c {
                    M0Consumer::Vintrp => {}
                    M0Consumer::Phi(phi_val) => stack.push(phi_val),
                    M0Consumer::Other(name) => return Some(name),
                }
            }
        }
        None
    };

    let mut m0_other: Option<&'static str> = None;

    let mut entry_vgprs: HashMap<Value, u8> = HashMap::new();
    let mut entry_sgprs: HashMap<Value, u8> = HashMap::new();
    for &(reg, val) in &program.inputs {
        match reg {
            Reg::V(r) => {
                entry_vgprs.insert(val, r);
            }
            Reg::S(c) if c < FIRST_SPECIAL_SGPR => {
                entry_sgprs.insert(val, c);
            }
            _ => {}
        }
    }

    let mut prim_mask_m0_inits = Vec::new();
    let mut prim_mask_m0_inits_set: HashSet<usize> = HashSet::new();
    let mut prim_skips: HashMap<u8, String> = HashMap::new();
    if stage == ShaderStage::Fragment {
        let mut consumers: HashMap<Value, Vec<PrimConsumer>> = HashMap::new();
        let mut copy_defs: HashMap<Value, PrimCopyDef> = HashMap::new();
        let mut gp_sgpr_phis: HashMap<Value, &[Value]> = HashMap::new();
        let mut m0_inits: Vec<PrimM0Init> = Vec::new();
        let mut unverified_entry_s_movs: Vec<(u8, usize)> = Vec::new();
        let mut entry_copy_candidates: Vec<(u8, usize, Value)> = Vec::new();
        let mut entry_m0_candidates: Vec<(u8, usize, Option<&'static str>)> = Vec::new();

        for block in &program.blocks {
            for phi in &block.phis {
                if matches!(phi.reg, Reg::S(c) if c < FIRST_SPECIAL_SGPR) {
                    gp_sgpr_phis.insert(phi.value, &phi.args);
                    for &arg in &phi.args {
                        consumers
                            .entry(arg)
                            .or_default()
                            .push(PrimConsumer::Phi(phi.value));
                    }
                } else {
                    for &arg in &phi.args {
                        consumers
                            .entry(arg)
                            .or_default()
                            .push(PrimConsumer::Other("phi_non_sgpr"));
                    }
                }
            }
            for inst in &block.insts {
                if inst.name() == "s_swappc_b64" && elided_swappcs.contains(&inst.machine.offset) {
                    continue;
                }
                if inst.name() == "s_mov_b32" {
                    let verified = is_verified_4byte_s_mov(inst)
                        && inst.reads.len() == 1
                        && inst.writes.len() == 1;
                    if verified
                        && let Fields::Sop {
                            dst: Some(Operand::Scalar { code: d, dwords: 1 }),
                            src,
                            imm: None,
                        } = &inst.fields
                        && let [Operand::Scalar { code: s, dwords: 1 }] = src.as_slice()
                        && *s < FIRST_SPECIAL_SGPR
                        && let Some(src_val) = inst.read(Reg::S(*s))
                    {
                        if *d == M0_SGPR {
                            if let Some(dst_val) = inst.write(Reg::S(M0_SGPR))
                                && let Some(other_name) = m0_val_other(dst_val)
                            {
                                m0_other.get_or_insert(other_name);
                                consumers
                                    .entry(src_val)
                                    .or_default()
                                    .push(PrimConsumer::Other("m0_not_vintrp_only"));
                                if let Some(&entry_sgpr) = entry_sgprs.get(&src_val) {
                                    entry_m0_candidates.push((
                                        entry_sgpr,
                                        inst.machine.offset,
                                        Some(other_name),
                                    ));
                                }
                                continue;
                            }
                            m0_inits.push(PrimM0Init {
                                offset: inst.machine.offset,
                                src_val,
                            });
                            consumers
                                .entry(src_val)
                                .or_default()
                                .push(PrimConsumer::M0Init(src_val));
                            if let Some(&entry_sgpr) = entry_sgprs.get(&src_val) {
                                entry_m0_candidates.push((entry_sgpr, inst.machine.offset, None));
                            }
                            continue;
                        }
                        if *d < FIRST_SPECIAL_SGPR
                            && let Some(dst_val) = inst.write(Reg::S(*d))
                        {
                            copy_defs.insert(
                                dst_val,
                                PrimCopyDef {
                                    offset: inst.machine.offset,
                                    src_val,
                                },
                            );
                            consumers
                                .entry(src_val)
                                .or_default()
                                .push(PrimConsumer::Copy(dst_val));
                            if let Some(&entry_sgpr) = entry_sgprs.get(&src_val) {
                                entry_copy_candidates.push((
                                    entry_sgpr,
                                    inst.machine.offset,
                                    dst_val,
                                ));
                            }
                            continue;
                        }
                    }
                    // Unverified `s_mov_b32` (non-4-byte, mismatched decoded word, or
                    // non-GP scalar operand) fails closed and blocks upstream elision.
                    let is_word_mismatch = !is_verified_4byte_s_mov(inst);
                    for &(_, val) in &inst.reads {
                        consumers.entry(val).or_default().push(PrimConsumer::Other(
                            if is_word_mismatch {
                                "unverified_word"
                            } else {
                                "s_mov_b32"
                            },
                        ));
                        if is_word_mismatch && let Some(&entry_sgpr) = entry_sgprs.get(&val) {
                            unverified_entry_s_movs.push((entry_sgpr, inst.machine.offset));
                        }
                    }
                    continue;
                }
                for &(_, val) in &inst.reads {
                    consumers
                        .entry(val)
                        .or_default()
                        .push(PrimConsumer::Other(inst.name()));
                }
            }
        }

        // Forward acyclic proof: values derived solely from entry SGPRs through
        // validated 4-byte GP-to-GP `s_mov_b32` copies and GP-SGPR phis.
        let mut from_entry_sgpr: HashSet<Value> = entry_sgprs.keys().copied().collect();
        for _ in 0..MAX_PRIM_MASK_FIXPOINT_ITERS {
            let mut changed = false;
            for (&dst_val, def) in &copy_defs {
                if !from_entry_sgpr.contains(&dst_val) && from_entry_sgpr.contains(&def.src_val) {
                    changed |= from_entry_sgpr.insert(dst_val);
                }
            }
            for (&phi_val, args) in &gp_sgpr_phis {
                if !from_entry_sgpr.contains(&phi_val)
                    && !args.is_empty()
                    && args.iter().all(|a| from_entry_sgpr.contains(a))
                {
                    changed |= from_entry_sgpr.insert(phi_val);
                }
            }
            if !changed {
                break;
            }
        }

        // Backward acyclic proof: a GP-to-GP copy or GP-SGPR phi is `m0_only` iff
        // it has at least one consumer and EVERY consumer is either a direct
        // elidable `s_mov_b32 m0, s<src>` (rooted in `from_entry_sgpr`) or
        // another copy/phi already proved `m0_only`. Requiring membership before
        // insertion ensures cycles can never falsely qualify.
        let mut m0_only_values: HashSet<Value> = HashSet::new();
        for _ in 0..MAX_PRIM_MASK_FIXPOINT_ITERS {
            let mut changed = false;
            let candidate_iter = copy_defs.keys().chain(gp_sgpr_phis.keys()).copied();
            for val in candidate_iter {
                if m0_only_values.contains(&val) {
                    continue;
                }
                let Some(cons) = consumers.get(&val) else {
                    continue;
                };
                if cons.is_empty() {
                    continue;
                }
                let all_m0_only = cons.iter().all(|c| match *c {
                    PrimConsumer::M0Init(src_val) => from_entry_sgpr.contains(&src_val),
                    PrimConsumer::Copy(dst_val) | PrimConsumer::Phi(dst_val) => {
                        m0_only_values.contains(&dst_val)
                    }
                    PrimConsumer::Other(_) => false,
                });
                if all_m0_only {
                    changed |= m0_only_values.insert(val);
                }
            }
            if !changed {
                break;
            }
        }

        for init in &m0_inits {
            if (entry_sgprs.contains_key(&init.src_val) || m0_only_values.contains(&init.src_val))
                && prim_mask_m0_inits_set.insert(init.offset)
            {
                prim_mask_m0_inits.push(init.offset);
            }
        }
        for (&dst_val, def) in &copy_defs {
            if m0_only_values.contains(&dst_val)
                && from_entry_sgpr.contains(&dst_val)
                && prim_mask_m0_inits_set.insert(def.offset)
            {
                prim_mask_m0_inits.push(def.offset);
            }
        }

        let classify_copy_skip = |start_val: Value| -> String {
            let Some(start_cons) = consumers.get(&start_val) else {
                return "no_m0_consumer".to_string();
            };
            if start_cons.is_empty() {
                return "no_m0_consumer".to_string();
            }
            let mut visited_vals = HashSet::new();
            let mut stack = vec![start_val];
            let mut saw_m0 = false;
            let mut saw_phi_cycle = false;
            let mut saw_non_entry = false;
            while let Some(v) = stack.pop() {
                if !visited_vals.insert(v) {
                    saw_phi_cycle = true;
                    continue;
                }
                let Some(cons) = consumers.get(&v) else {
                    continue;
                };
                for &c in cons {
                    match c {
                        PrimConsumer::M0Init(src_val) => {
                            saw_m0 = true;
                            if !from_entry_sgpr.contains(&src_val) {
                                saw_non_entry = true;
                            }
                        }
                        PrimConsumer::Copy(dst_val) | PrimConsumer::Phi(dst_val) => {
                            if !m0_only_values.contains(&dst_val) {
                                stack.push(dst_val);
                            }
                        }
                        PrimConsumer::Other("unverified_word") => {
                            return "unverified_word".to_string();
                        }
                        PrimConsumer::Other("m0_not_vintrp_only") => {
                            return "m0_not_vintrp_only".to_string();
                        }
                        PrimConsumer::Other(name) => {
                            return format!("non_m0_consumer({name})");
                        }
                    }
                }
            }
            if saw_phi_cycle {
                "phi_cycle".to_string()
            } else if saw_non_entry {
                "non_entry_src".to_string()
            } else if !saw_m0 {
                "no_m0_consumer".to_string()
            } else {
                "copy_depth_limit".to_string()
            }
        };

        for (sgpr, off) in unverified_entry_s_movs {
            if !prim_mask_m0_inits_set.contains(&off) {
                prim_skips
                    .entry(sgpr)
                    .or_insert_with(|| "unverified_word".to_string());
            }
        }
        for (sgpr, off, blocked_by) in entry_m0_candidates {
            if !prim_mask_m0_inits_set.contains(&off) {
                let reason = if blocked_by.is_some() {
                    "m0_not_vintrp_only"
                } else {
                    "non_entry_src"
                };
                prim_skips.entry(sgpr).or_insert_with(|| reason.to_string());
            }
        }
        for (sgpr, off, dst_val) in entry_copy_candidates {
            if !prim_mask_m0_inits_set.contains(&off) {
                prim_skips
                    .entry(sgpr)
                    .or_insert_with(|| classify_copy_skip(dst_val));
            }
        }
    }

    let mut phi_args: HashMap<Value, Vec<Value>> = HashMap::new();
    for block in &program.blocks {
        for phi in &block.phis {
            phi_args.insert(phi.value, phi.args.clone());
        }
    }

    let mut read_vgprs = BTreeSet::new();
    let mut read_sgprs = BTreeSet::new();
    let mut visited: HashSet<Value> = HashSet::new();
    let mut worklist: Vec<Value> = Vec::new();
    let mark_operand = |inst: &ir::Inst, op: Operand, wl: &mut Vec<Value>| match op {
        Operand::Vector { reg, dwords } => {
            for d in 0..dwords {
                let r = reg.saturating_add(d);
                if let Some(val) = inst.read(Reg::V(r)) {
                    wl.push(val);
                }
            }
        }
        Operand::Scalar { code, dwords } if code < FIRST_SPECIAL_SGPR => {
            for d in 0..dwords {
                let c = code.saturating_add(d);
                if c < FIRST_SPECIAL_SGPR
                    && let Some(val) = inst.read(Reg::S(c))
                {
                    wl.push(val);
                }
            }
        }
        _ => {}
    };
    let mark_indexed_vgprs = |inst: &ir::Inst, op: Operand, wl: &mut Vec<Value>| {
        if let Operand::Vector { reg, .. } = op {
            let start = u16::from(reg);
            let end = program.vgprs.min(u16::from(u8::MAX) + 1);
            for r in start..end {
                if let Some(val) = inst.read(Reg::V(r as u8)) {
                    wl.push(val);
                }
            }
        }
    };

    for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            match &inst.fields {
                Fields::Sop { dst, src, .. } => {
                    if name == "s_swappc_b64" && elided_swappcs.contains(&inst.machine.offset) {
                        continue;
                    }
                    if name == "s_mov_b32" && prim_mask_m0_inits_set.contains(&inst.machine.offset)
                    {
                        continue;
                    }
                    // In Wave32, `*_b64` lane-mask ops targeting `vcc`/`exec` only
                    // consume the low 32-bit half (lanes 0..31) when `scc` is dead;
                    // skip the unwritten upper entry half when the low half is defined
                    // locally. For even-aligned GP SGPR-pair destinations, only skip
                    // an upper entry half that is NOT covered by `table1`/`user_data`
                    // so genuine 64-bit data ops with bound upper halves remain in
                    // `real_sgpr_reads` and get bound. `gfx10-spv` still fails closed
                    // during SPIR-V emission if it ever needs to materialize an
                    // unbound SGPR.
                    let scc_is_dead = inst
                        .write(Reg::Scc)
                        .is_none_or(|scc_val| use_counts.get(&scc_val).copied().unwrap_or(0) == 0);
                    let is_vcc_exec_dst = matches!(
                        dst,
                        Some(Operand::Scalar { code: d, .. }) if *d == 106 || *d == 126
                    );
                    let is_gp_pair_dst = matches!(
                        dst,
                        Some(Operand::Scalar { code: d, dwords: 2 })
                            if *d < FIRST_SPECIAL_SGPR && *d % 2 == 0
                    );
                    let is_wave32_mask_dst = !program.wave64
                        && scc_is_dead
                        && is_wave32_lane_mask_b64_op(name)
                        && (is_vcc_exec_dst || is_gp_pair_dst);
                    for &op in src {
                        let skip_hi = if is_wave32_mask_dst
                            && let Operand::Scalar { code, dwords: 2 } = op
                            && code < FIRST_SPECIAL_SGPR
                        {
                            let hi_code = code.saturating_add(1);
                            hi_code < FIRST_SPECIAL_SGPR
                                && (is_vcc_exec_dst || !covered_sgprs[hi_code as usize])
                                && inst
                                    .read(Reg::S(code))
                                    .is_some_and(|lo_val| !entry_sgprs.contains_key(&lo_val))
                                && inst
                                    .read(Reg::S(hi_code))
                                    .is_some_and(|hi_val| entry_sgprs.contains_key(&hi_val))
                        } else {
                            false
                        };
                        if skip_hi
                            && let Operand::Scalar { code, .. } = op
                            && let Some(lo_val) = inst.read(Reg::S(code))
                        {
                            worklist.push(lo_val);
                        } else {
                            mark_operand(inst, op, &mut worklist);
                        }
                    }
                    // Mirror `gfx10_spv::ir::effects()` RMW scalar ops that read `dst`.
                    if let Some(d) = *dst
                        && (name.starts_with("s_bitset")
                            || name.starts_with("s_cmov")
                            || matches!(name, "s_addk_i32" | "s_mulk_i32"))
                    {
                        mark_operand(inst, d, &mut worklist);
                    }
                }
                Fields::Sopp { .. } => {}
                Fields::Smem {
                    data,
                    base,
                    soffset,
                    ..
                } => {
                    if let Some(op) = *data
                        && name.contains("_store_")
                    {
                        mark_operand(inst, op, &mut worklist);
                    }
                    mark_operand(inst, *base, &mut worklist);
                    mark_operand(inst, *soffset, &mut worklist);
                }
                Fields::Valu(v) => {
                    let (src_indexed, dst_indexed) = match name {
                        "v_movrels_b32" => (true, false),
                        "v_movreld_b32" => (false, true),
                        "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32" => (true, true),
                        _ => (false, false),
                    };
                    for (i, &op) in v.src.iter().enumerate() {
                        if i == 0 && src_indexed {
                            mark_indexed_vgprs(inst, op, &mut worklist);
                        } else {
                            mark_operand(inst, op, &mut worklist);
                        }
                    }
                    // Mirror `gfx10_spv::ir::effects()` special VGPR reads.
                    if name == "v_movrels_b32"
                        && let Some(val) = inst.read(Reg::V(0))
                    {
                        worklist.push(val);
                    }
                    if name == "v_swap_b32"
                        && let Some(d) = v.dst
                    {
                        mark_operand(inst, d, &mut worklist);
                    }
                    if name == "v_swaprel_b32"
                        && let Some(d) = v.dst
                    {
                        mark_indexed_vgprs(inst, d, &mut worklist);
                    }
                    // `v_movreld_b32` and other `dst_indexed` ops can leave lanes
                    // unmodified across the indexed window; conservatively treat
                    // any `dst_indexed` register window as potentially read.
                    if dst_indexed
                        && name != "v_swaprel_b32"
                        && let Some(d) = v.dst
                    {
                        mark_indexed_vgprs(inst, d, &mut worklist);
                    }
                }
                Fields::Vintrp { src, .. } => {
                    mark_operand(inst, *src, &mut worklist);
                }
                Fields::Ds { addr, data, .. } => {
                    if let Some(op) = *addr {
                        mark_operand(inst, op, &mut worklist);
                    }
                    for &op in data {
                        mark_operand(inst, op, &mut worklist);
                    }
                }
                Fields::Buffer {
                    data,
                    addr,
                    rsrc,
                    soffset,
                    offen,
                    idxen,
                    ..
                } => {
                    if *offen || *idxen {
                        mark_operand(inst, *addr, &mut worklist);
                    }
                    if let Some(op) = *data
                        && (name.contains("_store_") || name.contains("_atomic_"))
                    {
                        mark_operand(inst, op, &mut worklist);
                    }
                    mark_operand(inst, *rsrc, &mut worklist);
                    mark_operand(inst, *soffset, &mut worklist);
                }
                Fields::Image {
                    data,
                    addr,
                    rsrc,
                    sampler,
                    ..
                } => {
                    if name.contains("_store") || name.contains("_atomic_") {
                        mark_operand(inst, *data, &mut worklist);
                    }
                    for &op in addr {
                        mark_operand(inst, op, &mut worklist);
                    }
                    mark_operand(inst, *rsrc, &mut worklist);
                    if let Some(op) = *sampler {
                        mark_operand(inst, op, &mut worklist);
                    }
                }
                Fields::Flat {
                    addr, data, saddr, ..
                } => {
                    if let Some(op) = *addr {
                        mark_operand(inst, op, &mut worklist);
                    }
                    if let Some(op) = *data {
                        mark_operand(inst, op, &mut worklist);
                    }
                    if let Some(op) = *saddr {
                        mark_operand(inst, op, &mut worklist);
                    }
                }
                Fields::Exp { src, .. } => {
                    for op in src.iter().flatten() {
                        mark_operand(inst, *op, &mut worklist);
                    }
                }
            }
        }
    }

    // Any entry GP SGPR seeded directly into `worklist` (before traversing
    // `phi_args`) has a direct instruction read and can never be proven scratch.
    let direct_entry_sgpr_reads: HashSet<u8> = worklist
        .iter()
        .filter_map(|val| entry_sgprs.get(val).copied())
        .collect();

    while let Some(val) = worklist.pop() {
        if !visited.insert(val) {
            continue;
        }
        if let Some(&r) = entry_vgprs.get(&val) {
            read_vgprs.insert(r);
        }
        if let Some(&c) = entry_sgprs.get(&val) {
            read_sgprs.insert(c);
        }
        if let Some(args) = phi_args.get(&val) {
            worklist.extend_from_slice(args);
        }
    }

    let mut proven_scratch_sgprs = match initialized_sgprs {
        Some(init_sgprs) => compute_proven_scratch_sgprs(
            program,
            &entry_sgprs,
            &read_sgprs,
            &direct_entry_sgpr_reads,
            covered_sgprs,
            init_sgprs,
            elided_swappcs,
            &prim_mask_m0_inits_set,
        ),
        None => BTreeSet::new(),
    };
    // `PRIM_MASK` follows the user SGPRs, so it has no binding. A shader short of scalar
    // registers keeps it in a VGPR lane until an interpolation needs `m0` again, which the
    // `m0` rules above cannot see through.
    if stage == ShaderStage::Fragment
        && let Some(init_sgprs) = initialized_sgprs
    {
        for &sgpr in &read_sgprs {
            if sgpr < init_sgprs || covered_sgprs[sgpr as usize] {
                continue;
            }
            let entry = entry_sgprs.iter().find(|&(_, &c)| c == sgpr);
            if entry.is_some_and(|(&value, _)| {
                reaches_only_interpolation_m0(program, value, &|m0| m0_val_other(m0).is_none())
            }) {
                proven_scratch_sgprs.insert(sgpr);
            }
        }
    }

    RealSourceReads {
        vgprs: read_vgprs,
        sgprs: read_sgprs,
        proven_scratch_sgprs,
        prim_mask_m0_inits,
        m0_other,
        prim_skips,
    }
}

/// Prove uncovered entry GP SGPRs at or above `initialized_sgprs` as
/// uninitialized scratch registers.
///
/// An entry GP SGPR `s<c>` is proven scratch iff ALL hold:
/// 1. `c >= initialized_sgprs` and `!covered_sgprs[c]`.
/// 2. `s<c>` has at least one non-elided, non-swap local write in the shader.
/// 3. `s<c>` has no direct (non-phi) instruction read of its entry SSA value.
/// 4. Every phi-argument use of its entry SSA value belongs to a phi on the
///    same register `Reg::S(c)` that has at least one sibling arm proven to
///    depend on a local same-register write via least-fixpoint propagation
///    (pure phi cycles with no locally-defined arm fail closed).
#[allow(clippy::too_many_arguments)]
fn compute_proven_scratch_sgprs(
    program: &ir::Program,
    entry_sgprs: &HashMap<Value, u8>,
    read_sgprs: &BTreeSet<u8>,
    direct_entry_sgpr_reads: &HashSet<u8>,
    covered_sgprs: &[bool; FIRST_SPECIAL_SGPR as usize],
    initialized_sgprs: u8,
    elided_swappcs: &[usize],
    prim_mask_m0_inits_set: &HashSet<usize>,
) -> BTreeSet<u8> {
    let has_candidate = read_sgprs.iter().any(|&c| {
        c >= initialized_sgprs
            && !covered_sgprs[c as usize]
            && !direct_entry_sgpr_reads.contains(&c)
    });
    if !has_candidate {
        return BTreeSet::new();
    }

    let mut entry_val_by_reg: HashMap<u8, Value> = HashMap::new();
    for (&val, &c) in entry_sgprs {
        entry_val_by_reg.insert(c, val);
    }

    let mut local_written_sgprs: HashSet<u8> = HashSet::new();
    let mut has_local_def: HashSet<(Reg, Value)> = HashSet::new();
    for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            if (name == "s_swappc_b64" && elided_swappcs.contains(&inst.machine.offset))
                || (name == "s_mov_b32" && prim_mask_m0_inits_set.contains(&inst.machine.offset))
                || name == "s_swap_b32"
            {
                continue;
            }
            for &(wreg, wval) in &inst.writes {
                if let Reg::S(c) = wreg
                    && c < FIRST_SPECIAL_SGPR
                {
                    local_written_sgprs.insert(c);
                    has_local_def.insert((wreg, wval));
                }
            }
        }
    }

    loop {
        let mut changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                let Reg::S(c) = phi.reg else {
                    continue;
                };
                if c >= FIRST_SPECIAL_SGPR || has_local_def.contains(&(phi.reg, phi.value)) {
                    continue;
                }
                if phi
                    .args
                    .iter()
                    .any(|&a| a != phi.value && has_local_def.contains(&(phi.reg, a)))
                {
                    changed |= has_local_def.insert((phi.reg, phi.value));
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut saw_valid_phi_use: HashSet<Value> = HashSet::new();
    let mut has_disallowed_use: HashSet<Value> = HashSet::new();
    for block in &program.blocks {
        for phi in &block.phis {
            for &arg in &phi.args {
                let Some(&entry_c) = entry_sgprs.get(&arg) else {
                    continue;
                };
                let has_local_sibling = phi
                    .args
                    .iter()
                    .any(|&a| a != arg && has_local_def.contains(&(phi.reg, a)));
                if phi.reg == Reg::S(entry_c) && has_local_sibling {
                    saw_valid_phi_use.insert(arg);
                } else {
                    has_disallowed_use.insert(arg);
                }
            }
        }
    }

    let mut proven = BTreeSet::new();
    for &c in read_sgprs {
        if c < initialized_sgprs
            || covered_sgprs[c as usize]
            || !local_written_sgprs.contains(&c)
            || direct_entry_sgpr_reads.contains(&c)
        {
            continue;
        }
        if entry_val_by_reg
            .get(&c)
            .is_some_and(|val| saw_valid_phi_use.contains(val) && !has_disallowed_use.contains(val))
        {
            proven.insert(c);
        }
    }
    proven
}

/// Check whether an indexed `v_movrel*`/`v_swaprel_b32` window rooted at `base`
/// has a proving local write for a read at `read_loc = (block_idx, inst_idx)`.
///
/// Invariant:
/// - Either `base` itself has a direct non-swap, non-indexed local VGPR write in
///   the program (`local_written_vgprs.contains(&base)`), OR
/// - A *different* indirect-write instruction (`write_loc != read_loc`) writes
///   the exact same base register (`write_base == base`).
///
/// Excluding `write_loc == read_loc` prevents a lone `v_movreld*`/`v_swaprel_b32`
/// instruction from self-proving its own uninitialized destination window.
/// Matching `write_base == base` (rather than `write_base <= reg`) prevents an
/// unrelated indirect write at a lower VGPR window from falsely proving a higher
/// uninitialized window.
pub(super) fn movrel_window_has_write(
    local_written_vgprs: &HashSet<u8>,
    movrel_write_bases: &[((usize, usize), u8)],
    read_loc: (usize, usize),
    base: u8,
) -> bool {
    local_written_vgprs.contains(&base)
        || movrel_write_bases
            .iter()
            .any(|&(write_loc, write_base)| write_loc != read_loc && write_base == base)
}
