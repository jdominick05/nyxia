use super::*;

/// Derive GFX10 `exp pos1..pos3` clip/cull position-output layout from `OSG1`.
///
/// Synthesizes the equivalent AMD GFX10 `PA_CL_VS_OUT_CNTL` bits (`clip_mask`
/// in bits `0..8`, `cull_mask` in bits `8..16`, `ccdist0_ena` at bit `22`,
/// `ccdist1_ena` at bit `23`) and delegates compaction, `ClipAndCull` overlap
/// handling, and `clip + cull <= 8` validation to
/// [`PositionOutputs::from_pa_cl_vs_out_cntl`].
///
/// Returns `Ok(None)` when no clip/cull semantics are present (and for stages
/// other than `Vertex` / `Mesh`). Returns both the layout and the allocated
/// `pos1..pos3` slot mask because `PositionOutputs` exposes no public slot
/// accessor.
pub(super) fn derive_position_outputs(
    outputs: &[DxbcSignatureElement],
    stage: ShaderStage,
) -> Result<Option<(PositionOutputs, [bool; 3])>, ShaderBridgeError> {
    if !matches!(stage, ShaderStage::Vertex | ShaderStage::Mesh) {
        return Ok(None);
    }

    let mut clip_mask = 0u8;
    let mut cull_mask = 0u8;
    let mut seen: HashSet<(u32, u32)> = HashSet::new();
    let mut saw_unsupported_pos_sv = false;

    for el in outputs {
        let (is_clip, is_cull, is_rt_or_vp) = match el.system_value_type {
            2 => (true, false, false),
            3 => (false, true, false),
            4 | 5 => (false, false, true),
            0 => (
                el.semantic_name.eq_ignore_ascii_case("SV_CLIPDISTANCE"),
                el.semantic_name.eq_ignore_ascii_case("SV_CULLDISTANCE"),
                el.semantic_name
                    .eq_ignore_ascii_case("SV_RENDERTARGETARRAYINDEX")
                    || el
                        .semantic_name
                        .eq_ignore_ascii_case("SV_VIEWPORTARRAYINDEX"),
            ),
            _ => (false, false, false),
        };

        if is_rt_or_vp {
            // `OSG1` does not disambiguate discrete (.z/.w) vs side-bus packed
            // `Layer`/`ViewportIndex`; keep these fail-closed until hardware
            // state is available.
            saw_unsupported_pos_sv = true;
            continue;
        }
        if !is_clip && !is_cull {
            continue;
        }

        let sv_type = if is_clip { 2u32 } else { 3u32 };
        if el.semantic_index > 1 {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM clip/cull semantic index out of range",
            ));
        }
        if !seen.insert((sv_type, el.semantic_index)) {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM duplicate clip/cull OSG1 semantic",
            ));
        }
        // Use `el.mask & 0xF` (declared output mask), NOT `read_write_mask`
        // (which records components never written in OSG1).
        let mask = el.mask & 0xF;
        // Require non-empty prefix-contiguous masks because
        // `from_pa_cl_vs_out_cntl` densely compacts enabled channels.
        if mask == 0 || (mask & (mask + 1)) != 0 {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM clip/cull OSG1 mask must be non-empty prefix-contiguous",
            ));
        }
        let shifted = mask << (el.semantic_index * 4);
        if is_clip {
            clip_mask |= shifted;
        } else {
            cull_mask |= shifted;
        }
    }

    if clip_mask == 0 && cull_mask == 0 {
        return Ok(None);
    }
    if saw_unsupported_pos_sv {
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM position output with array/viewport index unsupported",
        ));
    }
    if clip_mask.count_ones() + cull_mask.count_ones() > 8 {
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM combined clip and cull distance count exceeds 8",
        ));
    }

    let ccdist0_ena = (clip_mask & 0x0F) != 0 || (cull_mask & 0x0F) != 0;
    let ccdist1_ena = (clip_mask & 0xF0) != 0 || (cull_mask & 0xF0) != 0;
    let raw = u32::from(clip_mask)
        | (u32::from(cull_mask) << 8)
        | (u32::from(ccdist0_ena) << 22)
        | (u32::from(ccdist1_ena) << 23);

    // Mirror `PositionOutputs::from_pa_cl_vs_out_cntl` slot compaction:
    // without `misc_ena`, `ccdist0` occupies `pos1` (slot 0) and `ccdist1`
    // occupies the next slot (`pos2` when `ccdist0` is present, else `pos1`).
    let mut allocated = [false; 3];
    let mut next_slot = 0usize;
    if ccdist0_ena {
        allocated[next_slot] = true;
        next_slot += 1;
    }
    if ccdist1_ena {
        allocated[next_slot] = true;
    }

    Ok(Some((
        PositionOutputs::from_pa_cl_vs_out_cntl(raw),
        allocated,
    )))
}

pub(super) fn validate_stage_exports(
    program: &ir::Program,
    stage: ShaderStage,
    unpacked: &UnpackedFssm,
    osg_summary: &str,
    pos_slots: [bool; 3],
) -> Result<(), ShaderBridgeError> {
    for block in &program.blocks {
        for inst in &block.insts {
            if inst.name() != "exp" {
                continue;
            }
            if let Fields::Exp { target, .. } = inst.fields {
                let pos_aux_ok = (13..=15).contains(&target) && pos_slots[(target - 13) as usize];
                let valid = match stage {
                    // `gfx10-spv` accepts `pos0` (12), allocated `pos1..3` (13..=15),
                    // and `param0..31` (32..=63); reject `null` (9) and unconfigured
                    // `pos1..3` here with `fssm_exp_target_diag`.
                    ShaderStage::Vertex => {
                        target == 12 || pos_aux_ok || (32..=63).contains(&target)
                    }
                    ShaderStage::Mesh => {
                        target == 12 || target == 20 || pos_aux_ok || (32..=63).contains(&target)
                    }
                    ShaderStage::Fragment => (0..=9).contains(&target),
                    _ => false,
                };
                if !valid {
                    maybe_emit_fssm_exp_target_diag(stage, target, osg_summary, unpacked);
                    return Err(ShaderBridgeError::Unsupported(
                        "NOBC FSSM unsupported exp target for stage",
                    ));
                }
            }
        }
    }
    Ok(())
}

pub(super) fn derive_stage_inputs(
    program: &ir::Program,
    container: &DxbcContainer<'_>,
    stage: ShaderStage,
    real_vgpr_reads: &BTreeSet<u8>,
    real_sgpr_reads: &BTreeSet<u8>,
    compute_meta: Option<FssmComputeMeta>,
    unpacked: &UnpackedFssm,
) -> Result<Vec<(Value, Input)>, ShaderBridgeError> {
    derive_stage_inputs_with_hw_vgprs(
        program,
        container,
        stage,
        real_vgpr_reads,
        real_sgpr_reads,
        compute_meta,
        unpacked,
    )
    .map(|(inputs, _)| inputs)
}

fn operand_contains_vgpr(op: Operand, target: u8) -> bool {
    matches!(
        op,
        Operand::Vector { reg, dwords }
            if target >= reg && target < reg.saturating_add(dwords)
    )
}

fn indexed_operand_contains_vgpr(op: Operand, vgprs: u16, target: u8) -> bool {
    matches!(
        op,
        Operand::Vector { reg, .. }
            if u16::from(target) >= u16::from(reg) && u16::from(target) < vgprs
    )
}

/// Mirror `collect_real_source_reads` (and `gfx10_spv::ir::operand_reads`,
/// which is `pub(crate)` upstream) across all `Fields` variants for VGPR
/// source operands.
///
/// Preserves store/atomic data operands, address/index operands, implicit
/// accumulator destinations (`v_fmac_*`, `v_pk_fmac_*`, `v_mac_*`,
/// `v_dot*c_*`, `v_writelane_b32`, `v_interp_p2_f32`), and SDWA preserving
/// writes (`dst_unused == 2`) as real reads so uninitialized destination reads
/// continue to fail closed.
fn inst_reads_vgpr_as_real_source(inst: &ir::Inst, vgprs: u16, target: u8) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            let (src_indexed, dst_indexed) = match name {
                "v_movrels_b32" => (true, false),
                "v_movreld_b32" => (false, true),
                "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32" => (true, true),
                _ => (false, false),
            };
            if v.src.iter().enumerate().any(|(i, &op)| {
                if i == 0 && src_indexed {
                    indexed_operand_contains_vgpr(op, vgprs, target)
                } else {
                    operand_contains_vgpr(op, target)
                }
            }) {
                return true;
            }
            if name == "v_movrels_b32" && target == 0 {
                return true;
            }
            if let Some(d) = v.dst {
                if name == "v_swap_b32" && operand_contains_vgpr(d, target) {
                    return true;
                }
                if dst_indexed && indexed_operand_contains_vgpr(d, vgprs, target) {
                    return true;
                }
                let is_implicit_dst_read = name.starts_with("v_fmac_")
                    || name.starts_with("v_pk_fmac_")
                    || name.starts_with("v_mac_")
                    || matches!(
                        name,
                        "v_dot2c_f32_f16" | "v_dot4c_i32_i8" | "v_writelane_b32"
                    )
                    || v.sdwa.is_some_and(|s| s.dst_unused == 2);
                if is_implicit_dst_read && operand_contains_vgpr(d, target) {
                    return true;
                }
            }
            false
        }
        Fields::Vintrp { dst, src, .. } => {
            operand_contains_vgpr(*src, target)
                || (name == "v_interp_p2_f32" && operand_contains_vgpr(*dst, target))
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
            ((*offen || *idxen) && operand_contains_vgpr(*addr, target))
                || operand_contains_vgpr(*rsrc, target)
                || operand_contains_vgpr(*soffset, target)
                || (data.is_some_and(|op| operand_contains_vgpr(op, target))
                    && (name.contains("_store_") || name.contains("_atomic_")))
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            ..
        } => {
            ((name.contains("_store") || name.contains("_atomic_"))
                && operand_contains_vgpr(*data, target))
                || addr.iter().any(|&op| operand_contains_vgpr(op, target))
                || operand_contains_vgpr(*rsrc, target)
                || sampler.is_some_and(|op| operand_contains_vgpr(op, target))
        }
        Fields::Flat {
            addr, data, saddr, ..
        } => {
            addr.is_some_and(|op| operand_contains_vgpr(op, target))
                || data.is_some_and(|op| operand_contains_vgpr(op, target))
                || saddr.is_some_and(|op| operand_contains_vgpr(op, target))
        }
        Fields::Ds { addr, data, .. } => {
            addr.is_some_and(|op| operand_contains_vgpr(op, target))
                || data.iter().any(|&op| operand_contains_vgpr(op, target))
        }
        Fields::Exp { src, .. } => src
            .iter()
            .flatten()
            .any(|&op| operand_contains_vgpr(op, target)),
        Fields::Smem {
            data,
            base,
            soffset,
            ..
        } => {
            operand_contains_vgpr(*base, target)
                || operand_contains_vgpr(*soffset, target)
                || (name.contains("_store_")
                    && data.is_some_and(|op| operand_contains_vgpr(op, target)))
        }
        Fields::Sop { dst, src, .. } => {
            src.iter().any(|&op| operand_contains_vgpr(op, target))
                || (dst.is_some_and(|op| operand_contains_vgpr(op, target))
                    && (name.starts_with("s_bitset")
                        || name.starts_with("s_cmov")
                        || matches!(name, "s_addk_i32" | "s_mulk_i32")))
        }
        Fields::Sopp { .. } => false,
    }
}

enum BaryDef<'a> {
    Copy(Value),
    Phi(&'a [Value]),
}

fn plain_vgpr_mov_copy(inst: &ir::Inst) -> Option<(Value, Value)> {
    if inst.name() != "v_mov_b32" {
        return None;
    }
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    if v.neg != 0
        || v.abs != 0
        || v.neg_hi != 0
        || v.opsel != 0
        || v.opsel_hi != 0
        || v.clamp
        || v.omod != 0
        || v.sdwa.is_some()
        || v.dpp.is_some()
    {
        return None;
    }
    let Some(Operand::Vector {
        reg: dst_reg,
        dwords: 1,
    }) = v.dst
    else {
        return None;
    };
    let [
        Operand::Vector {
            reg: src_reg,
            dwords: 1,
        },
    ] = v.src.as_slice()
    else {
        return None;
    };
    let dst_val = inst.write(Reg::V(dst_reg))?;
    let src_val = inst.read(Reg::V(*src_reg))?;
    Some((dst_val, src_val))
}

/// Trace a barycentric operand SSA `Value` back through plain `v_mov_b32`
/// copies and single-origin phis (with cycle guard) to its unique entry VGPR.
fn resolve_bary_entry_vgpr(
    start: Value,
    entry_vgprs: &HashMap<Value, u8>,
    defs: &HashMap<Value, BaryDef<'_>>,
) -> Option<u8> {
    fn walk(
        val: Value,
        entry_vgprs: &HashMap<Value, u8>,
        defs: &HashMap<Value, BaryDef<'_>>,
        visited: &mut HashSet<Value>,
    ) -> Result<Option<u8>, ()> {
        if let Some(&entry_r) = entry_vgprs.get(&val) {
            return Ok(Some(entry_r));
        }
        if !visited.insert(val) {
            return Ok(None);
        }
        match defs.get(&val) {
            Some(BaryDef::Copy(src)) => walk(*src, entry_vgprs, defs, visited),
            Some(BaryDef::Phi(args)) => {
                if args.is_empty() {
                    return Err(());
                }
                let mut found: Option<u8> = None;
                for &arg in *args {
                    if let Some(r) = walk(arg, entry_vgprs, defs, visited)? {
                        match found {
                            None => found = Some(r),
                            Some(prev) if prev == r => {}
                            Some(_) => return Err(()),
                        }
                    }
                }
                Ok(found)
            }
            None => Err(()),
        }
    }

    let mut visited = HashSet::new();
    match walk(start, entry_vgprs, defs, &mut visited) {
        Ok(Some(r)) => Some(r),
        _ => None,
    }
}

/// Prove unmapped entry VGPRs at or above `hardware_vgprs` as uninitialized
/// scratch registers.
///
/// An unmapped VGPR `v<r>` with `r >= hardware_vgprs` is proven scratch iff
/// every non-inactive-lane use of its entry SSA value is either:
/// 1. a phi arm on the same VGPR `Reg::V(r)` with at least one sibling arm
///    proven to depend on a local non-swap, non-indexed write to `Reg::V(r)`
///    via least-fixpoint propagation (requiring a local write to `v<r>` in the
///    program, so pure phi cycles fail closed), or
/// 2. an indexed `v_movrel*`/`v_swaprel_b32` window element (`r >= base`,
///    never the implicit `v0` lane index or a direct source operand) whose
///    window satisfies `movrel_window_has_write`.
fn compute_proven_scratch_vgprs(
    program: &ir::Program,
    real_vgpr_reads: &BTreeSet<u8>,
    mapped_vgprs: &HashMap<u8, Input>,
    hardware_vgprs: u32,
) -> HashSet<u8> {
    let has_unmapped_high = real_vgpr_reads
        .iter()
        .any(|&r| !mapped_vgprs.contains_key(&r) && u32::from(r) >= hardware_vgprs);
    if !has_unmapped_high {
        return HashSet::new();
    }

    let mut entry_vgprs: HashMap<Value, u8> = HashMap::new();
    let mut entry_val_by_reg: HashMap<u8, Value> = HashMap::new();
    for &(reg, val) in &program.inputs {
        if let Reg::V(r) = reg {
            entry_vgprs.insert(val, r);
            entry_val_by_reg.insert(r, val);
        }
    }

    let mut local_written_vgprs: HashSet<u8> = HashSet::new();
    let mut phi_local_written_vgprs: HashSet<u8> = HashSet::new();
    let mut movrel_write_bases: Vec<((usize, usize), u8)> = Vec::new();
    let mut has_local_def: HashSet<(Reg, Value)> = HashSet::new();
    for (block_idx, block) in program.blocks.iter().enumerate() {
        for (inst_idx, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            let is_movrel_write = matches!(
                name,
                "v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32"
            );
            if is_movrel_write
                && let Fields::Valu(v) = &inst.fields
                && let Some(Operand::Vector { reg: base_d, .. }) = v.dst
            {
                movrel_write_bases.push(((block_idx, inst_idx), base_d));
            }
            // Indirect `v_movreld*` / `v_swaprel_b32` writes only touch `v[base + m0]`,
            // not unconditionally `base`; exclude them from `local_written_vgprs` so
            // `movrel_window_has_write` cannot self-prove an uninitialized window,
            // while still seeding their SSA writes as local defs for the phi path.
            if name != "v_swap_b32" {
                for &(wreg, wval) in &inst.writes {
                    if let Reg::V(r) = wreg {
                        phi_local_written_vgprs.insert(r);
                        has_local_def.insert((wreg, wval));
                        if !is_movrel_write {
                            local_written_vgprs.insert(r);
                        }
                    }
                }
            }
        }
    }

    loop {
        let mut changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::V(_)) || has_local_def.contains(&(phi.reg, phi.value)) {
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
    let mut saw_valid_movrel_use: HashSet<Value> = HashSet::new();
    let mut has_disallowed_use: HashSet<Value> = HashSet::new();
    for (block_idx, block) in program.blocks.iter().enumerate() {
        for phi in &block.phis {
            for &arg in &phi.args {
                let Some(&entry_r) = entry_vgprs.get(&arg) else {
                    continue;
                };
                let has_local_sibling = phi
                    .args
                    .iter()
                    .any(|&a| a != arg && has_local_def.contains(&(phi.reg, a)));
                if phi.reg == Reg::V(entry_r) && has_local_sibling {
                    saw_valid_phi_use.insert(arg);
                } else {
                    has_disallowed_use.insert(arg);
                }
            }
        }
        for (inst_idx, inst) in block.insts.iter().enumerate() {
            let read_loc = (block_idx, inst_idx);
            let name = inst.name();
            let movrel_info = match (&inst.fields, name) {
                (
                    Fields::Valu(v),
                    "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32"
                    | "v_swaprel_b32",
                ) => {
                    let src_base = match v.src.first() {
                        Some(Operand::Vector { reg, .. }) => Some(*reg),
                        _ => None,
                    };
                    let dst_base = match v.dst {
                        Some(Operand::Vector { reg, .. }) => Some(reg),
                        _ => None,
                    };
                    let src_is_direct = name == "v_movreld_b32";
                    let (src_idx_base, dst_idx_base) = match name {
                        "v_movrels_b32" => (src_base, None),
                        "v_movreld_b32" => (None, dst_base),
                        _ => (src_base, dst_base),
                    };
                    let direct_src_range = if src_is_direct {
                        match v.src.first() {
                            Some(Operand::Vector { reg, dwords }) => {
                                Some((*reg, reg.saturating_add(*dwords)))
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    Some((src_idx_base, dst_idx_base, direct_src_range))
                }
                _ => None,
            };
            for &(rreg, val) in &inst.reads {
                let Some(&entry_r) = entry_vgprs.get(&val) else {
                    continue;
                };
                // Ignore inactive-lane preserved destination old values on
                // masked loads and non-swap, non-indexed writes when the VGPR
                // is written by `inst` and is not a real source operand.
                let is_written = inst.writes.iter().any(|&(wreg, _)| wreg == Reg::V(entry_r));
                let is_inactive_lane_dst_old_val = !matches!(
                    name,
                    "v_swap_b32"
                        | "v_movreld_b32"
                        | "v_movrelsd_b32"
                        | "v_movrelsd_2_b32"
                        | "v_swaprel_b32"
                ) && rreg == Reg::V(entry_r)
                    && is_written
                    && !inst_reads_vgpr_as_real_source(inst, program.vgprs, entry_r);
                if is_inactive_lane_dst_old_val {
                    continue;
                }
                let allowed = if let Some((src_idx, dst_idx, direct_src_range)) = movrel_info {
                    let hits_direct_src =
                        direct_src_range.is_some_and(|(lo, hi)| entry_r >= lo && entry_r < hi);
                    let in_src_win = src_idx.is_some_and(|b| {
                        entry_r >= b
                            && movrel_window_has_write(
                                &local_written_vgprs,
                                &movrel_write_bases,
                                read_loc,
                                b,
                            )
                    });
                    let in_dst_win = dst_idx.is_some_and(|b| {
                        entry_r >= b
                            && movrel_window_has_write(
                                &local_written_vgprs,
                                &movrel_write_bases,
                                read_loc,
                                b,
                            )
                    });
                    !hits_direct_src && rreg == Reg::V(entry_r) && (in_src_win || in_dst_win)
                } else {
                    false
                };
                if allowed {
                    saw_valid_movrel_use.insert(val);
                } else {
                    has_disallowed_use.insert(val);
                }
            }
        }
    }

    let mut proven = HashSet::new();
    for &reg in real_vgpr_reads {
        if mapped_vgprs.contains_key(&reg) || u32::from(reg) < hardware_vgprs {
            continue;
        }
        if let Some(val) = entry_val_by_reg.get(&reg) {
            let phi_ok = saw_valid_phi_use.contains(val) && phi_local_written_vgprs.contains(&reg);
            let movrel_ok = saw_valid_movrel_use.contains(val);
            if (phi_ok || movrel_ok) && !has_disallowed_use.contains(val) {
                proven.insert(reg);
            }
        }
    }
    proven
}

/// Offset of `SPI_PS_INPUT_ENA` (`u32` LE) in the pixel `FSSM` header.
const FSSM_PS_INPUT_ENA_OFFSET: usize = 0x248;

/// `SPI_PS_INPUT_ENA` bits `0..=6`: the six barycentric pairs and the pull model.
const PS_ENA_INTERPOLATION_MASK: u32 = 0x7F;

/// `SPI_PS_INPUT_ENA` bits `0..=3`: the perspective pairs and the pull model.
const PS_ENA_PERSPECTIVE_MASK: u32 = 0xF;

/// `SPI_PS_INPUT_ENA.POS_W_FLOAT_ENA`.
const PS_ENA_POS_W: u32 = 1 << 11;

/// The pixel input VGPRs that `SPI_PS_INPUT_ENA` loads.
struct PsInputLayout {
    /// VGPR to input, for the inputs the translator can supply.
    mapped: HashMap<u8, Input>,
    /// How many VGPRs the hardware loads, supplied or not.
    vgprs: u32,
}

/// The word the header states, or `None` when the header ends before it or leaves it zero
/// (the hardware needs one interpolation mode, so zero states nothing).
fn stated_ps_input_ena(unpacked: &UnpackedFssm) -> Option<u32> {
    let end = FSSM_PS_INPUT_ENA_OFFSET + 4;
    if unpacked.code_off < end || unpacked.raw.len() < end {
        return None;
    }
    Some(read_u32_le(&unpacked.raw, FSSM_PS_INPUT_ENA_OFFSET)).filter(|&ena| ena != 0)
}

/// The hardware packs the enabled inputs from `v0` upward in bit order: two VGPRs for each
/// barycentric pair, three for the pull model, one for every other input (Mesa register
/// database, `SPI_PS_INPUT_ENA`). A word without an interpolation mode, or with `POS_W`
/// and no perspective mode, is not one the hardware accepts (LLVM `SIISelLowering`).
fn ps_input_layout(ena: u32) -> Result<PsInputLayout, ShaderBridgeError> {
    if ena > 0xFFFF
        || ena & PS_ENA_INTERPOLATION_MASK == 0
        || (ena & PS_ENA_POS_W != 0 && ena & PS_ENA_PERSPECTIVE_MASK == 0)
    {
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM fragment SPI_PS_INPUT_ENA invalid",
        ));
    }
    let mut mapped = HashMap::new();
    let mut next = 0u8;
    for bit in (0u8..16).filter(|&bit| ena & (1 << bit) != 0) {
        let pair = match bit {
            0 => Some(Barycentric::PerspectiveSample),
            1 => Some(Barycentric::PerspectiveCenter),
            2 => Some(Barycentric::PerspectiveCentroid),
            4 => Some(Barycentric::LinearSample),
            5 => Some(Barycentric::LinearCenter),
            6 => Some(Barycentric::LinearCentroid),
            _ => None,
        };
        if let Some(kind) = pair {
            for index in 0..2 {
                mapped.insert(next, Input::Barycentric { kind, index });
                next += 1;
            }
            continue;
        }
        match bit {
            // Pull model: I/W, J/W and 1/W.
            3 => next += 3,
            8..=11 => {
                mapped.insert(next, Input::Position(bit - 8));
                next += 1;
            }
            12 => {
                mapped.insert(next, Input::FrontFace);
                next += 1;
            }
            // Line stipple, ancillary, sample coverage and fixed-point position.
            _ => next += 1,
        }
    }
    Ok(PsInputLayout {
        mapped,
        vgprs: u32::from(next),
    })
}

pub(super) fn derive_stage_inputs_with_hw_vgprs(
    program: &ir::Program,
    container: &DxbcContainer<'_>,
    stage: ShaderStage,
    real_vgpr_reads: &BTreeSet<u8>,
    real_sgpr_reads: &BTreeSet<u8>,
    compute_meta: Option<FssmComputeMeta>,
    unpacked: &UnpackedFssm,
) -> Result<(Vec<(Value, Input)>, Option<u32>), ShaderBridgeError> {
    let mut io_inputs = Vec::new();
    let mut hardware_vgprs: Option<u32> = None;
    let find_input = |reg: Reg| -> Option<Value> {
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
    };

    match stage {
        ShaderStage::Vertex => {
            let mut vgpr_map: HashMap<u8, Input> = HashMap::new();
            vgpr_map.insert(0, Input::VertexId);
            vgpr_map.insert(3, Input::InstanceId);
            let mut hw_vgprs: u32 = 4;
            for el in &container.inputs {
                if el.system_value_type != 0
                    || matches!(
                        el.semantic_name.to_ascii_uppercase().as_str(),
                        "SV_VERTEXID" | "SV_INSTANCEID" | "SV_PRIMITIVEID"
                    )
                {
                    continue;
                }
                let mask = el.mask & 0xF;
                if el.register > 62 || mask == 0 {
                    maybe_emit_fssm_vgpr_diag(
                        stage,
                        "vertex_isg_invalid",
                        real_vgpr_reads,
                        &container.inputs,
                        unpacked,
                        program,
                        &vgpr_map,
                        None,
                        None,
                    );
                    return Err(ShaderBridgeError::Unsupported(
                        "NOBC FSSM vertex ISG1 attribute register or mask invalid",
                    ));
                }
                let row = el.register as u8;
                for ch in 0u8..4 {
                    if (mask & (1 << ch)) == 0 {
                        continue;
                    }
                    let vgpr = 4u8 + row * 4 + ch;
                    if vgpr_map
                        .insert(vgpr, Input::Attribute { row, channel: ch })
                        .is_some()
                    {
                        maybe_emit_fssm_vgpr_diag(
                            stage,
                            "vertex_isg_duplicate",
                            real_vgpr_reads,
                            &container.inputs,
                            unpacked,
                            program,
                            &vgpr_map,
                            None,
                            None,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM vertex ISG1 attribute VGPR collision",
                        ));
                    }
                    hw_vgprs = hw_vgprs.max(u32::from(vgpr) + 1);
                }
            }
            hardware_vgprs = Some(hw_vgprs);
            let proven_scratch =
                compute_proven_scratch_vgprs(program, real_vgpr_reads, &vgpr_map, hw_vgprs);
            for &reg in real_vgpr_reads {
                if let Some(&input) = vgpr_map.get(&reg) {
                    if let Some(val) = find_input(Reg::V(reg)) {
                        io_inputs.push((val, input));
                    }
                    continue;
                }
                if proven_scratch.contains(&reg) {
                    continue;
                }
                maybe_emit_fssm_vgpr_diag(
                    stage,
                    "vertex_vgpr_unmapped",
                    real_vgpr_reads,
                    &container.inputs,
                    unpacked,
                    program,
                    &vgpr_map,
                    Some(&proven_scratch),
                    None,
                );
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM vertex VGPR input mapping unavailable",
                ));
            }
        }
        ShaderStage::Fragment => {
            let mut entry_vgprs: HashMap<Value, u8> = HashMap::new();
            for &(reg, val) in &program.inputs {
                if let Reg::V(r) = reg {
                    entry_vgprs.insert(val, r);
                }
            }
            let mut bary_defs: HashMap<Value, BaryDef<'_>> = HashMap::new();
            for block in &program.blocks {
                for phi in &block.phis {
                    if matches!(phi.reg, Reg::V(_)) {
                        bary_defs.insert(phi.value, BaryDef::Phi(&phi.args));
                    }
                }
                for inst in &block.insts {
                    if let Some((dst_val, src_val)) = plain_vgpr_mov_copy(inst) {
                        bary_defs.insert(dst_val, BaryDef::Copy(src_val));
                    }
                }
            }

            let layout = stated_ps_input_ena(unpacked)
                .map(ps_input_layout)
                .transpose()?;
            let mut bary_i = BTreeSet::new();
            let mut bary_j = BTreeSet::new();
            let mut computed_bary = false;
            for block in &program.blocks {
                for inst in &block.insts {
                    let name = inst.name();
                    let (is_i, src_reg) = match &inst.fields {
                        Fields::Vintrp {
                            src: Operand::Vector { reg, .. },
                            ..
                        } => match name {
                            "v_interp_p1_f32" => (true, *reg),
                            "v_interp_p2_f32" => (false, *reg),
                            _ => continue,
                        },
                        Fields::Valu(v) => match name {
                            "v_interp_p1ll_f16" | "v_interp_p1lv_f16" => match v.src.get(1) {
                                Some(Operand::Vector { reg, .. }) => (true, *reg),
                                _ => continue,
                            },
                            "v_interp_p2_f16" => match v.src.get(1) {
                                Some(Operand::Vector { reg, .. }) => (false, *reg),
                                _ => continue,
                            },
                            _ => continue,
                        },
                        _ => continue,
                    };
                    let resolved = inst
                        .read(Reg::V(src_reg))
                        .and_then(|val| resolve_bary_entry_vgpr(val, &entry_vgprs, &bary_defs));
                    // With the layout stated, `i` and `j` may be any value: the
                    // hardware interpolates with whatever the VGPR holds. An operand
                    // that does come from entry must still be its half of a pair.
                    if let Some(layout) = &layout {
                        match resolved.map(|reg| (reg, layout.mapped.get(&reg))) {
                            None => {
                                computed_bary = true;
                                continue;
                            }
                            Some((reg, Some(&Input::Barycentric { index, .. })))
                                if index == u8::from(!is_i) =>
                            {
                                if is_i {
                                    bary_i.insert(reg);
                                } else {
                                    bary_j.insert(reg);
                                }
                                continue;
                            }
                            Some(_) => {}
                        }
                    }
                    let Some(entry_reg) = resolved.filter(|_| layout.is_none()) else {
                        let empty_mapped = HashMap::new();
                        maybe_emit_fssm_vgpr_diag(
                            stage,
                            "fragment_bary_unexpected",
                            real_vgpr_reads,
                            &container.inputs,
                            unpacked,
                            program,
                            &empty_mapped,
                            None,
                            Some((&bary_i, &bary_j)),
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM fragment barycentric VGPR layout unexpected",
                        ));
                    };
                    if is_i {
                        bary_i.insert(entry_reg);
                    } else {
                        bary_j.insert(entry_reg);
                    }
                }
            }
            // Without the word, only one pair at `v0`/`v1` can be told apart.
            if layout.is_none() && (bary_i.len() > 1 || bary_j.len() > 1) {
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM multiple barycentric pairs require SPI_PS_INPUT_ADDR",
                ));
            }
            if layout.is_none()
                && (!bary_i.iter().all(|&r| r == 0) || !bary_j.iter().all(|&r| r == 1))
            {
                let empty_mapped = HashMap::new();
                maybe_emit_fssm_vgpr_diag(
                    stage,
                    "fragment_bary_unexpected",
                    real_vgpr_reads,
                    &container.inputs,
                    unpacked,
                    program,
                    &empty_mapped,
                    None,
                    Some((&bary_i, &bary_j)),
                );
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM fragment barycentric VGPR layout unexpected",
                ));
            }
            // A header that does not state the word leaves the rules below: a single
            // observed `(i, j)` register pair is `PerspectiveCenter`, and system
            // values follow it in signature order.
            let mut mapped_vgprs: HashMap<u8, Input> = layout
                .as_ref()
                .map_or_else(HashMap::new, |layout| layout.mapped.clone());
            if let Some(&i_reg) = bary_i.iter().next()
                && layout.is_none()
            {
                mapped_vgprs.insert(
                    i_reg,
                    Input::Barycentric {
                        kind: Barycentric::PerspectiveCenter,
                        index: 0,
                    },
                );
            }
            if let Some(&j_reg) = bary_j.iter().next()
                && layout.is_none()
            {
                mapped_vgprs.insert(
                    j_reg,
                    Input::Barycentric {
                        kind: Barycentric::PerspectiveCenter,
                        index: 1,
                    },
                );
            }

            let has_unmapped = real_vgpr_reads
                .iter()
                .any(|r| !mapped_vgprs.contains_key(r));
            if has_unmapped && layout.is_none() {
                let mut sv_position: Option<&DxbcSignatureElement> = None;
                let mut sv_front_face: Option<&DxbcSignatureElement> = None;
                for el in &container.inputs {
                    let is_sv_prefix = el
                        .semantic_name
                        .get(..3)
                        .is_some_and(|p| p.eq_ignore_ascii_case("SV_"));
                    let is_sv = el.system_value_type != 0 || is_sv_prefix;
                    if !is_sv {
                        continue;
                    }
                    let is_pos = el.system_value_type == 1
                        || el.semantic_name.eq_ignore_ascii_case("SV_POSITION");
                    let is_front_face = el.system_value_type == 9
                        || el.semantic_name.eq_ignore_ascii_case("SV_ISFRONTFACE");
                    if is_pos {
                        if sv_position.is_some() {
                            maybe_emit_fssm_vgpr_diag(
                                stage,
                                "fragment_sv_duplicate",
                                real_vgpr_reads,
                                &container.inputs,
                                unpacked,
                                program,
                                &mapped_vgprs,
                                None,
                                Some((&bary_i, &bary_j)),
                            );
                            return Err(ShaderBridgeError::Unsupported(
                                "NOBC FSSM fragment duplicate SV_Position input",
                            ));
                        }
                        sv_position = Some(el);
                    } else if is_front_face {
                        if el.read_write_mask == 0 {
                            continue;
                        }
                        if sv_front_face.is_some() {
                            maybe_emit_fssm_vgpr_diag(
                                stage,
                                "fragment_sv_duplicate",
                                real_vgpr_reads,
                                &container.inputs,
                                unpacked,
                                program,
                                &mapped_vgprs,
                                None,
                                Some((&bary_i, &bary_j)),
                            );
                            return Err(ShaderBridgeError::Unsupported(
                                "NOBC FSSM fragment duplicate SV_IsFrontFace input",
                            ));
                        }
                        sv_front_face = Some(el);
                    } else {
                        if el.read_write_mask == 0 {
                            continue;
                        }
                        maybe_emit_fssm_vgpr_diag(
                            stage,
                            "fragment_sv_unsupported",
                            real_vgpr_reads,
                            &container.inputs,
                            unpacked,
                            program,
                            &mapped_vgprs,
                            None,
                            Some((&bary_i, &bary_j)),
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM fragment system value input unsupported",
                        ));
                    }
                }

                if sv_position.is_some() || sv_front_face.is_some() {
                    let bary_ok = bary_i.iter().all(|&r| r == 0) && bary_j.iter().all(|&r| r == 1);
                    if !bary_ok {
                        maybe_emit_fssm_vgpr_diag(
                            stage,
                            "fragment_bary_unexpected",
                            real_vgpr_reads,
                            &container.inputs,
                            unpacked,
                            program,
                            &mapped_vgprs,
                            None,
                            Some((&bary_i, &bary_j)),
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM fragment barycentric VGPR layout unexpected",
                        ));
                    }
                    // RDNA2 SPI_PS_INPUT_ADDR places Position(0..=3) (and then
                    // FrontFace) immediately after the 2-VGPR PerspectiveCenter
                    // barycentric pair (v0, v1). Even when no `v_interp_p1`/`p2`
                    // barycentrics are present, `SPI_PS_INPUT_ENA` still reserves
                    // `(v0, v1)` for `PERSP_CENTER`, placing system values at
                    // `v2..` when `(v0, v1)` are unread and any slot in
                    // `2..(2 + sv_slot_count)` is read.
                    //
                    // Derive effective `pos_mask` before `sv_slot_count`: prefer
                    // `read_write_mask` when non-zero (and keep it authoritative
                    // whenever `SV_IsFrontFace` is present so `FrontFace` lands
                    // at the exact next VGPR); when `SV_IsFrontFace` is absent
                    // and a read lands beyond `read_write_mask` within
                    // `el.mask & 0xF`, expand to `el.mask & 0xF`.
                    let base_pos_mask = sv_position.map_or(0u8, |el| {
                        if el.read_write_mask != 0 {
                            el.read_write_mask & 0xF
                        } else {
                            el.mask & 0xF
                        }
                    });
                    let full_pos_mask = sv_position.map_or(0u8, |el| el.mask & 0xF);
                    let assume_base_2 = !mapped_vgprs.is_empty()
                        || (!real_vgpr_reads.contains(&0) && !real_vgpr_reads.contains(&1));
                    let base_slot_base = if assume_base_2 { 2u8 } else { 0u8 };
                    let base_pos_slots = base_pos_mask.count_ones() as u8;
                    let full_pos_slots = full_pos_mask.count_ones() as u8;
                    let pos_mask = if sv_front_face.is_none()
                        && full_pos_slots > base_pos_slots
                        && (base_slot_base.saturating_add(base_pos_slots)
                            ..base_slot_base.saturating_add(full_pos_slots))
                            .any(|r| real_vgpr_reads.contains(&r))
                    {
                        full_pos_mask
                    } else {
                        base_pos_mask
                    };
                    let sv_slot_count =
                        pos_mask.count_ones() as u8 + u8::from(sv_front_face.is_some());
                    let mut next_vgpr = if mapped_vgprs.is_empty() {
                        if !real_vgpr_reads.contains(&0)
                            && !real_vgpr_reads.contains(&1)
                            && (2u8..2u8.saturating_add(sv_slot_count))
                                .any(|r| real_vgpr_reads.contains(&r))
                        {
                            2u8
                        } else {
                            0u8
                        }
                    } else {
                        2u8
                    };
                    if sv_position.is_some() {
                        for ch in 0u8..4 {
                            if (pos_mask & (1 << ch)) != 0 {
                                mapped_vgprs.insert(next_vgpr, Input::Position(ch));
                                next_vgpr += 1;
                            }
                        }
                    }
                    if sv_front_face.is_some() {
                        mapped_vgprs.insert(next_vgpr, Input::FrontFace);
                    }
                }
            }

            let hw_vgprs: u32 = layout.as_ref().map_or_else(
                || {
                    mapped_vgprs
                        .keys()
                        .copied()
                        .max()
                        .map_or(0, |max_r| u32::from(max_r) + 1)
                },
                |layout| layout.vgprs,
            );
            hardware_vgprs = Some(hw_vgprs);
            let proven_scratch =
                compute_proven_scratch_vgprs(program, real_vgpr_reads, &mapped_vgprs, hw_vgprs);

            let mut emitted_vgprs = HashSet::new();
            for &reg in real_vgpr_reads {
                if let Some(&input) = mapped_vgprs.get(&reg) {
                    if emitted_vgprs.insert(reg)
                        && let Some(val) = find_input(Reg::V(reg))
                    {
                        io_inputs.push((val, input));
                    }
                    continue;
                }
                if proven_scratch.contains(&reg) {
                    continue;
                }
                maybe_emit_fssm_vgpr_diag(
                    stage,
                    "fragment_vgpr_unmapped",
                    real_vgpr_reads,
                    &container.inputs,
                    unpacked,
                    program,
                    &mapped_vgprs,
                    Some(&proven_scratch),
                    Some((&bary_i, &bary_j)),
                );
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM fragment VGPR input mapping unavailable",
                ));
            }
            // Ensure resolved entry barycentric registers are always emitted in
            // `io_inputs` even when `real_vgpr_reads` did not directly list them
            // (e.g. reached solely via copies or single-origin phis). A computed
            // operand can hold a part of any loaded pair, so then emit them all.
            let computed_from: BTreeSet<u8> = mapped_vgprs
                .iter()
                .filter(|(_, input)| computed_bary && matches!(input, Input::Barycentric { .. }))
                .map(|(&reg, _)| reg)
                .collect();
            for &reg in bary_i.iter().chain(&bary_j).chain(&computed_from) {
                if emitted_vgprs.insert(reg)
                    && let Some(&input) = mapped_vgprs.get(&reg)
                    && let Some(val) = find_input(Reg::V(reg))
                {
                    io_inputs.push((val, input));
                }
            }
        }
        ShaderStage::Mesh => {
            // Hardware supplies only v5 (MeshGroup) and s3 (MergedWaveInfo).
            // Leave all other entry VGPRs (v0..v4, v6..) unmapped so `gfx10-spv`
            // lowers uninitialized scratch/phi VGPRs identically to `Compute`
            // (or fails closed downstream).
            if real_vgpr_reads.contains(&5)
                && let Some(val) = find_input(Reg::V(5))
            {
                io_inputs.push((val, Input::MeshGroup));
            }
            if real_sgpr_reads.contains(&3)
                && let Some(val) = find_input(Reg::S(3))
            {
                io_inputs.push((val, Input::MergedWaveInfo));
            }
        }
        ShaderStage::Compute => {
            let meta = compute_meta.expect("compute metadata validated");
            let mut vgpr_map: HashMap<u8, Input> = HashMap::new();
            vgpr_map.insert(0, Input::ThreadIdInGroup(0));
            if meta.tidig_comp_cnt >= 1 {
                vgpr_map.insert(1, Input::ThreadIdInGroup(1));
            }
            if meta.tidig_comp_cnt >= 2 {
                vgpr_map.insert(2, Input::ThreadIdInGroup(2));
            }
            // Hardware supplies only v0..=v(tidig_comp_cnt). Higher entry VGPRs
            // appear for uninitialized scratch/temp registers (v_movrel* windows
            // or branch/loop phis merging entry with written values); leave them
            // unmapped so `gfx10-spv` lowers them as OpUndef/0u or fails closed.
            for &reg in real_vgpr_reads {
                if let Some(&input) = vgpr_map.get(&reg)
                    && let Some(val) = find_input(Reg::V(reg))
                {
                    io_inputs.push((val, input));
                }
            }
            for (sgpr_opt, input) in [
                (meta.tgid_x_sgpr, Input::GroupId(0)),
                (meta.tgid_y_sgpr, Input::GroupId(1)),
                (meta.tgid_z_sgpr, Input::GroupId(2)),
            ] {
                if let Some(sgpr) = sgpr_opt
                    && real_sgpr_reads.contains(&sgpr)
                    && let Some(val) = find_input(Reg::S(sgpr))
                {
                    io_inputs.push((val, input));
                }
            }
        }
        _ => {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM stage requires unavailable metadata",
            ));
        }
    }

    Ok((io_inputs, hardware_vgprs))
}
