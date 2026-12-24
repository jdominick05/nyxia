use super::*;

pub(super) fn validate_stage_exports(
    program: &ir::Program,
    stage: ShaderStage,
    unpacked: &UnpackedFssm,
    osg_summary: &str,
) -> Result<(), ShaderBridgeError> {
    for block in &program.blocks {
        for inst in &block.insts {
            if inst.name() != "exp" {
                continue;
            }
            if let Fields::Exp { target, .. } = inst.fields {
                let valid = match stage {
                    // Under `ParamWidths::default()`, `gfx10-spv` accepts `pos0` (12)
                    // and `param0..31` (32..=63); reject `null` (9) and aux `pos1..3` (13..=15)
                    // here rather than leaking an opaque emitter error.
                    ShaderStage::Vertex => target == 12 || (32..=63).contains(&target),
                    ShaderStage::Mesh => {
                        target == 12 || target == 20 || (32..=63).contains(&target)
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
                // non-swap, non-indexed VALU writes when the register is not
                // also read as a source operand (matching `collect_real_source_reads`).
                let is_inactive_lane_dst_old_val = !matches!(
                    name,
                    "v_swap_b32"
                        | "v_movreld_b32"
                        | "v_movrelsd_b32"
                        | "v_movrelsd_2_b32"
                        | "v_swaprel_b32"
                ) && match &inst.fields {
                    Fields::Valu(v) => {
                        let in_dst = matches!(
                            v.dst,
                            Some(Operand::Vector { reg: d, dwords })
                                if rreg == Reg::V(entry_r)
                                    && entry_r >= d
                                    && entry_r < d.saturating_add(dwords)
                        );
                        let in_src = v.src.iter().any(|op| {
                            matches!(
                                *op,
                                Operand::Vector { reg: s, dwords }
                                    if entry_r >= s && entry_r < s.saturating_add(dwords)
                            )
                        });
                        in_dst && !in_src
                    }
                    _ => false,
                };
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
            let mut bary_i = BTreeSet::new();
            let mut bary_j = BTreeSet::new();
            for block in &program.blocks {
                for inst in &block.insts {
                    let name = inst.name();
                    match &inst.fields {
                        Fields::Vintrp {
                            src: Operand::Vector { reg, .. },
                            ..
                        } => match name {
                            "v_interp_p1_f32" => {
                                bary_i.insert(*reg);
                            }
                            "v_interp_p2_f32" => {
                                bary_j.insert(*reg);
                            }
                            _ => {}
                        },
                        Fields::Valu(v) => match name {
                            "v_interp_p1ll_f16" | "v_interp_p1lv_f16" => {
                                if let Some(Operand::Vector { reg, .. }) = v.src.get(1) {
                                    bary_i.insert(*reg);
                                }
                            }
                            "v_interp_p2_f16" => {
                                if let Some(Operand::Vector { reg, .. }) = v.src.get(1) {
                                    bary_j.insert(*reg);
                                }
                            }
                            _ => {}
                        },
                        _ => {}
                    }
                }
            }
            if bary_i.len() > 1 || bary_j.len() > 1 {
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM multiple barycentric pairs require SPI_PS_INPUT_ADDR",
                ));
            }
            // Stage 1 assumption: without decoded `SPI_PS_INPUT_ADDR` metadata from
            // `FSSM`, a single observed `(i, j)` barycentric register pair is assumed
            // to be `PerspectiveCenter`. Multi-pair shaders fail closed above.
            let mut mapped_vgprs: HashMap<u8, Input> = HashMap::new();
            if let Some(&i_reg) = bary_i.iter().next() {
                mapped_vgprs.insert(
                    i_reg,
                    Input::Barycentric {
                        kind: Barycentric::PerspectiveCenter,
                        index: 0,
                    },
                );
            }
            if let Some(&j_reg) = bary_j.iter().next() {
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
            if has_unmapped {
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
                    // `v2..` when `(v0, v1)` are unread and `v2` is read.
                    let mut next_vgpr = if mapped_vgprs.is_empty() {
                        if !real_vgpr_reads.contains(&0)
                            && !real_vgpr_reads.contains(&1)
                            && real_vgpr_reads.contains(&2)
                        {
                            2u8
                        } else {
                            0u8
                        }
                    } else {
                        2u8
                    };
                    if let Some(el) = sv_position {
                        // Prefer `read_write_mask` (components actually read in ISG1/ISGN)
                        // when non-zero; fall back to `mask` only when `read_write_mask == 0`
                        // so minimal synthetic signatures still work.
                        let pos_mask = if el.read_write_mask != 0 {
                            el.read_write_mask & 0xF
                        } else {
                            el.mask & 0xF
                        };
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

            let hw_vgprs: u32 = mapped_vgprs
                .keys()
                .copied()
                .max()
                .map_or(0, |max_r| u32::from(max_r) + 1);
            hardware_vgprs = Some(hw_vgprs);
            let proven_scratch =
                compute_proven_scratch_vgprs(program, real_vgpr_reads, &mapped_vgprs, hw_vgprs);

            for &reg in real_vgpr_reads {
                if let Some(&input) = mapped_vgprs.get(&reg) {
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
