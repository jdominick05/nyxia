use super::*;

/// Match `gfx10-spv`'s supported sampling opcodes (`Sample`, `Gather4`, `GetLod`),
/// returning `Some(is_compare)` where only the exact `_c` token sets `true`
/// (distinguishing `_cl` clamp from `_c` compare).
fn parse_inline_sampler_mimg(name: &str) -> Option<bool> {
    if name == "image_get_lod" {
        return Some(false);
    }
    let (is_gather, rest) = if let Some(rest) = name.strip_prefix("image_sample") {
        (false, rest)
    } else if let Some(rest) = name.strip_prefix("image_gather4") {
        (true, rest)
    } else {
        return None;
    };
    if !rest.is_empty() && !rest.starts_with('_') {
        return None;
    }
    let mut is_compare = false;
    for token in rest.split('_').filter(|t| !t.is_empty()) {
        match token {
            "c" => is_compare = true,
            "d" if !is_gather => {}
            "b" | "l" | "lz" | "cl" | "o" => {}
            _ => return None,
        }
    }
    Some(is_compare)
}

fn inline_scalar_const_u32(code: u8) -> Option<u32> {
    match code {
        128..=192 => Some(u32::from(code - 128)),
        193..=208 => Some((-i32::from(code - 192)) as u32),
        240 => Some(0x3F00_0000),
        241 => Some(0xBF00_0000),
        242 => Some(0x3F80_0000),
        243 => Some(0xBF80_0000),
        244 => Some(0x4000_0000),
        245 => Some(0xC000_0000),
        246 => Some(0x4080_0000),
        247 => Some(0xC080_0000),
        248 => Some(0x3E22_F983),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScalarConstVal {
    Top,
    Const(u32),
    /// Exact low 32 bits of an intra-shader PC-relative address inside `program.code`.
    PcRelLo(u32),
    /// High 32 bits of an `s_getpc_b64` address pair with zero carry/high bits.
    PcRelHi,
    Bottom,
}

impl ScalarConstVal {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x,
            (a, b) if a == b => a,
            _ => Self::Bottom,
        }
    }
}

pub(super) fn fold_s_bfm_b32(raw_width: u32, raw_shift: u32) -> u32 {
    let width = raw_width & 31;
    let shift = raw_shift & 31;
    (1u32.wrapping_shl(width).wrapping_sub(1)).wrapping_shl(shift)
}

pub(super) fn fold_s_bfe(val: u32, ctl: u32, signed: bool) -> u32 {
    let offset = ctl & 31;
    let width = (ctl >> 16) & 0x7F;
    if width == 0 {
        return 0;
    }
    let end = offset.saturating_add(width).min(32);
    let eff_width = end - offset;
    let top = val.wrapping_shl(32 - end);
    if signed {
        (top as i32).wrapping_shr(32 - eff_width) as u32
    } else {
        top.wrapping_shr(32 - eff_width)
    }
}

pub(super) fn fold_scalar_bitwise_u32(name: &str, a: u32, b: u32) -> Option<u32> {
    match name {
        "s_and_b32" | "s_and_b64" => Some(a & b),
        "s_or_b32" | "s_or_b64" => Some(a | b),
        "s_xor_b32" | "s_xor_b64" => Some(a ^ b),
        "s_andn2_b32" | "s_andn2_b64" => Some(a & !b),
        "s_orn2_b32" | "s_orn2_b64" => Some(a | !b),
        "s_nand_b32" | "s_nand_b64" => Some(!(a & b)),
        "s_nor_b32" | "s_nor_b64" => Some(!(a | b)),
        "s_xnor_b32" | "s_xnor_b64" => Some(!(a ^ b)),
        _ => None,
    }
}

pub(super) fn resolve_inline_static_samplers(
    program: &ir::Program,
    base_offset: u32,
) -> Result<(Vec<InlineStaticSampler>, Vec<StaticSamplerSite>), ShaderBridgeError> {
    // Quick exit when no eligible sampling instruction carries a 4-dword scalar sampler.
    let has_candidate = program.blocks.iter().any(|b| {
        b.insts.iter().any(|inst| {
            parse_inline_sampler_mimg(inst.name()).is_some()
                && matches!(
                    inst.fields,
                    Fields::Image {
                        sampler: Some(Operand::Scalar { dwords: 4, .. }),
                        ..
                    }
                )
        })
    });
    if !has_candidate {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut state: HashMap<Value, ScalarConstVal> = HashMap::new();
    let mut scc_zero: HashMap<Value, bool> = HashMap::new();
    for &(_, val) in &program.inputs {
        state.insert(val, ScalarConstVal::Bottom);
    }

    let read_val = |state: &HashMap<Value, ScalarConstVal>, v: Value| -> ScalarConstVal {
        state.get(&v).copied().unwrap_or(ScalarConstVal::Top)
    };
    let read_op_u32 =
        |state: &HashMap<Value, ScalarConstVal>, inst: &ir::Inst, op: Operand| -> ScalarConstVal {
            match op {
                Operand::Const(c) => inline_scalar_const_u32(c)
                    .map(ScalarConstVal::Const)
                    .unwrap_or(ScalarConstVal::Bottom),
                Operand::Literal(lit) => ScalarConstVal::Const(lit),
                Operand::Scalar {
                    code: gfx10::NULL, ..
                } => ScalarConstVal::Const(0),
                Operand::Scalar { code, dwords: 1 } => inst
                    .read(Reg::S(code))
                    .map(|v| read_val(state, v))
                    .unwrap_or(ScalarConstVal::Bottom),
                _ => ScalarConstVal::Bottom,
            }
        };
    let read_op_pair = |state: &HashMap<Value, ScalarConstVal>,
                        inst: &ir::Inst,
                        op: Operand|
     -> (ScalarConstVal, ScalarConstVal) {
        match op {
            Operand::Const(c @ 128..=192) => (
                ScalarConstVal::Const(u32::from(c - 128)),
                ScalarConstVal::Const(0),
            ),
            Operand::Const(c @ 193..=208) => {
                let val = -i64::from(c - 192);
                (
                    ScalarConstVal::Const(val as u32),
                    ScalarConstVal::Const((val >> 32) as u32),
                )
            }
            Operand::Literal(lit) => (ScalarConstVal::Const(lit), ScalarConstVal::Const(0)),
            Operand::Scalar {
                code: gfx10::NULL, ..
            } => (ScalarConstVal::Const(0), ScalarConstVal::Const(0)),
            Operand::Scalar { code, dwords: 2 } => {
                let lo = inst
                    .read(Reg::S(code))
                    .map(|v| read_val(state, v))
                    .unwrap_or(ScalarConstVal::Bottom);
                let hi = code
                    .checked_add(1)
                    .and_then(|c| inst.read(Reg::S(c)))
                    .map(|v| read_val(state, v))
                    .unwrap_or(ScalarConstVal::Bottom);
                (lo, hi)
            }
            _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
        }
    };
    let update = |state: &mut HashMap<Value, ScalarConstVal>, v: Value, next: ScalarConstVal| {
        let cur = state.get(&v).copied().unwrap_or(ScalarConstVal::Top);
        if cur != next {
            state.insert(v, next);
            true
        } else {
            false
        }
    };
    let update_pair = |state: &mut HashMap<Value, ScalarConstVal>,
                       inst: &ir::Inst,
                       lo_next: ScalarConstVal,
                       hi_next: ScalarConstVal| {
        let s_writes: Vec<Value> = inst
            .writes
            .iter()
            .filter_map(|&(r, v)| matches!(r, Reg::S(_)).then_some(v))
            .collect();
        if s_writes.len() != 2 {
            let mut dirty = false;
            for v in s_writes {
                dirty |= update(state, v, ScalarConstVal::Bottom);
            }
            return dirty;
        }
        let mut dirty = update(state, s_writes[0], lo_next);
        dirty |= update(state, s_writes[1], hi_next);
        dirty
    };
    let invalidate_scc = |inst: &ir::Inst, scc_zero: &mut HashMap<Value, bool>| {
        let mut dirty = false;
        for &(reg, val) in &inst.writes {
            if reg == Reg::Scc && scc_zero.remove(&val).is_some() {
                dirty = true;
            }
        }
        dirty
    };

    const MAX_CONST_ITERS: usize = 64;
    let mut converged = false;
    for _ in 0..MAX_CONST_ITERS {
        let mut changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::S(_)) {
                    continue;
                }
                let mut merged = ScalarConstVal::Top;
                for &arg in &phi.args {
                    merged = merged.meet(read_val(&state, arg));
                    if merged == ScalarConstVal::Bottom {
                        break;
                    }
                }
                changed |= update(&mut state, phi.value, merged);
            }
            for inst in &block.insts {
                let name = inst.name();
                match name {
                    "s_mov_b32" => {
                        let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        else {
                            continue;
                        };
                        let next = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 1 => {
                                read_op_u32(&state, inst, src[0])
                            }
                            _ => ScalarConstVal::Bottom,
                        };
                        changed |= update(&mut state, *dst_val, next);
                    }
                    "s_movk_i32" => {
                        let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        else {
                            continue;
                        };
                        let next = match &inst.fields {
                            Fields::Sop { imm: Some(imm), .. } => {
                                ScalarConstVal::Const(i32::from(*imm as i16) as u32)
                            }
                            _ => ScalarConstVal::Bottom,
                        };
                        changed |= update(&mut state, *dst_val, next);
                    }
                    "s_addk_i32" | "s_mulk_i32" => {
                        if let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        {
                            let next = match &inst.fields {
                                Fields::Sop {
                                    dst: Some(dst),
                                    imm: Some(imm),
                                    ..
                                } => {
                                    let imm_i32 = i32::from(*imm as i16);
                                    match (name, read_op_u32(&state, inst, *dst)) {
                                        (_, ScalarConstVal::Top) => ScalarConstVal::Top,
                                        ("s_addk_i32", ScalarConstVal::Const(x)) => {
                                            ScalarConstVal::Const(x.wrapping_add(imm_i32 as u32))
                                        }
                                        ("s_mulk_i32", ScalarConstVal::Const(x)) => {
                                            ScalarConstVal::Const(x.wrapping_mul(imm_i32 as u32))
                                        }
                                        ("s_addk_i32", ScalarConstVal::PcRelLo(base)) => {
                                            i64::from(base)
                                                .checked_add(i64::from(imm_i32))
                                                .and_then(|v| u32::try_from(v).ok())
                                                .map_or(
                                                    ScalarConstVal::Bottom,
                                                    ScalarConstVal::PcRelLo,
                                                )
                                        }
                                        _ => ScalarConstVal::Bottom,
                                    }
                                }
                                _ => ScalarConstVal::Bottom,
                            };
                            changed |= update(&mut state, *dst_val, next);
                        }
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_not_b32" => {
                        if let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        {
                            let next = match &inst.fields {
                                Fields::Sop { src, .. } if src.len() == 1 => {
                                    match read_op_u32(&state, inst, src[0]) {
                                        ScalarConstVal::Top => ScalarConstVal::Top,
                                        ScalarConstVal::Const(x) => ScalarConstVal::Const(!x),
                                        _ => ScalarConstVal::Bottom,
                                    }
                                }
                                _ => ScalarConstVal::Bottom,
                            };
                            changed |= update(&mut state, *dst_val, next);
                        }
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_brev_b32" | "s_abs_i32" | "s_bcnt1_i32_b32" | "s_ff1_i32_b32"
                    | "s_flbit_i32_b32" => {
                        if let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        {
                            let next = match &inst.fields {
                                Fields::Sop { src, .. } if src.len() == 1 => {
                                    match read_op_u32(&state, inst, src[0]) {
                                        ScalarConstVal::Top => ScalarConstVal::Top,
                                        ScalarConstVal::Const(x) => {
                                            let res = match name {
                                                "s_brev_b32" => x.reverse_bits(),
                                                "s_abs_i32" => (x as i32).wrapping_abs() as u32,
                                                "s_bcnt1_i32_b32" => x.count_ones(),
                                                "s_ff1_i32_b32" => {
                                                    if x == 0 {
                                                        u32::MAX
                                                    } else {
                                                        x.trailing_zeros()
                                                    }
                                                }
                                                _ => {
                                                    if x == 0 {
                                                        u32::MAX
                                                    } else {
                                                        x.leading_zeros()
                                                    }
                                                }
                                            };
                                            ScalarConstVal::Const(res)
                                        }
                                        _ => ScalarConstVal::Bottom,
                                    }
                                }
                                _ => ScalarConstVal::Bottom,
                            };
                            changed |= update(&mut state, *dst_val, next);
                        }
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_bitset0_b32" | "s_bitset1_b32" => {
                        if let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        {
                            let next = match &inst.fields {
                                Fields::Sop {
                                    dst: Some(dst),
                                    src,
                                    ..
                                } if src.len() == 1 => {
                                    let old = read_op_u32(&state, inst, *dst);
                                    let bit = read_op_u32(&state, inst, src[0]);
                                    match (old, bit) {
                                        (ScalarConstVal::Top, _) | (_, ScalarConstVal::Top) => {
                                            ScalarConstVal::Top
                                        }
                                        (ScalarConstVal::Const(x), ScalarConstVal::Const(b)) => {
                                            let mask = 1u32 << (b & 31);
                                            let res = if name == "s_bitset1_b32" {
                                                x | mask
                                            } else {
                                                x & !mask
                                            };
                                            ScalarConstVal::Const(res)
                                        }
                                        _ => ScalarConstVal::Bottom,
                                    }
                                }
                                _ => ScalarConstVal::Bottom,
                            };
                            changed |= update(&mut state, *dst_val, next);
                        }
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_mov_b64" => {
                        let (lo_next, hi_next) = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 1 => {
                                read_op_pair(&state, inst, src[0])
                            }
                            _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                        };
                        changed |= update_pair(&mut state, inst, lo_next, hi_next);
                    }
                    "s_not_b64" => {
                        let (lo_next, hi_next) = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 1 => {
                                let (lo, hi) = read_op_pair(&state, inst, src[0]);
                                let inv = |v| match v {
                                    ScalarConstVal::Top => ScalarConstVal::Top,
                                    ScalarConstVal::Const(x) => ScalarConstVal::Const(!x),
                                    _ => ScalarConstVal::Bottom,
                                };
                                (inv(lo), inv(hi))
                            }
                            _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                        };
                        changed |= update_pair(&mut state, inst, lo_next, hi_next);
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_brev_b64" => {
                        let (lo_next, hi_next) = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 1 => {
                                let (lo, hi) = read_op_pair(&state, inst, src[0]);
                                let rev = |v| match v {
                                    ScalarConstVal::Top => ScalarConstVal::Top,
                                    ScalarConstVal::Const(x) => {
                                        ScalarConstVal::Const(x.reverse_bits())
                                    }
                                    _ => ScalarConstVal::Bottom,
                                };
                                (rev(hi), rev(lo))
                            }
                            _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                        };
                        changed |= update_pair(&mut state, inst, lo_next, hi_next);
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_bcnt1_i32_b64" | "s_ff1_i32_b64" | "s_flbit_i32_b64" | "s_flbit_i32_i64" => {
                        if let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        {
                            let next = match &inst.fields {
                                Fields::Sop { src, .. } if src.len() == 1 => {
                                    let (lo, hi) = read_op_pair(&state, inst, src[0]);
                                    match (lo, hi) {
                                        (ScalarConstVal::Const(l), ScalarConstVal::Const(h)) => {
                                            let v = (u64::from(h) << 32) | u64::from(l);
                                            let res = match name {
                                                "s_bcnt1_i32_b64" => v.count_ones(),
                                                "s_ff1_i32_b64" => {
                                                    if v == 0 {
                                                        u32::MAX
                                                    } else {
                                                        v.trailing_zeros()
                                                    }
                                                }
                                                "s_flbit_i32_b64" => {
                                                    if v == 0 {
                                                        u32::MAX
                                                    } else {
                                                        v.leading_zeros()
                                                    }
                                                }
                                                _ => {
                                                    let flipped =
                                                        if (v as i64) < 0 { !v } else { v };
                                                    if flipped == 0 {
                                                        u32::MAX
                                                    } else {
                                                        flipped.leading_zeros()
                                                    }
                                                }
                                            };
                                            ScalarConstVal::Const(res)
                                        }
                                        (ScalarConstVal::Top, ScalarConstVal::Top)
                                        | (ScalarConstVal::Top, ScalarConstVal::Const(_))
                                        | (ScalarConstVal::Const(_), ScalarConstVal::Top) => {
                                            ScalarConstVal::Top
                                        }
                                        _ => ScalarConstVal::Bottom,
                                    }
                                }
                                _ => ScalarConstVal::Bottom,
                            };
                            changed |= update(&mut state, *dst_val, next);
                        }
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64"
                    | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" => {
                        let (lo_next, hi_next) = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 2 => {
                                let (a_lo, a_hi) = read_op_pair(&state, inst, src[0]);
                                let (b_lo, b_hi) = read_op_pair(&state, inst, src[1]);
                                let lane = |a, b| match (a, b) {
                                    (ScalarConstVal::Top, _) | (_, ScalarConstVal::Top) => {
                                        ScalarConstVal::Top
                                    }
                                    (ScalarConstVal::Const(x), ScalarConstVal::Const(y)) => {
                                        fold_scalar_bitwise_u32(name, x, y)
                                            .map_or(ScalarConstVal::Bottom, ScalarConstVal::Const)
                                    }
                                    _ => ScalarConstVal::Bottom,
                                };
                                (lane(a_lo, b_lo), lane(a_hi, b_hi))
                            }
                            _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                        };
                        changed |= update_pair(&mut state, inst, lo_next, hi_next);
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                        let (lo_next, hi_next) = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 2 => {
                                let (lo, hi) = read_op_pair(&state, inst, src[0]);
                                let sh = read_op_u32(&state, inst, src[1]);
                                match (lo, hi, sh) {
                                    (ScalarConstVal::Top, _, _)
                                    | (_, ScalarConstVal::Top, _)
                                    | (_, _, ScalarConstVal::Top) => {
                                        (ScalarConstVal::Top, ScalarConstVal::Top)
                                    }
                                    (
                                        ScalarConstVal::Const(l),
                                        ScalarConstVal::Const(h),
                                        ScalarConstVal::Const(b),
                                    ) => {
                                        let val = (u64::from(h) << 32) | u64::from(l);
                                        let amt = b & 63;
                                        let res = match name {
                                            "s_lshl_b64" => val.wrapping_shl(amt),
                                            "s_lshr_b64" => val.wrapping_shr(amt),
                                            _ => ((val as i64).wrapping_shr(amt)) as u64,
                                        };
                                        (
                                            ScalarConstVal::Const(res as u32),
                                            ScalarConstVal::Const((res >> 32) as u32),
                                        )
                                    }
                                    _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                                }
                            }
                            _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                        };
                        changed |= update_pair(&mut state, inst, lo_next, hi_next);
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_bitset0_b64" | "s_bitset1_b64" => {
                        let (lo_next, hi_next) = match &inst.fields {
                            Fields::Sop {
                                dst: Some(dst),
                                src,
                                ..
                            } if src.len() == 1 => {
                                let (lo_old, hi_old) = read_op_pair(&state, inst, *dst);
                                let bit = read_op_u32(&state, inst, src[0]);
                                let apply = |old, b: u32| match old {
                                    ScalarConstVal::Top => ScalarConstVal::Top,
                                    ScalarConstVal::Const(x) => {
                                        let mask = 1u32 << b;
                                        let res = if name == "s_bitset1_b64" {
                                            x | mask
                                        } else {
                                            x & !mask
                                        };
                                        ScalarConstVal::Const(res)
                                    }
                                    _ => ScalarConstVal::Bottom,
                                };
                                match bit {
                                    ScalarConstVal::Top => {
                                        (ScalarConstVal::Top, ScalarConstVal::Top)
                                    }
                                    ScalarConstVal::Const(b) => {
                                        let b = b & 63;
                                        if b < 32 {
                                            (apply(lo_old, b), hi_old)
                                        } else {
                                            (lo_old, apply(hi_old, b - 32))
                                        }
                                    }
                                    _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                                }
                            }
                            _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                        };
                        changed |= update_pair(&mut state, inst, lo_next, hi_next);
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" | "s_lshl1_add_u32"
                    | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" | "s_andn2_b32"
                    | "s_orn2_b32" | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" | "s_bfm_b32"
                    | "s_bfe_u32" | "s_bfe_i32" | "s_pack_ll_b32_b16" | "s_pack_lh_b32_b16"
                    | "s_pack_hh_b32_b16" | "s_mul_i32" | "s_mul_hi_u32" | "s_mul_hi_i32"
                    | "s_cselect_b32" => {
                        if let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        {
                            let next = match &inst.fields {
                                Fields::Sop { src, .. } if src.len() == 2 => {
                                    let a = read_op_u32(&state, inst, src[0]);
                                    let b = read_op_u32(&state, inst, src[1]);
                                    match (a, b) {
                                        (ScalarConstVal::Top, _) | (_, ScalarConstVal::Top) => {
                                            ScalarConstVal::Top
                                        }
                                        (ScalarConstVal::Const(x), ScalarConstVal::Const(y)) => {
                                            let res = match name {
                                                "s_lshl_b32" => Some(x.wrapping_shl(y & 31)),
                                                "s_lshr_b32" => Some(x.wrapping_shr(y & 31)),
                                                "s_ashr_i32" => {
                                                    Some(((x as i32).wrapping_shr(y & 31)) as u32)
                                                }
                                                "s_lshl1_add_u32" => {
                                                    Some(x.wrapping_shl(1).wrapping_add(y))
                                                }
                                                "s_lshl2_add_u32" => {
                                                    Some(x.wrapping_shl(2).wrapping_add(y))
                                                }
                                                "s_lshl3_add_u32" => {
                                                    Some(x.wrapping_shl(3).wrapping_add(y))
                                                }
                                                "s_lshl4_add_u32" => {
                                                    Some(x.wrapping_shl(4).wrapping_add(y))
                                                }
                                                "s_bfm_b32" => Some(fold_s_bfm_b32(x, y)),
                                                "s_bfe_u32" => Some(fold_s_bfe(x, y, false)),
                                                "s_bfe_i32" => Some(fold_s_bfe(x, y, true)),
                                                "s_pack_ll_b32_b16" => {
                                                    Some((x & 0xFFFF) | ((y & 0xFFFF) << 16))
                                                }
                                                "s_pack_lh_b32_b16" => {
                                                    Some((x & 0xFFFF) | (y & 0xFFFF_0000))
                                                }
                                                "s_pack_hh_b32_b16" => {
                                                    Some((x >> 16) | (y & 0xFFFF_0000))
                                                }
                                                "s_mul_i32" => Some(x.wrapping_mul(y)),
                                                "s_mul_hi_u32" => Some(
                                                    ((u64::from(x) * u64::from(y)) >> 32) as u32,
                                                ),
                                                "s_mul_hi_i32" => Some(
                                                    ((i64::from(x as i32)
                                                        .wrapping_mul(i64::from(y as i32)))
                                                        >> 32)
                                                        as u32,
                                                ),
                                                "s_cselect_b32" => (x == y).then_some(x),
                                                _ => fold_scalar_bitwise_u32(name, x, y),
                                            };
                                            res.map_or(
                                                ScalarConstVal::Bottom,
                                                ScalarConstVal::Const,
                                            )
                                        }
                                        _ => ScalarConstVal::Bottom,
                                    }
                                }
                                _ => ScalarConstVal::Bottom,
                            };
                            changed |= update(&mut state, *dst_val, next);
                        }
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_getpc_b64" => {
                        let s_writes: Vec<Value> = inst
                            .writes
                            .iter()
                            .filter_map(|&(r, v)| matches!(r, Reg::S(_)).then_some(v))
                            .collect();
                        if s_writes.len() == 2 {
                            let (lo, hi) = inst
                                .machine
                                .offset
                                .checked_add(4)
                                .and_then(|pc4| u32::try_from(pc4).ok())
                                .map_or((ScalarConstVal::Bottom, ScalarConstVal::Bottom), |pc4| {
                                    (ScalarConstVal::PcRelLo(pc4), ScalarConstVal::PcRelHi)
                                });
                            changed |= update(&mut state, s_writes[0], lo);
                            changed |= update(&mut state, s_writes[1], hi);
                        }
                    }
                    "s_add_u32" | "s_add_i32" | "s_sub_u32" | "s_sub_i32" | "s_or_b32"
                    | "s_and_b32" | "s_xor_b32" => {
                        let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        else {
                            continue;
                        };
                        let scc_write = inst
                            .writes
                            .iter()
                            .find(|&&(r, _)| r == Reg::Scc)
                            .map(|&(_, v)| v);
                        let (next, zero_carry) = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 2 => {
                                let a = read_op_u32(&state, inst, src[0]);
                                let b = read_op_u32(&state, inst, src[1]);
                                match (name, a, b) {
                                    (_, ScalarConstVal::Top, _) | (_, _, ScalarConstVal::Top) => {
                                        (ScalarConstVal::Top, None)
                                    }
                                    (
                                        "s_add_u32",
                                        ScalarConstVal::Const(x),
                                        ScalarConstVal::Const(y),
                                    ) => {
                                        let (sum, carry) = x.overflowing_add(y);
                                        (ScalarConstVal::Const(sum), Some(!carry))
                                    }
                                    (
                                        "s_add_i32",
                                        ScalarConstVal::Const(x),
                                        ScalarConstVal::Const(y),
                                    ) => {
                                        // GFX10 `s_add_i32` sets SCC on signed overflow, not unsigned carry.
                                        (ScalarConstVal::Const(x.wrapping_add(y)), None)
                                    }
                                    (
                                        "s_sub_u32",
                                        ScalarConstVal::Const(x),
                                        ScalarConstVal::Const(y),
                                    ) => {
                                        let (diff, borrow) = x.overflowing_sub(y);
                                        (ScalarConstVal::Const(diff), Some(!borrow))
                                    }
                                    (
                                        "s_sub_i32",
                                        ScalarConstVal::Const(x),
                                        ScalarConstVal::Const(y),
                                    ) => {
                                        // GFX10 `s_sub_i32` sets SCC on signed overflow, not unsigned borrow.
                                        (ScalarConstVal::Const(x.wrapping_sub(y)), None)
                                    }
                                    (
                                        "s_or_b32",
                                        ScalarConstVal::Const(x),
                                        ScalarConstVal::Const(y),
                                    ) => (ScalarConstVal::Const(x | y), None),
                                    (
                                        "s_and_b32",
                                        ScalarConstVal::Const(x),
                                        ScalarConstVal::Const(y),
                                    ) => (ScalarConstVal::Const(x & y), None),
                                    (
                                        "s_xor_b32",
                                        ScalarConstVal::Const(x),
                                        ScalarConstVal::Const(y),
                                    ) => (ScalarConstVal::Const(x ^ y), None),
                                    (
                                        "s_add_u32",
                                        ScalarConstVal::PcRelLo(base),
                                        ScalarConstVal::Const(delta),
                                    )
                                    | (
                                        "s_add_u32",
                                        ScalarConstVal::Const(delta),
                                        ScalarConstVal::PcRelLo(base),
                                    ) => match base.checked_add(delta) {
                                        Some(sum) => (ScalarConstVal::PcRelLo(sum), Some(true)),
                                        None => (ScalarConstVal::Bottom, None),
                                    },
                                    (
                                        "s_add_i32",
                                        ScalarConstVal::PcRelLo(base),
                                        ScalarConstVal::Const(delta),
                                    )
                                    | (
                                        "s_add_i32",
                                        ScalarConstVal::Const(delta),
                                        ScalarConstVal::PcRelLo(base),
                                    ) => match base.checked_add(delta) {
                                        Some(sum) => (ScalarConstVal::PcRelLo(sum), None),
                                        None => (ScalarConstVal::Bottom, None),
                                    },
                                    (
                                        "s_sub_u32",
                                        ScalarConstVal::PcRelLo(base),
                                        ScalarConstVal::Const(delta),
                                    ) => match base.checked_sub(delta) {
                                        Some(diff) => (ScalarConstVal::PcRelLo(diff), Some(true)),
                                        None => (ScalarConstVal::Bottom, None),
                                    },
                                    (
                                        "s_sub_i32",
                                        ScalarConstVal::PcRelLo(base),
                                        ScalarConstVal::Const(delta),
                                    ) => match base.checked_sub(delta) {
                                        Some(diff) => (ScalarConstVal::PcRelLo(diff), None),
                                        None => (ScalarConstVal::Bottom, None),
                                    },
                                    _ => (ScalarConstVal::Bottom, None),
                                }
                            }
                            _ => (ScalarConstVal::Bottom, None),
                        };
                        changed |= update(&mut state, *dst_val, next);
                        if let Some(scc_v) = scc_write {
                            match zero_carry {
                                Some(is_zero) => {
                                    if scc_zero.get(&scc_v).copied() != Some(is_zero) {
                                        scc_zero.insert(scc_v, is_zero);
                                        changed = true;
                                    }
                                }
                                None => {
                                    if scc_zero.remove(&scc_v).is_some() {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    "s_addc_u32" | "s_subb_u32" => {
                        let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        else {
                            continue;
                        };
                        let carry_is_zero = inst
                            .read(Reg::Scc)
                            .and_then(|v| scc_zero.get(&v).copied())
                            .unwrap_or(false);
                        let next = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 2 && carry_is_zero => {
                                let a = read_op_u32(&state, inst, src[0]);
                                let b = read_op_u32(&state, inst, src[1]);
                                match (name, a, b) {
                                    (
                                        "s_addc_u32",
                                        ScalarConstVal::PcRelHi,
                                        ScalarConstVal::Const(0),
                                    )
                                    | (
                                        "s_addc_u32",
                                        ScalarConstVal::Const(0),
                                        ScalarConstVal::PcRelHi,
                                    )
                                    | (
                                        "s_subb_u32",
                                        ScalarConstVal::PcRelHi,
                                        ScalarConstVal::Const(0),
                                    ) => ScalarConstVal::PcRelHi,
                                    (_, ScalarConstVal::Top, _) | (_, _, ScalarConstVal::Top) => {
                                        ScalarConstVal::Top
                                    }
                                    _ => ScalarConstVal::Bottom,
                                }
                            }
                            _ => ScalarConstVal::Bottom,
                        };
                        changed |= update(&mut state, *dst_val, next);
                    }
                    "s_load_dword" | "s_load_dwordx2" | "s_load_dwordx4" => {
                        let dwords = match name {
                            "s_load_dword" => 1usize,
                            "s_load_dwordx2" => 2usize,
                            _ => 4usize,
                        };
                        let s_writes: Vec<Value> = inst
                            .writes
                            .iter()
                            .filter_map(|&(r, v)| matches!(r, Reg::S(_)).then_some(v))
                            .collect();
                        let loaded = (|| -> Option<Vec<u32>> {
                            if s_writes.len() != dwords {
                                return None;
                            }
                            let Fields::Smem {
                                base:
                                    Operand::Scalar {
                                        code: base_code,
                                        dwords: 2,
                                    },
                                offset,
                                soffset,
                                ..
                            } = inst.fields
                            else {
                                return None;
                            };
                            let lo_val = read_val(&state, inst.read(Reg::S(base_code))?);
                            let hi_val =
                                read_val(&state, inst.read(Reg::S(base_code.checked_add(1)?))?);
                            let (ScalarConstVal::PcRelLo(base_addr), ScalarConstVal::PcRelHi) =
                                (lo_val, hi_val)
                            else {
                                return None;
                            };
                            let soff = match read_op_u32(&state, inst, soffset) {
                                ScalarConstVal::Const(v) => v,
                                _ => return None,
                            };
                            let addr_i64 =
                                i64::from(base_addr) + i64::from(soff) + i64::from(offset);
                            if addr_i64 < 0 {
                                return None;
                            }
                            let addr = usize::try_from(addr_i64).ok()?;
                            let byte_len = dwords.checked_mul(4)?;
                            let end = addr.checked_add(byte_len)?;
                            if addr % 4 != 0 || end > program.code.len() {
                                return None;
                            }
                            // Only fold verified non-code `.rodata` bytes after/outside decoded code.
                            if program
                                .code_intervals
                                .iter()
                                .any(|&(cs, ce)| addr < ce && cs < end)
                            {
                                return None;
                            }
                            let mut words = Vec::with_capacity(dwords);
                            for i in 0..dwords {
                                let off = addr + i * 4;
                                words.push(u32::from_le_bytes([
                                    program.code[off],
                                    program.code[off + 1],
                                    program.code[off + 2],
                                    program.code[off + 3],
                                ]));
                            }
                            Some(words)
                        })();
                        match loaded {
                            Some(words) => {
                                for (v, w) in s_writes.into_iter().zip(words) {
                                    changed |= update(&mut state, v, ScalarConstVal::Const(w));
                                }
                            }
                            None => {
                                for v in s_writes {
                                    changed |= update(&mut state, v, ScalarConstVal::Bottom);
                                }
                            }
                        }
                    }
                    _ => {
                        for &(reg, val) in &inst.writes {
                            if matches!(reg, Reg::S(_)) {
                                changed |= update(&mut state, val, ScalarConstVal::Bottom);
                            } else if reg == Reg::Scc {
                                scc_zero.remove(&val);
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        // Fail closed when the bounded fixpoint loop did not converge so no
        // non-monotone transfer can leave a stale `Const` or `PcRelHi`.
        return Ok((Vec::new(), Vec::new()));
    }

    let mut dedup: HashMap<InlineStaticSampler, u32> = HashMap::new();
    let mut inline_samplers: Vec<InlineStaticSampler> = Vec::new();
    let mut sites: Vec<StaticSamplerSite> = Vec::new();

    for (block_idx, block) in program.blocks.iter().enumerate() {
        for (inst_idx, inst) in block.insts.iter().enumerate() {
            let Some(is_compare) = parse_inline_sampler_mimg(inst.name()) else {
                continue;
            };
            let Fields::Image {
                sampler: Some(Operand::Scalar { code, dwords: 4 }),
                ..
            } = inst.fields
            else {
                continue;
            };
            let mut words = [0u32; 4];
            let mut all_const = true;
            for (i, word_slot) in words.iter_mut().enumerate() {
                let Some(reg_code) = code.checked_add(i as u8) else {
                    all_const = false;
                    break;
                };
                let Some(val) = inst.read(Reg::S(reg_code)) else {
                    all_const = false;
                    break;
                };
                match read_val(&state, val) {
                    ScalarConstVal::Const(w) => *word_slot = w,
                    _ => {
                        all_const = false;
                        break;
                    }
                }
            }
            if !all_const {
                continue;
            }
            let key = InlineStaticSampler { words, is_compare };
            let index = if let Some(&existing) = dedup.get(&key) {
                existing
            } else {
                let offset_idx = u32::try_from(inline_samplers.len()).map_err(|_| {
                    ShaderBridgeError::Unsupported("NOBC FSSM inline static sampler overflow")
                })?;
                let index =
                    base_offset
                        .checked_add(offset_idx)
                        .ok_or(ShaderBridgeError::Unsupported(
                            "NOBC FSSM inline static sampler index overflow",
                        ))?;
                dedup.insert(key, index);
                inline_samplers.push(key);
                index
            };
            sites.push(StaticSamplerSite {
                block: block_idx,
                inst: inst_idx,
                index,
                count: 0,
            });
        }
    }

    if !sites.is_empty() {
        let len_u32 = u32::try_from(inline_samplers.len()).map_err(|_| {
            ShaderBridgeError::Unsupported("NOBC FSSM inline static sampler overflow")
        })?;
        let total_count =
            base_offset
                .checked_add(len_u32)
                .ok_or(ShaderBridgeError::Unsupported(
                    "NOBC FSSM inline static sampler count overflow",
                ))?;
        for site in &mut sites {
            site.count = total_count;
        }
    }

    Ok((inline_samplers, sites))
}
