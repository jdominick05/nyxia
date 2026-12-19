//! Clean-room emulated 64-bit integer (`i64` represented as `v2u32`) SPIR-V lowering helpers.
//!
//! All helpers emit core Vulkan 1.1+ / SPIR-V 1.3+ instructions with zero `Capability Int64`.

use crate::dxbc::SpvBuilder;
use crate::dxil::{
    OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BRANCH, OP_BRANCH_CONDITIONAL,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_EXT_INST, OP_GROUP_NON_UNIFORM_BITWISE_AND,
    OP_GROUP_NON_UNIFORM_BITWISE_OR, OP_GROUP_NON_UNIFORM_BITWISE_XOR,
    OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, OP_GROUP_NON_UNIFORM_SHUFFLE, OP_I_ADD, OP_I_ADD_CARRY,
    OP_I_EQUAL, OP_I_MUL, OP_I_SUB, OP_LABEL, OP_LOGICAL_AND, OP_LOGICAL_OR, OP_LOOP_MERGE, OP_PHI,
    OP_S_GREATER_THAN, OP_S_LESS_THAN, OP_SELECT, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL,
    OP_U_GREATER_THAN, OP_U_LESS_THAN,
};
use crate::shader::ShaderBridgeError;

const OP_CONSTANT_TRUE: u16 = 41;
const OP_U_MUL_EXTENDED: u16 = 151;
const OP_LOGICAL_NOT: u16 = 168;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;

const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_U_MSB: u32 = 75;

const GROUP_OP_REDUCE: u32 = 0;

/// Extracts `(lo, hi)` `u32` components from a `v2u32` value.
pub(crate) fn split_u64(b: &mut SpvBuilder, ty_u32: u32, v2_id: u32) -> (u32, u32) {
    let lo = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, lo, v2_id, 0]);
    let hi = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, hi, v2_id, 1]);
    (lo, hi)
}

/// Packs `(lo, hi)` `u32` components into a `v2u32` value.
pub(crate) fn pack_u64(b: &mut SpvBuilder, ty_v2u32: u32, lo: u32, hi: u32) -> u32 {
    let out = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[ty_v2u32, out, lo, hi],
    );
    out
}

/// Adds two `(lo, hi)` 64-bit integer pairs with carry propagation.
pub(crate) fn emit_add_u64_pair(
    b: &mut SpvBuilder,
    ty_u32: u32,
    carry_ty: u32,
    lhs: (u32, u32),
    rhs: (u32, u32),
) -> (u32, u32) {
    let sum = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_ADD_CARRY, &[carry_ty, sum, lhs.0, rhs.0]);
    let lo = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, lo, sum, 0]);
    let carry = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, carry, sum, 1]);
    let hi_ab = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_ADD, &[ty_u32, hi_ab, lhs.1, rhs.1]);
    let hi = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_ADD, &[ty_u32, hi, hi_ab, carry]);
    (lo, hi)
}

/// Adds a `(off_lo, off_hi)` 64-bit byte offset to a `v2u32` base address.
pub(crate) fn emit_add_u64_lohi(
    b: &mut SpvBuilder,
    ty_u32: u32,
    ty_v2u32: u32,
    carry_ty: u32,
    base_uvec2: u32,
    off_lo: u32,
    off_hi: u32,
) -> u32 {
    let base = split_u64(b, ty_u32, base_uvec2);
    let (lo, hi) = emit_add_u64_pair(b, ty_u32, carry_ty, base, (off_lo, off_hi));
    pack_u64(b, ty_v2u32, lo, hi)
}

/// Adds `zext(reg_u32) << 4` to a `v2u32` CBV base address without 32-bit overflow.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_add_u64_dynamic_row_offset(
    b: &mut SpvBuilder,
    ty_u32: u32,
    ty_v2u32: u32,
    carry_ty: u32,
    base_uvec2: u32,
    reg_u32: u32,
    c_4: u32,
    c_28: u32,
) -> u32 {
    let off_lo = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_SHIFT_LEFT_LOGICAL,
        &[ty_u32, off_lo, reg_u32, c_4],
    );
    let off_hi = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_SHIFT_RIGHT_LOGICAL,
        &[ty_u32, off_hi, reg_u32, c_28],
    );
    emit_add_u64_lohi(b, ty_u32, ty_v2u32, carry_ty, base_uvec2, off_lo, off_hi)
}

/// Multiplies two `(lo, hi)` 64-bit integer pairs modulo `2^64` using `OpUMulExtended`.
pub(crate) fn emit_mul_u64_pair(
    b: &mut SpvBuilder,
    ty_u32: u32,
    carry_ty: u32,
    lhs: (u32, u32),
    rhs: (u32, u32),
) -> (u32, u32) {
    let prod = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_U_MUL_EXTENDED,
        &[carry_ty, prod, lhs.0, rhs.0],
    );
    let lo = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, lo, prod, 0]);
    let hi0 = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, hi0, prod, 1]);
    let cross_a = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_MUL, &[ty_u32, cross_a, lhs.0, rhs.1]);
    let cross_b = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_MUL, &[ty_u32, cross_b, lhs.1, rhs.0]);
    let hi1 = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_ADD, &[ty_u32, hi1, hi0, cross_a]);
    let hi = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_ADD, &[ty_u32, hi, hi1, cross_b]);
    (lo, hi)
}

/// Multiplies two `v2u32` values modulo `2^64` using `OpUMulExtended`.
pub(crate) fn emit_mul_u64(
    b: &mut SpvBuilder,
    ty_u32: u32,
    ty_v2u32: u32,
    carry_ty: u32,
    lhs: u32,
    rhs: u32,
) -> u32 {
    let a = split_u64(b, ty_u32, lhs);
    let c = split_u64(b, ty_u32, rhs);
    let (lo, hi) = emit_mul_u64_pair(b, ty_u32, carry_ty, a, c);
    pack_u64(b, ty_v2u32, lo, hi)
}

/// Selects between two `v2u32` values via component-wise scalar `u32` `OpSelect`s
/// so the emitted SPIR-V stays valid on SPIR-V 1.3+ without scalar-cond vector select.
pub(crate) fn emit_select_u64(
    b: &mut SpvBuilder,
    ty_u32: u32,
    ty_v2u32: u32,
    cond: u32,
    t_val: u32,
    f_val: u32,
) -> u32 {
    let (t_lo, t_hi) = split_u64(b, ty_u32, t_val);
    let (f_lo, f_hi) = split_u64(b, ty_u32, f_val);
    let out_lo = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_SELECT, &[ty_u32, out_lo, cond, t_lo, f_lo]);
    let out_hi = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_SELECT, &[ty_u32, out_hi, cond, t_hi, f_hi]);
    pack_u64(b, ty_v2u32, out_lo, out_hi)
}

/// Computes signed or unsigned 64-bit `min` or `max` on `(lo, hi)` pairs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_minmax_u64_pair(
    b: &mut SpvBuilder,
    ty_bool: u32,
    ty_u32: u32,
    ty_i32: u32,
    lhs: (u32, u32),
    rhs: (u32, u32),
    is_signed: bool,
    is_max: bool,
) -> (u32, u32) {
    let (hi_op, lo_op) = match (is_signed, is_max) {
        (false, false) => (OP_U_LESS_THAN, OP_U_LESS_THAN),
        (false, true) => (OP_U_GREATER_THAN, OP_U_GREATER_THAN),
        (true, false) => (OP_S_LESS_THAN, OP_U_LESS_THAN),
        (true, true) => (OP_S_GREATER_THAN, OP_U_GREATER_THAN),
    };
    let (cmp_hi_a, cmp_hi_b) = if is_signed {
        let a = b.alloc();
        SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_i32, a, lhs.1]);
        let c = b.alloc();
        SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_i32, c, rhs.1]);
        (a, c)
    } else {
        (lhs.1, rhs.1)
    };
    let hi_cmp = b.alloc();
    SpvBuilder::emit(&mut b.body, hi_op, &[ty_bool, hi_cmp, cmp_hi_a, cmp_hi_b]);
    let hi_eq = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_EQUAL, &[ty_bool, hi_eq, lhs.1, rhs.1]);
    // Low-word ordering is always unsigned, even for signed 64-bit min/max.
    let lo_cmp = b.alloc();
    SpvBuilder::emit(&mut b.body, lo_op, &[ty_bool, lo_cmp, lhs.0, rhs.0]);
    let eq_and_lo = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_LOGICAL_AND,
        &[ty_bool, eq_and_lo, hi_eq, lo_cmp],
    );
    let take_lhs = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_LOGICAL_OR,
        &[ty_bool, take_lhs, hi_cmp, eq_and_lo],
    );
    let out_lo = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_SELECT,
        &[ty_u32, out_lo, take_lhs, lhs.0, rhs.0],
    );
    let out_hi = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_SELECT,
        &[ty_u32, out_hi, take_lhs, lhs.1, rhs.1],
    );
    (out_lo, out_hi)
}

/// Computes signed or unsigned 64-bit `min` or `max` on `v2u32` values.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_minmax_u64(
    b: &mut SpvBuilder,
    ty_bool: u32,
    ty_u32: u32,
    ty_i32: u32,
    ty_v2u32: u32,
    lhs: u32,
    rhs: u32,
    is_signed: bool,
    is_max: bool,
) -> u32 {
    let a = split_u64(b, ty_u32, lhs);
    let c = split_u64(b, ty_u32, rhs);
    let (lo, hi) = emit_minmax_u64_pair(b, ty_bool, ty_u32, ty_i32, a, c, is_signed, is_max);
    pack_u64(b, ty_v2u32, lo, hi)
}

/// Lowers DXIL `firstbitHi(i64) -> i32` (MSB-relative: `0 -> -1`, `1<<63 -> 0`, `1 -> 63`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_firstbit_hi_u64(
    b: &mut SpvBuilder,
    ty_bool: u32,
    ty_u32: u32,
    glsl_ext: u32,
    v_id: u32,
    c_0: u32,
    c_31: u32,
    c_63: u32,
    c_neg1: u32,
) -> u32 {
    let (lo, hi) = split_u64(b, ty_u32, v_id);
    let hi_msb = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_EXT_INST,
        &[ty_u32, hi_msb, glsl_ext, GLSL_FIND_U_MSB, hi],
    );
    let lo_msb = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_EXT_INST,
        &[ty_u32, lo_msb, glsl_ext, GLSL_FIND_U_MSB, lo],
    );
    let hi_res = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_SUB, &[ty_u32, hi_res, c_31, hi_msb]);
    let lo_res = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_SUB, &[ty_u32, lo_res, c_63, lo_msb]);
    let lo_is_zero = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_EQUAL, &[ty_bool, lo_is_zero, lo, c_0]);
    let hi_is_zero = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_EQUAL, &[ty_bool, hi_is_zero, hi, c_0]);
    let lo_or_neg1 = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_SELECT,
        &[ty_u32, lo_or_neg1, lo_is_zero, c_neg1, lo_res],
    );
    let res = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_SELECT,
        &[ty_u32, res, hi_is_zero, lo_or_neg1, hi_res],
    );
    res
}

/// Lowers DXIL `waveActiveBit(i64, opKind)` (`0=And`, `1=Or`, `2=Xor`) via component-wise
/// `OpGroupNonUniformBitwise*`.
pub(crate) fn emit_wave_active_bit_u64(
    b: &mut SpvBuilder,
    ty_u32: u32,
    ty_v2u32: u32,
    sg_scope: u32,
    v_id: u32,
    op_kind: u32,
) -> Result<u32, ShaderBridgeError> {
    let spv_op = match op_kind {
        0 => OP_GROUP_NON_UNIFORM_BITWISE_AND,
        1 => OP_GROUP_NON_UNIFORM_BITWISE_OR,
        2 => OP_GROUP_NON_UNIFORM_BITWISE_XOR,
        _ => {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported dx.op.waveActiveBit kind",
            ));
        }
    };
    let (lo, hi) = split_u64(b, ty_u32, v_id);
    let out_lo = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        spv_op,
        &[ty_u32, out_lo, sg_scope, GROUP_OP_REDUCE, lo],
    );
    let out_hi = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        spv_op,
        &[ty_u32, out_hi, sg_scope, GROUP_OP_REDUCE, hi],
    );
    Ok(pack_u64(b, ty_v2u32, out_lo, out_hi))
}

#[allow(clippy::too_many_arguments)]
fn clear_lowest_ballot_bit(
    b: &mut SpvBuilder,
    ty_bool: u32,
    ty_u32: u32,
    glsl_ext: u32,
    words: [u32; 4],
    out_words: [u32; 4],
    c_0: u32,
    c_1: u32,
    c_32: u32,
    c_64: u32,
    c_96: u32,
    want_lane: bool,
) -> Option<u32> {
    let mut ne = [0u32; 3];
    let mut not_ne = [0u32; 3];
    for i in 0..3 {
        let is_ne = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_I_NOT_EQUAL,
            &[ty_bool, is_ne, words[i], c_0],
        );
        let is_z = b.alloc();
        SpvBuilder::emit(&mut b.body, OP_LOGICAL_NOT, &[ty_bool, is_z, is_ne]);
        ne[i] = is_ne;
        not_ne[i] = is_z;
    }
    let take1 = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_LOGICAL_AND,
        &[ty_bool, take1, not_ne[0], ne[1]],
    );
    let not01 = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_LOGICAL_AND,
        &[ty_bool, not01, not_ne[0], not_ne[1]],
    );
    let take2 = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_LOGICAL_AND, &[ty_bool, take2, not01, ne[2]]);
    let take3 = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_LOGICAL_AND,
        &[ty_bool, take3, not01, not_ne[2]],
    );
    let takes = [ne[0], take1, take2, take3];
    for i in 0..4 {
        let wm1 = b.alloc();
        SpvBuilder::emit(&mut b.body, OP_I_SUB, &[ty_u32, wm1, words[i], c_1]);
        let cleared = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_BITWISE_AND,
            &[ty_u32, cleared, words[i], wm1],
        );
        SpvBuilder::emit(
            &mut b.body,
            OP_SELECT,
            &[ty_u32, out_words[i], takes[i], cleared, words[i]],
        );
    }
    if !want_lane {
        return None;
    }
    let l0 = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_EXT_INST,
        &[ty_u32, l0, glsl_ext, GLSL_FIND_I_LSB, words[0]],
    );
    let l1_raw = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_EXT_INST,
        &[ty_u32, l1_raw, glsl_ext, GLSL_FIND_I_LSB, words[1]],
    );
    let l1 = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_ADD, &[ty_u32, l1, l1_raw, c_32]);
    let l2_raw = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_EXT_INST,
        &[ty_u32, l2_raw, glsl_ext, GLSL_FIND_I_LSB, words[2]],
    );
    let l2 = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_ADD, &[ty_u32, l2, l2_raw, c_64]);
    let l3_raw = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_EXT_INST,
        &[ty_u32, l3_raw, glsl_ext, GLSL_FIND_I_LSB, words[3]],
    );
    let l3 = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_ADD, &[ty_u32, l3, l3_raw, c_96]);
    let l23 = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_SELECT, &[ty_u32, l23, ne[2], l2, l3]);
    let l123 = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_SELECT, &[ty_u32, l123, ne[1], l1, l23]);
    let lane = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_SELECT, &[ty_u32, lane, ne[0], l0, l123]);
    Some(lane)
}

/// Lowers DXIL `waveActiveOp(i64, opKind, sopKind)` (`0=Sum`, `1=Product`, `2=Min`, `3=Max`)
/// over all active subgroup lanes using ballot + broadcastFirst + shuffle.
///
/// Works for any subgroup size up to 128 lanes (including non-contiguous active masks) and
/// uses zero `Capability Int64`. Updates `*cur_block_lbl` to the loop merge block label.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wave_active_op_u64(
    b: &mut SpvBuilder,
    ty_bool: u32,
    ty_u32: u32,
    ty_i32: u32,
    ty_v2u32: u32,
    ty_v4u32: u32,
    glsl_ext: u32,
    carry_ty: u32,
    sg_scope: u32,
    v_id: u32,
    op_kind: u32,
    sop_kind: u32,
    c_0: u32,
    c_1: u32,
    c_32: u32,
    c_64: u32,
    c_96: u32,
    cur_block_lbl: &mut u32,
) -> Result<u32, ShaderBridgeError> {
    if op_kind > 3 {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported dx.op.waveActiveOp kind",
        ));
    }
    if sop_kind > 1 {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported dx.op.waveActiveOp sop_kind",
        ));
    }
    let (my_lo, my_hi) = split_u64(b, ty_u32, v_id);

    let c_true = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT_TRUE, &[ty_bool, c_true]);

    let ballot = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_GROUP_NON_UNIFORM_BALLOT,
        &[ty_v4u32, ballot, sg_scope, c_true],
    );
    let mut b_words = [0u32; 4];
    for (i, slot) in b_words.iter_mut().enumerate() {
        let w = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[ty_u32, w, ballot, i as u32],
        );
        *slot = w;
    }

    let init_lo = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
        &[ty_u32, init_lo, sg_scope, my_lo],
    );
    let init_hi = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
        &[ty_u32, init_hi, sg_scope, my_hi],
    );

    // Clear the lowest set bit (already loaded via BroadcastFirst).
    let rem_init = [b.alloc(), b.alloc(), b.alloc(), b.alloc()];
    let _ = clear_lowest_ballot_bit(
        b, ty_bool, ty_u32, glsl_ext, b_words, rem_init, c_0, c_1, c_32, c_64, c_96, false,
    );

    let pre_lbl = *cur_block_lbl;
    let hdr_lbl = b.alloc();
    let body_lbl = b.alloc();
    let cont_lbl = b.alloc();
    let merge_lbl = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[hdr_lbl]);

    // %loop_hdr
    SpvBuilder::emit(&mut b.body, OP_LABEL, &[hdr_lbl]);
    let acc_lo = b.alloc();
    let acc_hi = b.alloc();
    let next_lo_id = b.alloc();
    let next_hi_id = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_PHI,
        &[ty_u32, acc_lo, init_lo, pre_lbl, next_lo_id, cont_lbl],
    );
    SpvBuilder::emit(
        &mut b.body,
        OP_PHI,
        &[ty_u32, acc_hi, init_hi, pre_lbl, next_hi_id, cont_lbl],
    );
    let w_phi = [b.alloc(), b.alloc(), b.alloc(), b.alloc()];
    let w_next = [b.alloc(), b.alloc(), b.alloc(), b.alloc()];
    for i in 0..4 {
        SpvBuilder::emit(
            &mut b.body,
            OP_PHI,
            &[ty_u32, w_phi[i], rem_init[i], pre_lbl, w_next[i], cont_lbl],
        );
    }
    let or01 = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_BITWISE_OR,
        &[ty_u32, or01, w_phi[0], w_phi[1]],
    );
    let or23 = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_BITWISE_OR,
        &[ty_u32, or23, w_phi[2], w_phi[3]],
    );
    let any_w = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_BITWISE_OR, &[ty_u32, any_w, or01, or23]);
    let has_more = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_I_NOT_EQUAL,
        &[ty_bool, has_more, any_w, c_0],
    );
    SpvBuilder::emit(&mut b.body, OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
    SpvBuilder::emit(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[has_more, body_lbl, merge_lbl],
    );

    // %loop_body
    SpvBuilder::emit(&mut b.body, OP_LABEL, &[body_lbl]);
    let src_lane = clear_lowest_ballot_bit(
        b, ty_bool, ty_u32, glsl_ext, w_phi, w_next, c_0, c_1, c_32, c_64, c_96, true,
    )
    .expect("src_lane requested");
    let other_lo = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_GROUP_NON_UNIFORM_SHUFFLE,
        &[ty_u32, other_lo, sg_scope, my_lo, src_lane],
    );
    let other_hi = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_GROUP_NON_UNIFORM_SHUFFLE,
        &[ty_u32, other_hi, sg_scope, my_hi, src_lane],
    );
    let (res_lo, res_hi) = match op_kind {
        0 => emit_add_u64_pair(b, ty_u32, carry_ty, (acc_lo, acc_hi), (other_lo, other_hi)),
        1 => emit_mul_u64_pair(b, ty_u32, carry_ty, (acc_lo, acc_hi), (other_lo, other_hi)),
        2 => emit_minmax_u64_pair(
            b,
            ty_bool,
            ty_u32,
            ty_i32,
            (acc_lo, acc_hi),
            (other_lo, other_hi),
            sop_kind == 0,
            false,
        ),
        _ => emit_minmax_u64_pair(
            b,
            ty_bool,
            ty_u32,
            ty_i32,
            (acc_lo, acc_hi),
            (other_lo, other_hi),
            sop_kind == 0,
            true,
        ),
    };
    // Bind the pre-allocated loop-carried Phi incoming IDs.
    const OP_COPY_OBJECT: u16 = 83;
    SpvBuilder::emit(&mut b.body, OP_COPY_OBJECT, &[ty_u32, next_lo_id, res_lo]);
    SpvBuilder::emit(&mut b.body, OP_COPY_OBJECT, &[ty_u32, next_hi_id, res_hi]);
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[cont_lbl]);

    // %loop_cont
    SpvBuilder::emit(&mut b.body, OP_LABEL, &[cont_lbl]);
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[hdr_lbl]);

    // %loop_merge
    SpvBuilder::emit(&mut b.body, OP_LABEL, &[merge_lbl]);
    *cur_block_lbl = merge_lbl;
    Ok(pack_u64(b, ty_v2u32, acc_lo, acc_hi))
}
