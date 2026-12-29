//! Shared `DontInline` SPIR-V Guest-VA -> Host-BDA binary-search translation helper for DXIL
//! compute shaders (`#934`).
//!
//! Emitted **once per DXIL compute module** whenever the module executes any unrooted console
//! memory producer (`xbox.global_load_*`, `xbox.global_store_*`, `xbox.s_load_dword_with_cache`,
//! `xbox.global_atomic_*`, or global `atomicrmw` on a 64-bit guest VA).
//!
//! # ABI Contract (`#933` `VaTableHeader` / `VaTableEntry`)
//!
//! Reads the 8 appended private `PushConstant` `u32` root constants starting at
//! `va_table_member_base`:
//! - `+0`: `table_bda_lo`
//! - `+1`: `table_bda_hi`
//! - `+2`: `entry_count`
//! - `+3`: `flags` (reserved)
//! - `+4`: `zero_sentinel_bda_lo`
//! - `+5`: `zero_sentinel_bda_hi`
//! - `+6`: `sink_sentinel_bda_lo`
//! - `+7`: `sink_sentinel_bda_hi`
//!
//! Performs an overflow-safe upper-bound-minus-1 binary search over the sorted, non-overlapping
//! 32-byte [`VaTableEntry`](crate::cmdlist::va_table::VaTableEntry) array using pure 32-bit
//! `u32`/`uvec2` arithmetic (zero `Int64` capability, zero `OpStore` instructions in the helper
//! itself):
//! - **Hit** (`entry_count != 0 && guest_va != 0 && table_bda != 0 && access_bytes != 0 &&
//!   offset < byte_len && access_bytes <= byte_len - offset && !(is_write && write_protected)`):
//!   returns `{ host_bda_start + offset, true }`.
//! - **Miss / straddle / write-protected write**:
//!   returns `{ sentinel_bda + (guest_va.lo & 0xFFF0), false }` where `sentinel_bda` is
//!   `zero_sentinel_bda` when `is_write == false` and `sink_sentinel_bda` when `is_write == true`.
//!   Callers of loads/stores dereference the returned BDA directly; callers of atomics MUST check
//!   the returned `bool` and skip the atomic (returning `0`) when `false`.
//!
//! Every miss of a non-null address is also counted: the helper calls a second `DontInline`
//! function that adds to a read or write counter and stores the missed region in the record past
//! the sink sentinel (`rt_control::VA_MISS_RECORD_OFFSET`).

use crate::rt_control::{
    MAX_LOGGED_VA_SITES, VA_MISS_GRANULE_SHIFT, VA_MISS_READ_SLOTS_OFFSET, VA_MISS_RECORD_OFFSET,
    VA_MISS_SLOTS, VA_MISS_WRITE_COUNT_OFFSET, VA_MISS_WRITE_SLOTS_OFFSET, va_site_lines,
};
use std::collections::HashMap;

use crate::cmdlist::va_table::{VA_ENTRY_FLAG_WRITE_PROTECTED, VA_SENTINEL_OFFSET_MASK_16};
use crate::dxbc::SpvBuilder;
use crate::shader::ShaderBridgeError;

use super::super::consts::*;
use super::DxilEmitter;

const OP_U_CONVERT: u16 = 113;
const OP_CONVERT_U_TO_PTR: u16 = 120;
const OP_LOGICAL_NOT: u16 = 168;

/// Hard SPIR-V word-overhead ceiling for the shared `DontInline` VA->BDA helper (`#934`).
pub(crate) const MAX_DXIL_VA_HELPER_WORDS: usize = 2000;

/// Emitted helper metadata retained by [`DxilEmitter`] and forwarded into `ConsoleMemTypes`.
#[derive(Clone, Copy, Debug)]
pub(in crate::dxil) struct VaTranslateHelperInfo {
    /// Function ID of the `DontInline` helper.
    pub(super) fn_id: u32,
    /// Return struct type ID (`struct { uvec2, bool }`).
    pub(super) ty_result: u32,
    /// `OpConstantTrue` ID for passing `is_write = true`.
    pub(super) c_bool_true: u32,
    /// Exact SPIR-V word count of the emitted helper function body.
    pub(super) helper_words_len: usize,
    /// The module's sample tag, when the helper records miss samples. Its helper then takes the
    /// call site's index as a fourth argument ([`DxilEmitter::number_va_sites`]).
    pub(super) shader_tag: Option<u32>,
}

/// `M(rec: uvec2, granule: u32, is_write: bool, miss: bool) -> u32`: when `miss`, count the access
/// in the miss record at `rec` and store the region it missed (`rt_control::telemetry_layout`).
/// `va_table_guard::find_verified_va_miss_fns` accepts exactly this body.
#[allow(clippy::too_many_arguments)]
fn emit_va_miss_helper(
    b: &mut SpvBuilder,
    ty_bool: u32,
    ty_u32: u32,
    ty_v2u32: u32,
    ptr_psb_u32: u32,
    carry_ty: u32,
    c: &MissConsts,
) -> (u32, Vec<u32>) {
    let ty_fn = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_FUNCTION,
        &[ty_fn, ty_u32, ty_v2u32, ty_u32, ty_bool, ty_bool],
    );
    let fn_id = b.alloc();
    let p_rec = b.alloc();
    let p_granule = b.alloc();
    let p_is_write = b.alloc();
    let p_miss = b.alloc();
    let lbl_entry = b.alloc();
    let lbl_count = b.alloc();
    let lbl_done = b.alloc();

    let mut w = Vec::with_capacity(160);
    let op = |b: &mut SpvBuilder, w: &mut Vec<u32>, opcode: u16, ty: u32, args: &[u32]| {
        let id = b.alloc();
        let mut operands = vec![ty, id];
        operands.extend_from_slice(args);
        SpvBuilder::emit(w, opcode, &operands);
        id
    };
    SpvBuilder::emit(
        &mut w,
        OP_FUNCTION,
        &[ty_u32, fn_id, FUNC_CONTROL_DONT_INLINE, ty_fn],
    );
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_v2u32, p_rec]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_u32, p_granule]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_bool, p_is_write]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_bool, p_miss]);
    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_entry]);
    SpvBuilder::emit(&mut w, OP_SELECTION_MERGE, &[lbl_done, 0]);
    SpvBuilder::emit(
        &mut w,
        OP_BRANCH_CONDITIONAL,
        &[p_miss, lbl_count, lbl_done],
    );

    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_count]);
    let rec_lo = op(b, &mut w, OP_COMPOSITE_EXTRACT, ty_u32, &[p_rec, 0]);
    let rec_hi = op(b, &mut w, OP_COMPOSITE_EXTRACT, ty_u32, &[p_rec, 1]);
    // A `u32` pointer to `rec + off`.
    let at = |b: &mut SpvBuilder, w: &mut Vec<u32>, off: u32| {
        let sum = op(b, w, OP_I_ADD_CARRY, carry_ty, &[rec_lo, off]);
        let lo = op(b, w, OP_COMPOSITE_EXTRACT, ty_u32, &[sum, 0]);
        let carry = op(b, w, OP_COMPOSITE_EXTRACT, ty_u32, &[sum, 1]);
        let hi = op(b, w, OP_I_ADD, ty_u32, &[rec_hi, carry]);
        let addr = op(b, w, OP_COMPOSITE_CONSTRUCT, ty_v2u32, &[lo, hi]);
        op(b, w, OP_BITCAST, ptr_psb_u32, &[addr])
    };
    let counter_off = op(
        b,
        &mut w,
        OP_SELECT,
        ty_u32,
        &[p_is_write, c.write_count, c.zero],
    );
    let counter = at(b, &mut w, counter_off);
    // Device scope, relaxed.
    op(
        b,
        &mut w,
        OP_ATOMIC_I_ADD,
        ty_u32,
        &[counter, c.one, c.zero, c.one],
    );
    let slot = op(b, &mut w, OP_BITWISE_AND, ty_u32, &[p_granule, c.slot_mask]);
    let slot_bytes = op(b, &mut w, OP_SHIFT_LEFT_LOGICAL, ty_u32, &[slot, c.two]);
    let array = op(
        b,
        &mut w,
        OP_SELECT,
        ty_u32,
        &[p_is_write, c.write_slots, c.read_slots],
    );
    let slot_off = op(b, &mut w, OP_I_ADD, ty_u32, &[array, slot_bytes]);
    let slot_ptr = at(b, &mut w, slot_off);
    SpvBuilder::emit(
        &mut w,
        OP_STORE,
        &[slot_ptr, p_granule, MEM_ACCESS_ALIGNED, 4],
    );
    SpvBuilder::emit(&mut w, OP_BRANCH, &[lbl_done]);

    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_done]);
    SpvBuilder::emit(&mut w, OP_RETURN_VALUE, &[c.zero]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_END, &[]);
    (fn_id, w)
}

/// The `u32` constants of the miss record.
struct MissConsts {
    zero: u32,
    one: u32,
    two: u32,
    write_count: u32,
    slot_mask: u32,
    read_slots: u32,
    write_slots: u32,
}

#[allow(clippy::too_many_arguments)]
fn emit_telem_atomic_helper(
    b: &mut SpvBuilder,
    ty_bool: u32,
    ty_u32: u32,
    ty_u64: u32,
    ptr_psb_u32: u32,
    c_u32_0: u32,
    c_u32_1: u32,
) -> (u32, Vec<u32>) {
    let ty_fn = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_FUNCTION,
        &[ty_fn, ty_u32, ty_u64, ty_u32, ty_bool],
    );

    let fn_id = b.alloc();
    let p_addr = b.alloc();
    let p_val = b.alloc();
    let p_allowed = b.alloc();
    let lbl_entry = b.alloc();
    let lbl_op = b.alloc();
    let lbl_merge = b.alloc();
    let ptr_id = b.alloc();
    let old_id = b.alloc();
    let res_id = b.alloc();

    let mut w: Vec<u32> = Vec::with_capacity(48);
    SpvBuilder::emit(
        &mut w,
        OP_FUNCTION,
        &[ty_u32, fn_id, FUNC_CONTROL_DONT_INLINE, ty_fn],
    );
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_u64, p_addr]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_u32, p_val]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_bool, p_allowed]);

    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_entry]);
    SpvBuilder::emit(&mut w, OP_SELECTION_MERGE, &[lbl_merge, 0]);
    SpvBuilder::emit(
        &mut w,
        OP_BRANCH_CONDITIONAL,
        &[p_allowed, lbl_op, lbl_merge],
    );

    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_op]);
    SpvBuilder::emit(&mut w, OP_CONVERT_U_TO_PTR, &[ptr_psb_u32, ptr_id, p_addr]);
    SpvBuilder::emit(
        &mut w,
        OP_ATOMIC_I_ADD,
        &[ty_u32, old_id, ptr_id, c_u32_1, c_u32_0, p_val],
    );
    SpvBuilder::emit(&mut w, OP_BRANCH, &[lbl_merge]);

    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_merge]);
    SpvBuilder::emit(
        &mut w,
        OP_PHI,
        &[ty_u32, res_id, old_id, lbl_op, c_u32_0, lbl_entry],
    );
    SpvBuilder::emit(&mut w, OP_RETURN_VALUE, &[res_id]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_END, &[]);
    (fn_id, w)
}

#[allow(clippy::too_many_arguments)]
fn emit_fva_miss_sample_helper(
    b: &mut SpvBuilder,
    ty_bool: u32,
    ty_u32: u32,
    ty_u64: u32,
    ptr_psb_u32: u32,
    c_u32_0: u32,
    c_u32_1: u32,
    c_u32_slots: u32,
    c_u32_28: u32,
    c_u64_4: u32,
    c_u64_8: u32,
    c_u64_read_sample_cursor: u32,
    c_u64_write_sample_cursor: u32,
    c_u64_read_samples_base: u32,
    c_u64_write_samples_base: u32,
    c_u64_12: u32,
    c_u32_shader_tag: u32,
) -> (u32, Vec<u32>) {
    let ty_fn = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_FUNCTION,
        &[ty_fn, ty_u32, ty_u64, ty_u32, ty_u32, ty_u32, ty_bool],
    );

    let fn_id = b.alloc();
    let p_telem_bda = b.alloc();
    let p_va_lo = b.alloc();
    let p_va_hi = b.alloc();
    let p_kind_access = b.alloc();
    let p_cond = b.alloc();

    let lbl_entry = b.alloc();
    let lbl_do_sample = b.alloc();
    let lbl_write_slot = b.alloc();
    let lbl_inner_merge = b.alloc();
    let lbl_merge = b.alloc();

    let kind_bits = b.alloc();
    let is_read_miss = b.alloc();
    let cursor_off = b.alloc();
    let cursor_addr = b.alloc();
    let cursor_ptr = b.alloc();
    let slot = b.alloc();
    let in_ring = b.alloc();
    let slot64 = b.alloc();
    let slot_off = b.alloc();
    let ring_base = b.alloc();
    let base_off = b.alloc();
    let base_addr = b.alloc();
    let ptr0 = b.alloc();
    let addr1 = b.alloc();
    let ptr1 = b.alloc();
    let addr2 = b.alloc();
    let ptr2 = b.alloc();
    let addr3 = b.alloc();
    let ptr3 = b.alloc();

    let mut w: Vec<u32> = Vec::with_capacity(160);
    SpvBuilder::emit(
        &mut w,
        OP_FUNCTION,
        &[ty_u32, fn_id, FUNC_CONTROL_DONT_INLINE, ty_fn],
    );
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_u64, p_telem_bda]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_u32, p_va_lo]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_u32, p_va_hi]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_u32, p_kind_access]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_bool, p_cond]);

    // %entry: guard entire ring write with caller's `cond` (includes `telem_bda != 0`).
    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_entry]);
    SpvBuilder::emit(&mut w, OP_SELECTION_MERGE, &[lbl_merge, 0]);
    SpvBuilder::emit(
        &mut w,
        OP_BRANCH_CONDITIONAL,
        &[p_cond, lbl_do_sample, lbl_merge],
    );

    // %do_sample: partition into independent read (+80, slots 0..4) and write (+84, slots 4..8)
    // sub-rings keyed on `kind_access >> 28 == FVA_MISS_KIND_NONZERO_READ_MISS (1)`.
    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_do_sample]);
    SpvBuilder::emit(
        &mut w,
        OP_SHIFT_RIGHT_LOGICAL,
        &[ty_u32, kind_bits, p_kind_access, c_u32_28],
    );
    SpvBuilder::emit(
        &mut w,
        OP_I_EQUAL,
        &[ty_bool, is_read_miss, kind_bits, c_u32_1],
    );
    SpvBuilder::emit(
        &mut w,
        OP_SELECT,
        &[
            ty_u64,
            cursor_off,
            is_read_miss,
            c_u64_read_sample_cursor,
            c_u64_write_sample_cursor,
        ],
    );
    SpvBuilder::emit(
        &mut w,
        OP_I_ADD,
        &[ty_u64, cursor_addr, p_telem_bda, cursor_off],
    );
    SpvBuilder::emit(
        &mut w,
        OP_CONVERT_U_TO_PTR,
        &[ptr_psb_u32, cursor_ptr, cursor_addr],
    );
    SpvBuilder::emit(
        &mut w,
        OP_ATOMIC_I_ADD,
        &[ty_u32, slot, cursor_ptr, c_u32_1, c_u32_0, c_u32_1],
    );
    SpvBuilder::emit(
        &mut w,
        OP_U_LESS_THAN,
        &[ty_bool, in_ring, slot, c_u32_slots],
    );
    SpvBuilder::emit(&mut w, OP_SELECTION_MERGE, &[lbl_inner_merge, 0]);
    SpvBuilder::emit(
        &mut w,
        OP_BRANCH_CONDITIONAL,
        &[in_ring, lbl_write_slot, lbl_inner_merge],
    );

    // %write_slot: write `[va_lo, va_hi, kind_site_access, shader_tag]` at
    // `telem_bda + select(is_read_miss, 96, 160) + (u64(slot) << 4)`.
    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_write_slot]);
    SpvBuilder::emit(&mut w, OP_U_CONVERT, &[ty_u64, slot64, slot]);
    SpvBuilder::emit(
        &mut w,
        OP_SHIFT_LEFT_LOGICAL,
        &[ty_u64, slot_off, slot64, c_u64_4],
    );
    SpvBuilder::emit(
        &mut w,
        OP_SELECT,
        &[
            ty_u64,
            ring_base,
            is_read_miss,
            c_u64_read_samples_base,
            c_u64_write_samples_base,
        ],
    );
    SpvBuilder::emit(&mut w, OP_I_ADD, &[ty_u64, base_off, ring_base, slot_off]);
    SpvBuilder::emit(
        &mut w,
        OP_I_ADD,
        &[ty_u64, base_addr, p_telem_bda, base_off],
    );
    SpvBuilder::emit(&mut w, OP_CONVERT_U_TO_PTR, &[ptr_psb_u32, ptr0, base_addr]);
    SpvBuilder::emit(&mut w, OP_STORE, &[ptr0, p_va_lo, MEM_ACCESS_ALIGNED, 4]);
    SpvBuilder::emit(&mut w, OP_I_ADD, &[ty_u64, addr1, base_addr, c_u64_4]);
    SpvBuilder::emit(&mut w, OP_CONVERT_U_TO_PTR, &[ptr_psb_u32, ptr1, addr1]);
    SpvBuilder::emit(&mut w, OP_STORE, &[ptr1, p_va_hi, MEM_ACCESS_ALIGNED, 4]);
    SpvBuilder::emit(&mut w, OP_I_ADD, &[ty_u64, addr2, base_addr, c_u64_8]);
    SpvBuilder::emit(&mut w, OP_CONVERT_U_TO_PTR, &[ptr_psb_u32, ptr2, addr2]);
    SpvBuilder::emit(
        &mut w,
        OP_STORE,
        &[ptr2, p_kind_access, MEM_ACCESS_ALIGNED, 4],
    );
    SpvBuilder::emit(&mut w, OP_I_ADD, &[ty_u64, addr3, base_addr, c_u64_12]);
    SpvBuilder::emit(&mut w, OP_CONVERT_U_TO_PTR, &[ptr_psb_u32, ptr3, addr3]);
    SpvBuilder::emit(
        &mut w,
        OP_STORE,
        &[ptr3, c_u32_shader_tag, MEM_ACCESS_ALIGNED, 4],
    );
    SpvBuilder::emit(&mut w, OP_BRANCH, &[lbl_inner_merge]);

    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_inner_merge]);
    SpvBuilder::emit(&mut w, OP_BRANCH, &[lbl_merge]);

    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_merge]);
    SpvBuilder::emit(&mut w, OP_RETURN_VALUE, &[c_u32_0]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_END, &[]);
    (fn_id, w)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_va_translate_helper(
    b: &mut SpvBuilder,
    u32_consts: &mut HashMap<u32, u32>,
    ty_bool: u32,
    ty_u32: u32,
    ty_v2u32: u32,
    ty_v4u32: u32,
    ptr_psb_v4u32: u32,
    ptr_psb_u32: u32,
    ptr_pc_u32: u32,
    var_pc: u32,
    carry_ty: u32,
    c_u32_0: u32,
    c_bool_false: u32,
    c_bool_true: u32,
    va_table_member_base: usize,
    telemetry: Option<(usize, u32)>,
) -> Result<(VaTranslateHelperInfo, Vec<u32>), ShaderBridgeError> {
    let mut get_u32_c = |b: &mut SpvBuilder, val: u32| -> u32 {
        if let Some(&id) = u32_consts.get(&val) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_u32, id, val]);
            u32_consts.insert(val, id);
            id
        }
    };

    let c_u32_1 = get_u32_c(b, 1);
    let c_u32_5 = get_u32_c(b, 5);
    let c_u32_16 = get_u32_c(b, 16);
    let c_u32_27 = get_u32_c(b, 27);
    let c_wp_flag = get_u32_c(b, VA_ENTRY_FLAG_WRITE_PROTECTED as u32);
    let c_sentinel_mask = get_u32_c(b, VA_SENTINEL_OFFSET_MASK_16 as u32);
    let m_table_lo = get_u32_c(b, va_table_member_base as u32);
    let m_table_hi = get_u32_c(b, (va_table_member_base + 1) as u32);
    let m_entry_count = get_u32_c(b, (va_table_member_base + 2) as u32);
    let m_zero_lo = get_u32_c(b, (va_table_member_base + 4) as u32);
    let m_zero_hi = get_u32_c(b, (va_table_member_base + 5) as u32);
    let m_sink_lo = get_u32_c(b, (va_table_member_base + 6) as u32);
    let m_sink_hi = get_u32_c(b, (va_table_member_base + 7) as u32);

    let c_record = get_u32_c(b, VA_MISS_RECORD_OFFSET);
    let c_granule_shift = get_u32_c(b, VA_MISS_GRANULE_SHIFT);
    let c_granule_high = get_u32_c(b, 32 - VA_MISS_GRANULE_SHIFT);
    let miss_consts = MissConsts {
        zero: c_u32_0,
        one: c_u32_1,
        two: get_u32_c(b, 2),
        write_count: get_u32_c(b, VA_MISS_WRITE_COUNT_OFFSET),
        slot_mask: get_u32_c(b, VA_MISS_SLOTS - 1),
        read_slots: get_u32_c(b, VA_MISS_READ_SLOTS_OFFSET),
        write_slots: get_u32_c(b, VA_MISS_WRITE_SLOTS_OFFSET),
    };
    let (miss_fn, miss_words) = emit_va_miss_helper(
        b,
        ty_bool,
        ty_u32,
        ty_v2u32,
        ptr_psb_u32,
        carry_ty,
        &miss_consts,
    );

    // Optional `#1136` `F_va` telemetry state (strictly omitted when `bvh_telemetry == false` so
    // emission without it has no `Int64` capability and no extra IDs).
    let (telem_state, mut w) = if let Some((telem_base, shader_tag)) = telemetry {
        debug_assert_eq!(
            telem_base,
            va_table_member_base
                + crate::cmdlist::va_table::VA_TABLE_SHADER_BINDING_DWORDS as usize
        );
        let ty_u64 = b.alloc();
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[ty_u64, 64, 0]);
        let emit_u64_c = |b: &mut SpvBuilder, val: u64| -> u32 {
            let id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_CONSTANT,
                &[ty_u64, id, val as u32, (val >> 32) as u32],
            );
            id
        };
        let c_u64_0 = emit_u64_c(b, 0);
        let c_u64_4 = emit_u64_c(b, 4);
        let c_u64_8 = emit_u64_c(b, 8);
        let c_u64_32 = emit_u64_c(b, 32);
        let c_u64_read_miss =
            emit_u64_c(b, crate::rt_control::FVA_TELEMETRY_OFFSET_ALL_READ_MISSES);
        let c_u64_wp_drop =
            emit_u64_c(b, crate::rt_control::FVA_TELEMETRY_OFFSET_WP_DROPPED_WRITES);
        let c_u64_write_miss = emit_u64_c(
            b,
            crate::rt_control::FVA_TELEMETRY_OFFSET_WRITE_MISSES_UNMAPPED,
        );
        let c_u64_null_read_miss =
            emit_u64_c(b, crate::rt_control::FVA_TELEMETRY_OFFSET_NULL_READ_MISSES);
        let rings = crate::rt_control::FvaSamplePath::Dxil
            .rings(crate::rt_control::fva_sample_bucket(shader_tag));
        let c_u64_read_sample_cursor = emit_u64_c(b, rings.read_cursor);
        let c_u64_write_sample_cursor = emit_u64_c(b, rings.write_cursor);
        let c_u64_read_samples_base = emit_u64_c(b, rings.read_base);
        let c_u64_write_samples_base = emit_u64_c(b, rings.write_base);
        let c_u32_slots = get_u32_c(b, crate::rt_control::FVA_TELEMETRY_SUBRING_COUNT as u32);
        let c_u32_28 = get_u32_c(b, 28);
        let c_u32_kind_read = get_u32_c(
            b,
            u32::from(crate::rt_control::FVA_MISS_KIND_NONZERO_READ_MISS) << 28,
        );
        let c_u32_kind_wp = get_u32_c(
            b,
            u32::from(crate::rt_control::FVA_MISS_KIND_WP_DROPPED_WRITE) << 28,
        );
        let c_u32_kind_write = get_u32_c(
            b,
            u32::from(crate::rt_control::FVA_MISS_KIND_UNMAPPED_WRITE_MISS) << 28,
        );
        let c_u32_access_mask = get_u32_c(b, crate::rt_control::FVA_SAMPLE_ACCESS_MASK);
        let c_u32_site_shift = get_u32_c(b, crate::rt_control::FVA_SAMPLE_SITE_SHIFT);
        let c_u32_shader_tag = get_u32_c(b, shader_tag);
        let c_u64_12 = emit_u64_c(b, 12);
        let m_telem_lo = get_u32_c(b, telem_base as u32);
        let m_telem_hi = get_u32_c(b, (telem_base + 1) as u32);
        let (atomic_fn, atomic_words) =
            emit_telem_atomic_helper(b, ty_bool, ty_u32, ty_u64, ptr_psb_u32, c_u32_0, c_u32_1);
        let (sample_fn, sample_words) = emit_fva_miss_sample_helper(
            b,
            ty_bool,
            ty_u32,
            ty_u64,
            ptr_psb_u32,
            c_u32_0,
            c_u32_1,
            c_u32_slots,
            c_u32_28,
            c_u64_4,
            c_u64_8,
            c_u64_read_sample_cursor,
            c_u64_write_sample_cursor,
            c_u64_read_samples_base,
            c_u64_write_samples_base,
            c_u64_12,
            c_u32_shader_tag,
        );
        let mut buf = Vec::with_capacity(atomic_words.len() + sample_words.len() + 960);
        buf.extend_from_slice(&atomic_words);
        buf.extend_from_slice(&sample_words);
        (
            Some((
                atomic_fn,
                sample_fn,
                ty_u64,
                c_u64_0,
                c_u64_32,
                c_u64_read_miss,
                c_u64_wp_drop,
                c_u64_write_miss,
                c_u64_null_read_miss,
                c_u32_kind_read,
                c_u32_kind_wp,
                c_u32_kind_write,
                c_u32_access_mask,
                c_u32_site_shift,
                m_telem_lo,
                m_telem_hi,
            )),
            buf,
        )
    } else {
        (None, Vec::with_capacity(840))
    };

    // Return struct type: `{ uvec2 translated_bda, bool is_valid }`.
    let ty_result = b.alloc();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_STRUCT,
        &[ty_result, ty_v2u32, ty_bool],
    );
    // Function type: `(uvec2 guest_va, u32 access_bytes, bool is_write) -> ty_result`, with a
    // trailing `u32 site` when the helper records miss samples.
    let ty_fn = b.alloc();
    let mut fn_type = vec![ty_fn, ty_result, ty_v2u32, ty_u32, ty_bool];
    if telemetry.is_some() {
        fn_type.push(ty_u32);
    }
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FUNCTION, &fn_type);

    let fn_id = b.alloc();
    let p_guest_va = b.alloc();
    let p_access_bytes = b.alloc();
    let p_is_write = b.alloc();
    let p_site = telemetry.map(|_| b.alloc());

    let lbl_entry = b.alloc();
    let lbl_loop_hdr = b.alloc();
    let lbl_loop_body = b.alloc();
    let lbl_loop_cont = b.alloc();
    let lbl_after_loop = b.alloc();
    let lbl_check_cand = b.alloc();
    let lbl_cand_merge = b.alloc();
    let lbl_exit = b.alloc();

    // Helper closures for pure 32-bit emulated 64-bit arithmetic.
    let add64 = |b: &mut SpvBuilder,
                 w: &mut Vec<u32>,
                 a_lo: u32,
                 a_hi: u32,
                 b_lo: u32,
                 b_hi: u32|
     -> (u32, u32) {
        let sum = b.alloc();
        SpvBuilder::emit(w, OP_I_ADD_CARRY, &[carry_ty, sum, a_lo, b_lo]);
        let r_lo = b.alloc();
        SpvBuilder::emit(w, OP_COMPOSITE_EXTRACT, &[ty_u32, r_lo, sum, 0]);
        let carry = b.alloc();
        SpvBuilder::emit(w, OP_COMPOSITE_EXTRACT, &[ty_u32, carry, sum, 1]);
        let hi_tmp = b.alloc();
        SpvBuilder::emit(w, OP_I_ADD, &[ty_u32, hi_tmp, a_hi, b_hi]);
        let r_hi = b.alloc();
        SpvBuilder::emit(w, OP_I_ADD, &[ty_u32, r_hi, hi_tmp, carry]);
        (r_lo, r_hi)
    };
    let sub64 = |b: &mut SpvBuilder,
                 w: &mut Vec<u32>,
                 a_lo: u32,
                 a_hi: u32,
                 b_lo: u32,
                 b_hi: u32|
     -> (u32, u32) {
        let diff = b.alloc();
        SpvBuilder::emit(w, OP_I_SUB_BORROW, &[carry_ty, diff, a_lo, b_lo]);
        let r_lo = b.alloc();
        SpvBuilder::emit(w, OP_COMPOSITE_EXTRACT, &[ty_u32, r_lo, diff, 0]);
        let borrow = b.alloc();
        SpvBuilder::emit(w, OP_COMPOSITE_EXTRACT, &[ty_u32, borrow, diff, 1]);
        let hi_tmp = b.alloc();
        SpvBuilder::emit(w, OP_I_SUB, &[ty_u32, hi_tmp, a_hi, b_hi]);
        let r_hi = b.alloc();
        SpvBuilder::emit(w, OP_I_SUB, &[ty_u32, r_hi, hi_tmp, borrow]);
        (r_lo, r_hi)
    };
    let cmp64_u = |b: &mut SpvBuilder,
                   w: &mut Vec<u32>,
                   a_lo: u32,
                   a_hi: u32,
                   b_lo: u32,
                   b_hi: u32,
                   lo_op: u16|
     -> u32 {
        let hi_lt = b.alloc();
        SpvBuilder::emit(w, OP_U_LESS_THAN, &[ty_bool, hi_lt, a_hi, b_hi]);
        let hi_eq = b.alloc();
        SpvBuilder::emit(w, OP_I_EQUAL, &[ty_bool, hi_eq, a_hi, b_hi]);
        let lo_cmp = b.alloc();
        SpvBuilder::emit(w, lo_op, &[ty_bool, lo_cmp, a_lo, b_lo]);
        let hi_eq_lo = b.alloc();
        SpvBuilder::emit(w, OP_LOGICAL_AND, &[ty_bool, hi_eq_lo, hi_eq, lo_cmp]);
        let res = b.alloc();
        SpvBuilder::emit(w, OP_LOGICAL_OR, &[ty_bool, res, hi_lt, hi_eq_lo]);
        res
    };
    let load_pc_u32 = |b: &mut SpvBuilder, w: &mut Vec<u32>, member_c: u32| -> u32 {
        let ptr = b.alloc();
        SpvBuilder::emit(w, OP_ACCESS_CHAIN, &[ptr_pc_u32, ptr, var_pc, member_c]);
        let val = b.alloc();
        SpvBuilder::emit(w, OP_LOAD, &[ty_u32, val, ptr]);
        val
    };

    // Function header (`DontInline`).
    SpvBuilder::emit(
        &mut w,
        OP_FUNCTION,
        &[ty_result, fn_id, FUNC_CONTROL_DONT_INLINE, ty_fn],
    );
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_v2u32, p_guest_va]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_u32, p_access_bytes]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_bool, p_is_write]);
    if let Some(p_site) = p_site {
        SpvBuilder::emit(&mut w, OP_FUNCTION_PARAMETER, &[ty_u32, p_site]);
    }

    // %entry: load VA-table header push constants, compute sentinel fallback, guard loop entry.
    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_entry]);
    let table_lo = load_pc_u32(b, &mut w, m_table_lo);
    let table_hi = load_pc_u32(b, &mut w, m_table_hi);
    let entry_count = load_pc_u32(b, &mut w, m_entry_count);
    let zero_lo = load_pc_u32(b, &mut w, m_zero_lo);
    let zero_hi = load_pc_u32(b, &mut w, m_zero_hi);
    let sink_lo = load_pc_u32(b, &mut w, m_sink_lo);
    let sink_hi = load_pc_u32(b, &mut w, m_sink_hi);

    let guest_lo = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_COMPOSITE_EXTRACT,
        &[ty_u32, guest_lo, p_guest_va, 0],
    );
    let guest_hi = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_COMPOSITE_EXTRACT,
        &[ty_u32, guest_hi, p_guest_va, 1],
    );

    // Sentinel fallback address: select(is_write, sink, zero) + (guest_lo & 0xFFF0).
    let sent_base_lo = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_SELECT,
        &[ty_u32, sent_base_lo, p_is_write, sink_lo, zero_lo],
    );
    let sent_base_hi = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_SELECT,
        &[ty_u32, sent_base_hi, p_is_write, sink_hi, zero_hi],
    );
    let sent_off = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_BITWISE_AND,
        &[ty_u32, sent_off, guest_lo, c_sentinel_mask],
    );
    let sent_sum = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_I_ADD_CARRY,
        &[carry_ty, sent_sum, sent_base_lo, sent_off],
    );
    let sent_lo = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_COMPOSITE_EXTRACT,
        &[ty_u32, sent_lo, sent_sum, 0],
    );
    let sent_carry = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_COMPOSITE_EXTRACT,
        &[ty_u32, sent_carry, sent_sum, 1],
    );
    let sent_hi = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_I_ADD,
        &[ty_u32, sent_hi, sent_base_hi, sent_carry],
    );
    let sentinel_bda = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_COMPOSITE_CONSTRUCT,
        &[ty_v2u32, sentinel_bda, sent_lo, sent_hi],
    );

    // Fast miss guard: entry_count != 0 && guest_va != 0 && table_bda != 0 && access_bytes != 0.
    let has_entries = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_I_NOT_EQUAL,
        &[ty_bool, has_entries, entry_count, c_u32_0],
    );
    let guest_or = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_BITWISE_OR,
        &[ty_u32, guest_or, guest_lo, guest_hi],
    );
    let guest_nz = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_I_NOT_EQUAL,
        &[ty_bool, guest_nz, guest_or, c_u32_0],
    );
    let table_or = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_BITWISE_OR,
        &[ty_u32, table_or, table_lo, table_hi],
    );
    let table_nz = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_I_NOT_EQUAL,
        &[ty_bool, table_nz, table_or, c_u32_0],
    );
    let access_nz = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_I_NOT_EQUAL,
        &[ty_bool, access_nz, p_access_bytes, c_u32_0],
    );
    let g0 = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_LOGICAL_AND,
        &[ty_bool, g0, has_entries, guest_nz],
    );
    let g1 = b.alloc();
    SpvBuilder::emit(&mut w, OP_LOGICAL_AND, &[ty_bool, g1, table_nz, access_nz]);
    let can_search = b.alloc();
    SpvBuilder::emit(&mut w, OP_LOGICAL_AND, &[ty_bool, can_search, g0, g1]);
    SpvBuilder::emit(&mut w, OP_SELECTION_MERGE, &[lbl_exit, 0]);
    SpvBuilder::emit(
        &mut w,
        OP_BRANCH_CONDITIONAL,
        &[can_search, lbl_loop_hdr, lbl_exit],
    );

    // %loop_hdr: upper-bound binary search `while lo < hi`.
    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_loop_hdr]);
    let lo_phi = b.alloc();
    let hi_phi = b.alloc();
    let lo_next = b.alloc();
    let hi_next = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_PHI,
        &[ty_u32, lo_phi, c_u32_0, lbl_entry, lo_next, lbl_loop_cont],
    );
    SpvBuilder::emit(
        &mut w,
        OP_PHI,
        &[
            ty_u32,
            hi_phi,
            entry_count,
            lbl_entry,
            hi_next,
            lbl_loop_cont,
        ],
    );
    let keep = b.alloc();
    SpvBuilder::emit(&mut w, OP_U_LESS_THAN, &[ty_bool, keep, lo_phi, hi_phi]);
    SpvBuilder::emit(&mut w, OP_LOOP_MERGE, &[lbl_after_loop, lbl_loop_cont, 0]);
    SpvBuilder::emit(
        &mut w,
        OP_BRANCH_CONDITIONAL,
        &[keep, lbl_loop_body, lbl_after_loop],
    );

    // %loop_body: probe entry[mid].guest_va_start <= guest_va.
    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_loop_body]);
    let span = b.alloc();
    SpvBuilder::emit(&mut w, OP_I_SUB, &[ty_u32, span, hi_phi, lo_phi]);
    let half = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_SHIFT_RIGHT_LOGICAL,
        &[ty_u32, half, span, c_u32_1],
    );
    let mid = b.alloc();
    SpvBuilder::emit(&mut w, OP_I_ADD, &[ty_u32, mid, lo_phi, half]);
    let e_off_lo = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_SHIFT_LEFT_LOGICAL,
        &[ty_u32, e_off_lo, mid, c_u32_5],
    );
    let e_off_hi = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_SHIFT_RIGHT_LOGICAL,
        &[ty_u32, e_off_hi, mid, c_u32_27],
    );
    let (e_addr_lo, e_addr_hi) = add64(b, &mut w, table_lo, table_hi, e_off_lo, e_off_hi);
    let e_addr = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_COMPOSITE_CONSTRUCT,
        &[ty_v2u32, e_addr, e_addr_lo, e_addr_hi],
    );
    let e_ptr = b.alloc();
    SpvBuilder::emit(&mut w, OP_BITCAST, &[ptr_psb_v4u32, e_ptr, e_addr]);
    let e_vec = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_LOAD,
        &[ty_v4u32, e_vec, e_ptr, MEM_ACCESS_ALIGNED, 16],
    );
    let e_va_lo = b.alloc();
    SpvBuilder::emit(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, e_va_lo, e_vec, 0]);
    let e_va_hi = b.alloc();
    SpvBuilder::emit(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, e_va_hi, e_vec, 1]);
    let va_le = cmp64_u(
        b,
        &mut w,
        e_va_lo,
        e_va_hi,
        guest_lo,
        guest_hi,
        OP_U_LESS_THAN_EQUAL,
    );
    let mid_p1 = b.alloc();
    SpvBuilder::emit(&mut w, OP_I_ADD, &[ty_u32, mid_p1, mid, c_u32_1]);
    SpvBuilder::emit(&mut w, OP_SELECT, &[ty_u32, lo_next, va_le, mid_p1, lo_phi]);
    SpvBuilder::emit(&mut w, OP_SELECT, &[ty_u32, hi_next, va_le, hi_phi, mid]);
    SpvBuilder::emit(&mut w, OP_BRANCH, &[lbl_loop_cont]);

    // %loop_cont
    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_loop_cont]);
    SpvBuilder::emit(&mut w, OP_BRANCH, &[lbl_loop_hdr]);

    // %after_loop: if lo > 0, check candidate idx = lo - 1.
    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_after_loop]);
    let has_cand = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_I_NOT_EQUAL,
        &[ty_bool, has_cand, lo_phi, c_u32_0],
    );
    SpvBuilder::emit(&mut w, OP_SELECTION_MERGE, &[lbl_cand_merge, 0]);
    SpvBuilder::emit(
        &mut w,
        OP_BRANCH_CONDITIONAL,
        &[has_cand, lbl_check_cand, lbl_cand_merge],
    );

    // %check_cand: load candidate entry (`+0..+16` and `+16..+32`), verify interval bounds.
    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_check_cand]);
    let idx = b.alloc();
    SpvBuilder::emit(&mut w, OP_I_SUB, &[ty_u32, idx, lo_phi, c_u32_1]);
    let c_off_lo = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_SHIFT_LEFT_LOGICAL,
        &[ty_u32, c_off_lo, idx, c_u32_5],
    );
    let c_off_hi = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_SHIFT_RIGHT_LOGICAL,
        &[ty_u32, c_off_hi, idx, c_u32_27],
    );
    let (c_addr0_lo, c_addr0_hi) = add64(b, &mut w, table_lo, table_hi, c_off_lo, c_off_hi);
    let c_addr0 = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_COMPOSITE_CONSTRUCT,
        &[ty_v2u32, c_addr0, c_addr0_lo, c_addr0_hi],
    );
    let c_ptr0 = b.alloc();
    SpvBuilder::emit(&mut w, OP_BITCAST, &[ptr_psb_v4u32, c_ptr0, c_addr0]);
    let c_vec0 = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_LOAD,
        &[ty_v4u32, c_vec0, c_ptr0, MEM_ACCESS_ALIGNED, 16],
    );
    let start_lo = b.alloc();
    SpvBuilder::emit(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, start_lo, c_vec0, 0]);
    let start_hi = b.alloc();
    SpvBuilder::emit(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, start_hi, c_vec0, 1]);
    let len_lo = b.alloc();
    SpvBuilder::emit(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, len_lo, c_vec0, 2]);
    let len_hi = b.alloc();
    SpvBuilder::emit(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, len_hi, c_vec0, 3]);

    let (c_addr1_lo, c_addr1_hi) = add64(b, &mut w, c_addr0_lo, c_addr0_hi, c_u32_16, c_u32_0);
    let c_addr1 = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_COMPOSITE_CONSTRUCT,
        &[ty_v2u32, c_addr1, c_addr1_lo, c_addr1_hi],
    );
    let c_ptr1 = b.alloc();
    SpvBuilder::emit(&mut w, OP_BITCAST, &[ptr_psb_v4u32, c_ptr1, c_addr1]);
    let c_vec1 = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_LOAD,
        &[ty_v4u32, c_vec1, c_ptr1, MEM_ACCESS_ALIGNED, 16],
    );
    let host_lo = b.alloc();
    SpvBuilder::emit(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, host_lo, c_vec1, 0]);
    let host_hi = b.alloc();
    SpvBuilder::emit(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, host_hi, c_vec1, 1]);
    let flags_lo = b.alloc();
    SpvBuilder::emit(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, flags_lo, c_vec1, 2]);

    // offset = guest_va - guest_va_start
    let (off_lo, off_hi) = sub64(b, &mut w, guest_lo, guest_hi, start_lo, start_hi);
    // off_lt_len = offset < byte_len
    let off_lt_len = cmp64_u(b, &mut w, off_lo, off_hi, len_lo, len_hi, OP_U_LESS_THAN);
    // rem = byte_len - offset
    let (rem_lo, rem_hi) = sub64(b, &mut w, len_lo, len_hi, off_lo, off_hi);
    // fits = (rem_hi != 0) || (access_bytes <= rem_lo)
    let rem_hi_nz = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_I_NOT_EQUAL,
        &[ty_bool, rem_hi_nz, rem_hi, c_u32_0],
    );
    let access_le_rem_lo = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_U_LESS_THAN_EQUAL,
        &[ty_bool, access_le_rem_lo, p_access_bytes, rem_lo],
    );
    let fits = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_LOGICAL_OR,
        &[ty_bool, fits, rem_hi_nz, access_le_rem_lo],
    );
    let in_bounds = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_LOGICAL_AND,
        &[ty_bool, in_bounds, off_lt_len, fits],
    );
    // Enforce `VA_ENTRY_FLAG_WRITE_PROTECTED`: `is_write == false` loads hit `host_bda`,
    // while `is_write == true` stores/atomics fail closed to `sink_sentinel` (`#1051`).
    let wp_bits = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_BITWISE_AND,
        &[ty_u32, wp_bits, flags_lo, c_wp_flag],
    );
    let is_wp = b.alloc();
    SpvBuilder::emit(&mut w, OP_I_NOT_EQUAL, &[ty_bool, is_wp, wp_bits, c_u32_0]);
    let write_denied = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_LOGICAL_AND,
        &[ty_bool, write_denied, p_is_write, is_wp],
    );
    let not_write_denied = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_LOGICAL_NOT,
        &[ty_bool, not_write_denied, write_denied],
    );
    let is_hit = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_LOGICAL_AND,
        &[ty_bool, is_hit, in_bounds, not_write_denied],
    );
    let wp_dropped = if telem_state.is_some() {
        let id = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_LOGICAL_AND,
            &[ty_bool, id, in_bounds, write_denied],
        );
        Some(id)
    } else {
        None
    };

    // hit_bda = host_bda_start + offset
    let (hit_lo, hit_hi) = add64(b, &mut w, host_lo, host_hi, off_lo, off_hi);
    let sel_lo = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_SELECT,
        &[ty_u32, sel_lo, is_hit, hit_lo, sent_lo],
    );
    let sel_hi = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_SELECT,
        &[ty_u32, sel_hi, is_hit, hit_hi, sent_hi],
    );
    let cand_bda = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_COMPOSITE_CONSTRUCT,
        &[ty_v2u32, cand_bda, sel_lo, sel_hi],
    );
    SpvBuilder::emit(&mut w, OP_BRANCH, &[lbl_cand_merge]);

    // %cand_merge
    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_cand_merge]);
    let m_bda = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_PHI,
        &[
            ty_v2u32,
            m_bda,
            cand_bda,
            lbl_check_cand,
            sentinel_bda,
            lbl_after_loop,
        ],
    );
    let m_ok = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_PHI,
        &[
            ty_bool,
            m_ok,
            is_hit,
            lbl_check_cand,
            c_bool_false,
            lbl_after_loop,
        ],
    );
    let m_wp_dropped = if let Some(wp_drop_id) = wp_dropped {
        let id = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_PHI,
            &[
                ty_bool,
                id,
                wp_drop_id,
                lbl_check_cand,
                c_bool_false,
                lbl_after_loop,
            ],
        );
        Some(id)
    } else {
        None
    };
    SpvBuilder::emit(&mut w, OP_BRANCH, &[lbl_exit]);

    // %exit
    SpvBuilder::emit(&mut w, OP_LABEL, &[lbl_exit]);
    let final_bda = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_PHI,
        &[
            ty_v2u32,
            final_bda,
            m_bda,
            lbl_cand_merge,
            sentinel_bda,
            lbl_entry,
        ],
    );
    let final_ok = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_PHI,
        &[
            ty_bool,
            final_ok,
            m_ok,
            lbl_cand_merge,
            c_bool_false,
            lbl_entry,
        ],
    );
    if let (
        Some((
            atomic_fn,
            sample_fn,
            ty_u64,
            c_u64_0,
            c_u64_32,
            c_u64_read_miss,
            c_u64_wp_drop,
            c_u64_write_miss,
            c_u64_null_read_miss,
            c_u32_kind_read,
            c_u32_kind_wp,
            c_u32_kind_write,
            c_u32_access_mask,
            c_u32_site_shift,
            m_telem_lo,
            m_telem_hi,
        )),
        Some(m_wp_id),
    ) = (telem_state, m_wp_dropped)
    {
        let final_wp_dropped = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_PHI,
            &[
                ty_bool,
                final_wp_dropped,
                m_wp_id,
                lbl_cand_merge,
                c_bool_false,
                lbl_entry,
            ],
        );
        let is_miss = b.alloc();
        SpvBuilder::emit(&mut w, OP_LOGICAL_NOT, &[ty_bool, is_miss, final_ok]);
        let t_lo = load_pc_u32(b, &mut w, m_telem_lo);
        let t_hi = load_pc_u32(b, &mut w, m_telem_hi);
        let t_lo64 = b.alloc();
        SpvBuilder::emit(&mut w, OP_U_CONVERT, &[ty_u64, t_lo64, t_lo]);
        let t_hi64 = b.alloc();
        SpvBuilder::emit(&mut w, OP_U_CONVERT, &[ty_u64, t_hi64, t_hi]);
        let t_hi_sh = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_SHIFT_LEFT_LOGICAL,
            &[ty_u64, t_hi_sh, t_hi64, c_u64_32],
        );
        let telem_bda = b.alloc();
        SpvBuilder::emit(&mut w, OP_BITWISE_OR, &[ty_u64, telem_bda, t_lo64, t_hi_sh]);
        let telem_nz = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_I_NOT_EQUAL,
            &[ty_bool, telem_nz, telem_bda, c_u64_0],
        );
        let do_inc = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_LOGICAL_AND,
            &[ty_bool, do_inc, telem_nz, is_miss],
        );
        let unmapped_off = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_SELECT,
            &[
                ty_u64,
                unmapped_off,
                p_is_write,
                c_u64_write_miss,
                c_u64_read_miss,
            ],
        );
        let telem_off = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_SELECT,
            &[
                ty_u64,
                telem_off,
                final_wp_dropped,
                c_u64_wp_drop,
                unmapped_off,
            ],
        );
        let telem_addr = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_I_ADD,
            &[ty_u64, telem_addr, telem_bda, telem_off],
        );
        let old_val = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_FUNCTION_CALL,
            &[ty_u32, old_val, atomic_fn, telem_addr, c_u32_1, do_inc],
        );

        // `#1140`: count null-pointer read misses separately at `+76` while keeping `+64`
        // backward-compatible for all read misses.
        let not_write = b.alloc();
        SpvBuilder::emit(&mut w, OP_LOGICAL_NOT, &[ty_bool, not_write, p_is_write]);
        let is_null_va = b.alloc();
        SpvBuilder::emit(&mut w, OP_LOGICAL_NOT, &[ty_bool, is_null_va, guest_nz]);
        let is_null_read = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_LOGICAL_AND,
            &[ty_bool, is_null_read, not_write, is_null_va],
        );
        let is_null_read_miss = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_LOGICAL_AND,
            &[ty_bool, is_null_read_miss, is_miss, is_null_read],
        );
        let do_null_inc = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_LOGICAL_AND,
            &[ty_bool, do_null_inc, telem_nz, is_null_read_miss],
        );
        let null_telem_addr = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_I_ADD,
            &[ty_u64, null_telem_addr, telem_bda, c_u64_null_read_miss],
        );
        let old_null_val = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_FUNCTION_CALL,
            &[
                ty_u32,
                old_null_val,
                atomic_fn,
                null_telem_addr,
                c_u32_1,
                do_null_inc,
            ],
        );

        // `#1140`: capture up to 8 non-zero missed-VA samples in the bounded ring at `+96..+224`.
        let is_nz_miss = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_LOGICAL_AND,
            &[ty_bool, is_nz_miss, is_miss, guest_nz],
        );
        let do_sample = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_LOGICAL_AND,
            &[ty_bool, do_sample, telem_nz, is_nz_miss],
        );
        let kind_unmapped = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_SELECT,
            &[
                ty_u32,
                kind_unmapped,
                p_is_write,
                c_u32_kind_write,
                c_u32_kind_read,
            ],
        );
        let kind_shifted = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_SELECT,
            &[
                ty_u32,
                kind_shifted,
                final_wp_dropped,
                c_u32_kind_wp,
                kind_unmapped,
            ],
        );
        let access_masked = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_BITWISE_AND,
            &[ty_u32, access_masked, p_access_bytes, c_u32_access_mask],
        );
        let kind_bytes = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_BITWISE_OR,
            &[ty_u32, kind_bytes, kind_shifted, access_masked],
        );
        let site_shifted = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_SHIFT_LEFT_LOGICAL,
            &[
                ty_u32,
                site_shifted,
                p_site.expect("telemetry helpers take a site"),
                c_u32_site_shift,
            ],
        );
        let kind_access = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_BITWISE_OR,
            &[ty_u32, kind_access, kind_bytes, site_shifted],
        );
        let sample_ret = b.alloc();
        SpvBuilder::emit(
            &mut w,
            OP_FUNCTION_CALL,
            &[
                ty_u32,
                sample_ret,
                sample_fn,
                telem_bda,
                guest_lo,
                guest_hi,
                kind_access,
                do_sample,
            ],
        );
    }
    // Count the access when a non-null address did not translate and there is a sink to count in.
    {
        let value = |b: &mut SpvBuilder, w: &mut Vec<u32>, opcode, ty, args: &[u32]| {
            let id = b.alloc();
            let mut operands = vec![ty, id];
            operands.extend_from_slice(args);
            SpvBuilder::emit(w, opcode, &operands);
            id
        };
        let failed = value(b, &mut w, OP_LOGICAL_NOT, ty_bool, &[final_ok]);
        let failed_nz = value(b, &mut w, OP_LOGICAL_AND, ty_bool, &[failed, guest_nz]);
        let sink_or = value(b, &mut w, OP_BITWISE_OR, ty_u32, &[sink_lo, sink_hi]);
        let sink_nz = value(b, &mut w, OP_I_NOT_EQUAL, ty_bool, &[sink_or, c_u32_0]);
        let miss = value(b, &mut w, OP_LOGICAL_AND, ty_bool, &[failed_nz, sink_nz]);
        let sum = value(b, &mut w, OP_I_ADD_CARRY, carry_ty, &[sink_lo, c_record]);
        let rec_lo = value(b, &mut w, OP_COMPOSITE_EXTRACT, ty_u32, &[sum, 0]);
        let carry = value(b, &mut w, OP_COMPOSITE_EXTRACT, ty_u32, &[sum, 1]);
        let rec_hi = value(b, &mut w, OP_I_ADD, ty_u32, &[sink_hi, carry]);
        let rec = value(
            b,
            &mut w,
            OP_COMPOSITE_CONSTRUCT,
            ty_v2u32,
            &[rec_lo, rec_hi],
        );
        let low = value(
            b,
            &mut w,
            OP_SHIFT_RIGHT_LOGICAL,
            ty_u32,
            &[guest_lo, c_granule_shift],
        );
        let high = value(
            b,
            &mut w,
            OP_SHIFT_LEFT_LOGICAL,
            ty_u32,
            &[guest_hi, c_granule_high],
        );
        let granule = value(b, &mut w, OP_BITWISE_OR, ty_u32, &[low, high]);
        value(
            b,
            &mut w,
            OP_FUNCTION_CALL,
            ty_u32,
            &[miss_fn, rec, granule, p_is_write, miss],
        );
    }
    let res = b.alloc();
    SpvBuilder::emit(
        &mut w,
        OP_COMPOSITE_CONSTRUCT,
        &[ty_result, res, final_bda, final_ok],
    );
    SpvBuilder::emit(&mut w, OP_RETURN_VALUE, &[res]);
    SpvBuilder::emit(&mut w, OP_FUNCTION_END, &[]);
    // After its only caller, so that the translate helper stays the first function.
    w.extend_from_slice(&miss_words);

    let helper_words_len = w.len();
    if helper_words_len > MAX_DXIL_VA_HELPER_WORDS {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "DXIL VA->BDA helper exceeds SPIR-V word budget",
        ));
    }

    Ok((
        VaTranslateHelperInfo {
            fn_id,
            ty_result,
            c_bool_true,
            helper_words_len,
            shader_tag: telemetry.map(|(_, tag)| tag),
        },
        w,
    ))
}

impl<'a, 'b> DxilEmitter<'a, 'b> {
    /// Append a site index to every call of a sampling VA helper in `main`: 1 for the first call
    /// in the finished module, 2 for the second, and so on (saturating at
    /// [`crate::rt_control::FVA_SAMPLE_SITE_MAX`]). Call sites are emitted with three arguments, so
    /// this runs once, on the assembled body. Prints `va_sites` lines naming each site's width,
    /// direction and DXIL basic block, keyed by the tag its samples carry.
    pub(super) fn number_va_sites(&mut self) {
        let Some(helper) = self.va_helper else {
            return;
        };
        let Some(shader_tag) = helper.shader_tag else {
            return;
        };
        let body = std::mem::take(&mut self.b.body);
        let mut out = body[..helper.helper_words_len].to_vec();
        let mut listed: Vec<String> = Vec::new();
        let mut sites = 0usize;
        let mut block = 0usize;
        let mut at = helper.helper_words_len;
        while at < body.len() {
            let head = body[at];
            let words = (head >> 16) as usize;
            let op = head & 0xFFFF;
            if words == 0 || at + words > body.len() {
                break;
            }
            let inst = &body[at..at + words];
            at += words;
            if op == u32::from(OP_LABEL)
                && let Some(index) = self.bb_lbls.iter().position(|&label| label == inst[1])
            {
                block = index;
            }
            if !(op == u32::from(OP_FUNCTION_CALL) && words == 7 && inst[3] == helper.fn_id) {
                out.extend_from_slice(inst);
                continue;
            }
            sites += 1;
            let site = u32::try_from(sites)
                .unwrap_or(u32::MAX)
                .min(crate::rt_control::FVA_SAMPLE_SITE_MAX);
            if sites <= MAX_LOGGED_VA_SITES {
                let bytes = self
                    .u32_consts
                    .iter()
                    .find_map(|(&value, &id)| (id == inst[5]).then_some(value))
                    .unwrap_or(0);
                let direction = if inst[6] == helper.c_bool_true {
                    'w'
                } else {
                    'r'
                };
                listed.push(format!("{sites}:{direction}{bytes}@bb{block}"));
            }
            out.push(((words as u32 + 1) << 16) | u32::from(OP_FUNCTION_CALL));
            out.extend_from_slice(&inst[1..]);
            out.push(self.get_u32_const(site));
        }
        out.extend_from_slice(&body[at..]);
        self.b.body = out;
        for line in va_site_lines(
            crate::rt_control::FvaSamplePath::Dxil,
            shader_tag,
            sites,
            &listed,
        ) {
            eprintln!("{line}");
        }
    }

    /// Translate a 64-bit guest VA (`uvec2`) through the shared `DontInline` VA->BDA helper
    /// (when enabled for this module), returning `(translated_bda_uvec2, Option<is_valid_bool>)`.
    ///
    /// - Loads pass `is_write = false` (miss redirects to `zero_sentinel_bda`).
    /// - Stores pass `is_write = true` (miss redirects to `sink_sentinel_bda`).
    /// - Atomics pass `is_write = true` and MUST guard the atomic op with the returned `is_valid`.
    pub(super) fn translate_guest_va_for_access(
        &mut self,
        guest_va: u32,
        access_bytes: u32,
        is_write: bool,
    ) -> (u32, Option<u32>) {
        let Some(helper) = self.va_helper else {
            return (guest_va, None);
        };
        let access_c = self.get_u32_const(access_bytes);
        let write_c = if is_write {
            helper.c_bool_true
        } else {
            self.c_bool_false
        };
        let call_res = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_FUNCTION_CALL,
            &[
                helper.ty_result,
                call_res,
                helper.fn_id,
                guest_va,
                access_c,
                write_c,
            ],
        );
        let host_bda = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_v2u32, host_bda, call_res, 0],
        );
        let is_valid = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_bool, is_valid, call_res, 1],
        );
        self.va_callsite_words = self.va_callsite_words.saturating_add(17);
        (host_bda, Some(is_valid))
    }
}
