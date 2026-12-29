//! Clean-room lowering for console memory/atomic intrinsics, extended
//! `rawBufferLoad`/`rawBufferStore` element types, and LLVM
//! `FUNC_CODE_INST_ATOMICRMW` (record 38) in the DXIL -> SPIR-V 1.6 translator.
//!
//! Kept separate from `dxil.rs` (mirroring `dxil_ops.rs`) so `dxil.rs` stays
//! minimal. Uses only pure Vulkan 1.3 core atomics and
//! `SPV_KHR_physical_storage_buffer` — zero `Int64`, `Float16`, `Int16`,
//! `Int8`, `Float64`, or `SPV_EXT_shader_atomic_float_min_max`.

use std::cell::Cell;
use std::collections::HashMap;

use crate::dxbc::SpvBuilder;
use crate::dxil::{
    DxilAggElem, DxilModule, DxilVal, LlvmConst, LlvmFunction, LlvmInst, LlvmType,
    MEM_ACCESS_ALIGNED, OP_ATOMIC_AND, OP_ATOMIC_COMPARE_EXCHANGE, OP_ATOMIC_EXCHANGE,
    OP_ATOMIC_I_ADD, OP_ATOMIC_OR, OP_ATOMIC_S_MAX, OP_ATOMIC_S_MIN, OP_ATOMIC_U_MAX,
    OP_ATOMIC_U_MIN, OP_ATOMIC_XOR, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BRANCH,
    OP_BRANCH_CONDITIONAL, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_EXT_INST,
    OP_F_ORD_GREATER_THAN, OP_F_ORD_LESS_THAN, OP_FUNCTION_CALL, OP_I_ADD, OP_I_ADD_CARRY,
    OP_I_EQUAL, OP_I_SUB, OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_OR, OP_LOOP_MERGE, OP_PHI,
    OP_SELECT, OP_SELECTION_MERGE, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, OP_STORE,
    OP_TYPE_STRUCT, OP_U_LESS_THAN_EQUAL, OP_U_MUL_EXTENDED, SpirvScalarTy, llvm_function_type,
    reject_u64_dxop, resolve_dxil_val, types_compatible,
};
use crate::shader::ShaderBridgeError;

// Console memory and global atomic intrinsic names.
pub(crate) const CONSOLE_SCALAR_LOAD_DWORD: &str = "xbox.s_load_dword_with_cache";
pub(crate) const CONSOLE_GLOBAL_STORE_DWORDX3: &str = "xbox.global_store_dwordx3_with_cache";
pub(crate) const CONSOLE_TYPED_LOAD_I32: &str = "xbox.TypedLoad.i32";
pub(crate) const CONSOLE_GLOBAL_ATOMIC_ADD: &str = "xbox.global_atomic_add";
pub(crate) const CONSOLE_GLOBAL_ATOMIC_SUB: &str = "xbox.global_atomic_sub";
pub(crate) const CONSOLE_GLOBAL_ATOMIC_FMAX: &str = "xbox.global_atomic_fmax";
pub(crate) const CONSOLE_GLOBAL_ATOMIC_FMIN: &str = "xbox.global_atomic_fmin";

// SPIR-V opcodes and GLSL.std.450 IDs local to this module.
const OP_IS_NAN: u16 = 156;
const OP_LOGICAL_NOT: u16 = 168;
const OP_NOT: u16 = 200;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_ATOMIC_LOAD: u16 = 227;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;

// SPIR-V Scope and MemorySemantics constants.
const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const MEM_SEM_NONE: u32 = 0x0;
const MEM_SEM_ACQUIRE: u32 = 0x2;
const MEM_SEM_RELEASE: u32 = 0x4;
const MEM_SEM_ACQUIRE_RELEASE: u32 = 0x8;
const MEM_SEM_UNIFORM_MEMORY: u32 = 0x40;
const MEM_SEM_WORKGROUP_MEMORY: u32 = 0x100;

/// Console memory and global atomic intrinsics handled by this module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConsoleMemIntrinsic {
    ScalarLoadDword,
    GlobalStoreDwordX3,
    TypedLoadI32,
    GlobalAtomicAdd,
    GlobalAtomicSub,
    GlobalAtomicFMax,
    GlobalAtomicFMin,
}

/// Classifies a function symbol name if it is a supported console memory/atomic intrinsic.
pub(crate) fn console_mem_kind(name: &str) -> Option<ConsoleMemIntrinsic> {
    match name {
        CONSOLE_SCALAR_LOAD_DWORD => Some(ConsoleMemIntrinsic::ScalarLoadDword),
        CONSOLE_GLOBAL_STORE_DWORDX3 => Some(ConsoleMemIntrinsic::GlobalStoreDwordX3),
        CONSOLE_TYPED_LOAD_I32 => Some(ConsoleMemIntrinsic::TypedLoadI32),
        CONSOLE_GLOBAL_ATOMIC_ADD => Some(ConsoleMemIntrinsic::GlobalAtomicAdd),
        CONSOLE_GLOBAL_ATOMIC_SUB => Some(ConsoleMemIntrinsic::GlobalAtomicSub),
        CONSOLE_GLOBAL_ATOMIC_FMAX => Some(ConsoleMemIntrinsic::GlobalAtomicFMax),
        CONSOLE_GLOBAL_ATOMIC_FMIN => Some(ConsoleMemIntrinsic::GlobalAtomicFMin),
        _ => None,
    }
}

/// Returns `true` if `block` contains any instruction whose lowering may emit
/// mid-block structured control flow (a CAS loop or a PSB bounds-check selection,
/// changing the active SPIR-V block label).
///
/// Tightened so masked-out `rawBufferStore` calls whose constant mask has zero
/// active lanes (`mask & 0xF == 0`) do not trigger unnecessary header splits or
/// continue trampolines.
pub(crate) fn block_may_emit_cas_loop(
    module: &DxilModule,
    func: &LlvmFunction,
    block: &[LlvmInst],
) -> bool {
    let get_const_u32 = |vid: usize| -> Option<u32> {
        func.consts
            .get(&vid)
            .or_else(|| module.global_consts.get(&vid))
            .and_then(|c| match c {
                LlvmConst::Int(_, v) => Some(*v as u32),
                LlvmConst::Null(_) => Some(0),
                _ => None,
            })
    };
    block.iter().any(|inst| match inst {
        LlvmInst::AtomicRmw { op_code, ptr, .. } => {
            if *op_code == AtomicRmwOp::Nand as u64 {
                return true;
            }
            // Non-TGSM global `atomicrmw` emits a VA-table validity selection guard.
            !module.is_tgsm_ptr(func, *ptr)
        }
        LlvmInst::Call { callee, args, .. } => {
            let cname = module.function_name(*callee).unwrap_or("");
            if matches!(
                console_mem_kind(cname),
                Some(
                    ConsoleMemIntrinsic::GlobalAtomicAdd
                        | ConsoleMemIntrinsic::GlobalAtomicSub
                        | ConsoleMemIntrinsic::GlobalAtomicFMax
                        | ConsoleMemIntrinsic::GlobalAtomicFMin
                        | ConsoleMemIntrinsic::TypedLoadI32
                )
            ) {
                return true;
            }
            if cname.starts_with("dx.op.rawBufferStore.") {
                return match args.get(8).and_then(|&a| get_const_u32(a)) {
                    Some(m) => (m & 0xF) != 0,
                    None => true,
                };
            }
            if cname.starts_with("dx.op.bufferLoad.")
                || cname.starts_with("dx.op.bufferStore.")
                || cname.starts_with("dx.op.rawBufferLoad.")
                || cname.starts_with("dx.op.atomicBinOp.")
                || cname.starts_with("dx.op.atomicCompareExchange.")
                || cname.starts_with("dx.op.cbufferLoadLegacy.")
            {
                return true;
            }
            false
        }
        _ => false,
    })
}

/// Computes `lhs * rhs` in `u32` along with an `i1` flag that is `true` iff the
/// product did not overflow 32 bits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_u32_mul_checked(
    b: &mut SpvBuilder,
    ty_bool: u32,
    ty_u32: u32,
    carry_ty: u32,
    c_u32_0: u32,
    lhs: u32,
    rhs: u32,
) -> (u32, u32) {
    let prod = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_U_MUL_EXTENDED, &[carry_ty, prod, lhs, rhs]);
    let lo = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, lo, prod, 0]);
    let hi = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, hi, prod, 1]);
    let ok = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_EQUAL, &[ty_bool, ok, hi, c_u32_0]);
    (lo, ok)
}

/// Computes `lhs + rhs` in `u32` along with an `i1` flag that is `true` iff the
/// sum did not overflow 32 bits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_u32_add_checked(
    b: &mut SpvBuilder,
    ty_bool: u32,
    ty_u32: u32,
    carry_ty: u32,
    c_u32_0: u32,
    lhs: u32,
    rhs: u32,
) -> (u32, u32) {
    let sum = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_ADD_CARRY, &[carry_ty, sum, lhs, rhs]);
    let lo = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, lo, sum, 0]);
    let carry = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, carry, sum, 1]);
    let ok = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_EQUAL, &[ty_bool, ok, carry, c_u32_0]);
    (lo, ok)
}

/// Adds a 32-bit unsigned offset to a `(lo, hi)` `uvec2` base address without
/// borrowing a full emitter context.
pub(crate) fn add_u64_offset_raw(
    b: &mut SpvBuilder,
    ty_u32: u32,
    ty_v2u32: u32,
    carry_ty: u32,
    base_uvec2: u32,
    offset_id: u32,
) -> u32 {
    let lo = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[ty_u32, lo, base_uvec2, 0],
    );
    let hi = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[ty_u32, hi, base_uvec2, 1],
    );
    let sum = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_ADD_CARRY, &[carry_ty, sum, lo, offset_id]);
    let new_lo = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, new_lo, sum, 0]);
    let carry = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_u32, carry, sum, 1]);
    let new_hi = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_I_ADD, &[ty_u32, new_hi, hi, carry]);
    let out = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[ty_v2u32, out, new_lo, new_hi],
    );
    out
}

/// Emits the overflow-safe unsigned bounds condition:
/// `access_bytes <= byte_size && byte_off <= byte_size - access_bytes`,
/// optionally conjoined with `extra_in_bounds` (e.g. no offset-math overflow).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_bounds_check_cond(
    b: &mut SpvBuilder,
    ty_bool: u32,
    ty_u32: u32,
    byte_size: u32,
    byte_off: u32,
    access_bytes: u32,
    extra_in_bounds: Option<u32>,
) -> u32 {
    let fits_size = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_U_LESS_THAN_EQUAL,
        &[ty_bool, fits_size, access_bytes, byte_size],
    );
    let max_off = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_I_SUB,
        &[ty_u32, max_off, byte_size, access_bytes],
    );
    let off_ok = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_U_LESS_THAN_EQUAL,
        &[ty_bool, off_ok, byte_off, max_off],
    );
    let base_ok = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_LOGICAL_AND,
        &[ty_bool, base_ok, fits_size, off_ok],
    );
    if let Some(extra) = extra_in_bounds {
        let combined = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_LOGICAL_AND,
            &[ty_bool, combined, base_ok, extra],
        );
        combined
    } else {
        base_ok
    }
}

/// Opens a structured `OpSelectionMerge` + `OpBranchConditional` guarding a
/// single `then` region whose false edge skips straight to `merge_lbl`.
/// Returns `(pre_lbl, merge_lbl)`.
pub(crate) fn emit_selection_begin(
    b: &mut SpvBuilder,
    cur_block_lbl: &mut u32,
    cond_id: u32,
) -> (u32, u32) {
    let pre_lbl = *cur_block_lbl;
    let then_lbl = b.alloc();
    let merge_lbl = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
    SpvBuilder::emit(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[cond_id, then_lbl, merge_lbl],
    );
    SpvBuilder::emit(&mut b.body, OP_LABEL, &[then_lbl]);
    *cur_block_lbl = then_lbl;
    (pre_lbl, merge_lbl)
}

/// Closes a void guarded region opened by [`emit_selection_begin`].
pub(crate) fn emit_selection_end_void(b: &mut SpvBuilder, cur_block_lbl: &mut u32, merge_lbl: u32) {
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[merge_lbl]);
    SpvBuilder::emit(&mut b.body, OP_LABEL, &[merge_lbl]);
    *cur_block_lbl = merge_lbl;
}

/// Emits a structured `OpSelectionMerge` + `OpBranchConditional` that executes
/// `emit_then` only when `cond_id` is true (skipping it when out of bounds).
pub(crate) fn emit_psb_guarded_void(
    b: &mut SpvBuilder,
    cur_block_lbl: &mut u32,
    cond_id: u32,
    emit_then: impl FnOnce(&mut SpvBuilder, &mut u32),
) {
    let (_, merge_lbl) = emit_selection_begin(b, cur_block_lbl, cond_id);
    emit_then(b, cur_block_lbl);
    emit_selection_end_void(b, cur_block_lbl, merge_lbl);
}

/// Emits a structured `OpSelectionMerge` + `OpBranchConditional` + `OpPhi` that
/// evaluates `emit_then` only when `cond_id` is true and yields `default_id`
/// otherwise (never evaluating faulting loads or atomics out of bounds).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_psb_guarded_value(
    b: &mut SpvBuilder,
    cur_block_lbl: &mut u32,
    cond_id: u32,
    val_ty: u32,
    default_id: u32,
    emit_then: impl FnOnce(&mut SpvBuilder, &mut u32) -> u32,
) -> u32 {
    let (pre_lbl, merge_lbl) = emit_selection_begin(b, cur_block_lbl, cond_id);
    let then_val = emit_then(b, cur_block_lbl);
    let then_exit_lbl = *cur_block_lbl;
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[merge_lbl]);
    SpvBuilder::emit(&mut b.body, OP_LABEL, &[merge_lbl]);
    *cur_block_lbl = merge_lbl;
    let merged = b.alloc();
    SpvBuilder::emit(
        &mut b.body,
        OP_PHI,
        &[val_ty, merged, then_val, then_exit_lbl, default_id, pre_lbl],
    );
    merged
}

/// Explicit element-type allowlist for `dx.op.rawBufferLoad` (139) and
/// `dx.op.rawBufferStore` (140).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RawBufferElemTy {
    U32,
    F32,
    I64,
    U16,
    I16,
    F16,
    U8,
    I8,
}

impl RawBufferElemTy {
    /// Parses a `dx.op.rawBuffer{Load,Store}.<suffix>` symbol suffix.
    pub(crate) fn from_symbol(cname: &str) -> Option<Self> {
        if cname.ends_with(".i32") || cname.ends_with(".u32") {
            Some(Self::U32)
        } else if cname.ends_with(".f32") {
            Some(Self::F32)
        } else if cname.ends_with(".i64") {
            Some(Self::I64)
        } else if cname.ends_with(".u16") {
            Some(Self::U16)
        } else if cname.ends_with(".i16") {
            Some(Self::I16)
        } else if cname.ends_with(".f16") {
            Some(Self::F16)
        } else if cname.ends_with(".u8") {
            Some(Self::U8)
        } else if cname.ends_with(".i8") {
            Some(Self::I8)
        } else {
            None
        }
    }

    /// Minimum non-zero power-of-two alignment required for extended element types.
    /// Returns `None` for 32-bit types (preserving legacy behavior).
    pub(crate) const fn min_align(self) -> Option<i64> {
        match self {
            Self::I64 => Some(4),
            Self::U16 | Self::I16 | Self::F16 => Some(2),
            Self::U8 | Self::I8 => Some(1),
            Self::U32 | Self::F32 => None,
        }
    }
}

/// Shared audit helper for `dx.op.rawBufferLoad` (139) and `dx.op.rawBufferStore` (140).
/// Keeps scanner/audit acceptance strictly in sync with `emit_dxil_spirv`.
///
/// `get_const_align` returns:
/// - `Some(None)` for `undef` / `null`
/// - `Some(Some(v))` for an integer constant `v`
/// - `None` for non-constant/dynamic operands
pub(crate) fn audit_raw_buffer_variant(
    is_store: bool,
    cname: &str,
    args: &[usize],
    get_const_u32: impl Fn(usize) -> Option<u32>,
    get_const_align: impl Fn(usize) -> Option<Option<u32>>,
    is_undef_or_null: impl Fn(usize) -> bool,
) -> Option<&'static str> {
    let Some(elem_ty) = RawBufferElemTy::from_symbol(cname) else {
        return Some("unsupported_elem_type");
    };
    let (mask_idx, align_idx) = if is_store { (8, 9) } else { (4, 5) };
    let is_legacy_32 = matches!(elem_ty, RawBufferElemTy::U32 | RawBufferElemTy::F32);
    match args.get(mask_idx).and_then(|&a| get_const_u32(a)) {
        Some(mask) if mask > 0xF => {
            return Some(if matches!(elem_ty, RawBufferElemTy::I64) {
                "i64_mask_gt_0xf"
            } else {
                "mask_gt_0xf"
            });
        }
        None if !is_legacy_32 => {
            return Some(if matches!(elem_ty, RawBufferElemTy::I64) {
                "i64_mask_gt_0xf"
            } else {
                "non_const_mask"
            });
        }
        _ => {}
    }
    if let Some(min_align) = elem_ty.min_align()
        && let Some(&align_vid) = args.get(align_idx)
    {
        match get_const_align(align_vid) {
            Some(None) => {}
            Some(Some(align)) => {
                if align != 0 && ((align as i64) < min_align || !align.is_power_of_two()) {
                    return Some(if matches!(elem_ty, RawBufferElemTy::I64) {
                        "i64_bad_alignment"
                    } else {
                        "bad_alignment"
                    });
                }
            }
            None => {
                return Some(if matches!(elem_ty, RawBufferElemTy::I64) {
                    "i64_bad_alignment"
                } else {
                    "bad_alignment"
                });
            }
        }
    }
    // Reject statically known odd byte offsets on 16-bit rawBuffer elements.
    if matches!(
        elem_ty,
        RawBufferElemTy::U16 | RawBufferElemTy::I16 | RawBufferElemTy::F16
    ) && let Some(&idx_vid) = args.get(2)
        && let Some(idx_const) = get_const_u32(idx_vid)
    {
        let elem_off_const = match args.get(3).copied() {
            None => Some(0u32),
            Some(ev) if is_undef_or_null(ev) => Some(0u32),
            Some(ev) => get_const_u32(ev),
        };
        if let Some(eo) = elem_off_const
            && (idx_const.wrapping_add(eo) & 1) != 0
        {
            return Some("bad_alignment");
        }
    }
    None
}

/// LLVM 3.7 `RMWOperations` enum for `FUNC_CODE_INST_ATOMICRMW` (record 38).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AtomicRmwOp {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Nand = 4,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

impl AtomicRmwOp {
    /// Decodes a raw LLVM `RMWOperations` integer code.
    pub(crate) const fn from_u64(code: u64) -> Option<Self> {
        match code {
            0 => Some(Self::Xchg),
            1 => Some(Self::Add),
            2 => Some(Self::Sub),
            3 => Some(Self::And),
            4 => Some(Self::Nand),
            5 => Some(Self::Or),
            6 => Some(Self::Xor),
            7 => Some(Self::Max),
            8 => Some(Self::Min),
            9 => Some(Self::UMax),
            10 => Some(Self::UMin),
            _ => None,
        }
    }
}

/// SPIR-V type and constant IDs shared across console memory/atomic emitters.
#[derive(Clone, Copy)]
pub(crate) struct ConsoleMemTypes {
    pub(crate) ty_bool: u32,
    pub(crate) ty_u32: u32,
    pub(crate) ty_i32: u32,
    pub(crate) ty_f32: u32,
    pub(crate) ty_v2u32: u32,
    pub(crate) ty_v2f32: u32,
    pub(crate) ptr_psb_u32: u32,
    pub(crate) ptr_psb_f32: u32,
    pub(crate) glsl_ext: u32,
    pub(crate) c_u32_0: u32,
    pub(crate) c_i32_0: u32,
    pub(crate) c_f32_0: u32,
    pub(crate) c_v2u32_0: u32,
    pub(crate) c_bool_false: u32,
    pub(crate) c_bool_true: u32,
    /// Optional `(va_translate_fn_id, ty_va_result)` shared `DontInline` VA->BDA helper (`#934`).
    pub(crate) va_translate: Option<(u32, u32)>,
    pub(crate) use_psb64: bool,
}

/// Mutable emitter context passed from `emit_dxil_spirv` into this module.
pub(crate) struct ConsoleMemCtx<'a> {
    pub(crate) b: &'a mut SpvBuilder,
    pub(crate) vals: &'a mut HashMap<usize, DxilVal>,
    pub(crate) u32_consts: &'a mut HashMap<u32, u32>,
    pub(crate) i32_consts: &'a mut HashMap<i32, u32>,
    pub(crate) f32_consts: &'a mut HashMap<u32, u32>,
    pub(crate) u64_consts: &'a mut HashMap<u64, u32>,
    pub(crate) ty_carry_struct: &'a Cell<Option<u32>>,
    pub(crate) cur_block_lbl: &'a mut u32,
    pub(crate) module: &'a DxilModule,
    pub(crate) func: &'a LlvmFunction,
    pub(crate) types: ConsoleMemTypes,
    pub(crate) op_types: &'a crate::dxil_ops::DxilOpTypes,
    /// Memory operand of the handle being accessed ([`DxilVal::mem_access`]). Accesses by guest
    /// address carry no cache policy and stay [`MEM_ACCESS_ALIGNED`].
    pub(crate) handle_access: u32,
}

impl ConsoleMemCtx<'_> {
    fn get_u32_const(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            id
        } else {
            let id = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_CONSTANT,
                &[self.types.ty_u32, id, val],
            );
            self.u32_consts.insert(val, id);
            id
        }
    }

    fn resolve(&mut self, vid: usize) -> Result<DxilVal, ShaderBridgeError> {
        resolve_dxil_val(
            self.module,
            self.func,
            vid,
            self.vals,
            self.b,
            self.op_types,
            self.u32_consts,
            self.i32_consts,
            self.f32_consts,
            self.u64_consts,
        )
    }

    fn ensure_carry_struct(&mut self) -> u32 {
        if let Some(id) = self.ty_carry_struct.get() {
            return id;
        }
        let id = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.types_consts,
            OP_TYPE_STRUCT,
            &[id, self.types.ty_u32, self.types.ty_u32],
        );
        self.ty_carry_struct.set(Some(id));
        id
    }

    fn add_u64_offset(&mut self, base_uvec2: u32, offset_id: u32) -> u32 {
        let carry_ty = self.ensure_carry_struct();
        let lo = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.types.ty_u32, lo, base_uvec2, 0],
        );
        let hi = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.types.ty_u32, hi, base_uvec2, 1],
        );
        let sum = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_I_ADD_CARRY,
            &[carry_ty, sum, lo, offset_id],
        );
        let new_lo = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.types.ty_u32, new_lo, sum, 0],
        );
        let carry = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.types.ty_u32, carry, sum, 1],
        );
        let new_hi = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_I_ADD,
            &[self.types.ty_u32, new_hi, hi, carry],
        );
        let out = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_CONSTRUCT,
            &[self.types.ty_v2u32, out, new_lo, new_hi],
        );
        out
    }

    fn coerce_32bit(
        &mut self,
        val: u32,
        from: SpirvScalarTy,
        to: SpirvScalarTy,
    ) -> Result<u32, ShaderBridgeError> {
        if from == to {
            return Ok(val);
        }
        let target_ty = match to {
            SpirvScalarTy::I32 => self.types.ty_i32,
            SpirvScalarTy::U32 => self.types.ty_u32,
            SpirvScalarTy::F32 => self.types.ty_f32,
            _ => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported scalar bitcast in DXIL",
                ));
            }
        };
        match (from, to) {
            (SpirvScalarTy::I32, SpirvScalarTy::U32)
            | (SpirvScalarTy::U32, SpirvScalarTy::I32)
            | (SpirvScalarTy::F32, SpirvScalarTy::U32)
            | (SpirvScalarTy::F32, SpirvScalarTy::I32)
            | (SpirvScalarTy::U32, SpirvScalarTy::F32)
            | (SpirvScalarTy::I32, SpirvScalarTy::F32) => {
                let out = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_BITCAST, &[target_ty, out, val]);
                Ok(out)
            }
            _ => Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported scalar bitcast in DXIL",
            )),
        }
    }

    fn get_const_u32(&self, vid: usize) -> Option<u32> {
        self.func
            .consts
            .get(&vid)
            .or_else(|| self.module.global_consts.get(&vid))
            .and_then(|c| match c {
                LlvmConst::Int(_, v) => Some(*v as u32),
                LlvmConst::Null(_) => Some(0),
                _ => None,
            })
    }

    fn check_raw_align(
        &self,
        args: &[usize],
        align_idx: usize,
        min_align: i64,
        err_msg: &'static str,
    ) -> Result<(), ShaderBridgeError> {
        if let Some(&align_vid) = args.get(align_idx) {
            let align_const = self
                .func
                .consts
                .get(&align_vid)
                .or_else(|| self.module.global_consts.get(&align_vid));
            match align_const {
                Some(LlvmConst::Undef(_)) | Some(LlvmConst::Null(_)) => {}
                Some(LlvmConst::Int(_, v)) => {
                    let ok = *v == 0
                        || (*v >= min_align && u32::try_from(*v).is_ok_and(u32::is_power_of_two));
                    if !ok {
                        return Err(ShaderBridgeError::UnsupportedDxil(err_msg));
                    }
                }
                _ => return Err(ShaderBridgeError::UnsupportedDxil(err_msg)),
            }
        }
        Ok(())
    }

    fn check_raw_u16_static_offset(
        &self,
        args: &[usize],
        err_msg: &'static str,
    ) -> Result<(), ShaderBridgeError> {
        if let Some(&idx_vid) = args.get(2)
            && let Some(idx_const) = self.get_const_u32(idx_vid)
        {
            let elem_off_const = match args.get(3).copied() {
                None => Some(0u32),
                Some(ev) => match self
                    .func
                    .consts
                    .get(&ev)
                    .or_else(|| self.module.global_consts.get(&ev))
                {
                    Some(LlvmConst::Undef(_)) | Some(LlvmConst::Null(_)) => Some(0u32),
                    Some(LlvmConst::Int(_, v)) => Some(*v as u32),
                    _ => None,
                },
            };
            if let Some(eo) = elem_off_const
                && (idx_const.wrapping_add(eo) & 1) != 0
            {
                return Err(ShaderBridgeError::UnsupportedDxil(err_msg));
            }
        }
        Ok(())
    }

    fn emit_psb_ptr_u32(&mut self, addr_uvec2: u32) -> u32 {
        let ptr = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_BITCAST,
            &[self.types.ptr_psb_u32, ptr, addr_uvec2],
        );
        ptr
    }

    fn translate_guest_va(
        &mut self,
        guest_va: u32,
        access_bytes: u32,
        is_write: bool,
    ) -> (u32, Option<u32>) {
        let Some((va_fn_id, ty_va_result)) = self.types.va_translate else {
            return (guest_va, None);
        };
        let access_c = self.get_u32_const(access_bytes);
        let write_c = if is_write {
            self.types.c_bool_true
        } else {
            self.types.c_bool_false
        };
        let call_res = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_FUNCTION_CALL,
            &[
                ty_va_result,
                call_res,
                va_fn_id,
                guest_va,
                access_c,
                write_c,
            ],
        );
        let host_bda = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.types.ty_v2u32, host_bda, call_res, 0],
        );
        let is_valid = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.types.ty_bool, is_valid, call_res, 1],
        );
        (host_bda, Some(is_valid))
    }
}

fn is_handle_ty(module: &DxilModule, tid: usize) -> bool {
    match module.types.get(tid) {
        Some(LlvmType::Opaque) => true,
        Some(LlvmType::Struct(fields)) if fields.len() == 1 => matches!(
            module.types.get(fields[0]),
            Some(LlvmType::Pointer(inner))
                if matches!(module.types.get(*inner), Some(LlvmType::Integer(8)))
        ),
        _ => false,
    }
}

/// Validates a call to a classified console memory/atomic intrinsic.
///
/// Verified exact signatures:
/// - `xbox.s_load_dword_with_cache`: `i32(i32, i64, i32, i32)`
/// - `xbox.global_store_dwordx3_with_cache`: `void(i32, i64, { i32, i32, i32 }, i32, i32)`
/// - `xbox.TypedLoad.i32`: `{ i32, i32, i32, i32, i32 }(i32, %dx.types.Handle, i32, i32)`
/// - `xbox.global_atomic_add`: `i32(i32, i64, i32)`
/// - `xbox.global_atomic_sub`: `i32(i32, i64, i32)`
/// - `xbox.global_atomic_fmax`: `float(i32, i64, float)`
/// - `xbox.global_atomic_fmin`: `float(i32, i64, float)`
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_console_mem_call(
    module: &DxilModule,
    caller: &LlvmFunction,
    res_id: usize,
    call_ty: usize,
    fnty: Option<usize>,
    args: &[usize],
    callee_idx: usize,
    kind: ConsoleMemIntrinsic,
) -> Result<(), ShaderBridgeError> {
    let callee_fn = module
        .functions
        .get(callee_idx)
        .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
    if !callee_fn.is_proto || !callee_fn.blocks.is_empty() {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "defined console intrinsic in DXIL",
        ));
    }
    let (ret, params, vararg) = llvm_function_type(module, callee_fn.ty_id)?;
    if vararg {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "varargs function call in DXIL",
        ));
    }
    if let Some(fid) = fnty {
        let (fret, fparams, fvararg) = llvm_function_type(module, fid)?;
        if module.types.get(fret).is_none()
            || fparams.iter().any(|&p| module.types.get(p).is_none())
        {
            return Err(ShaderBridgeError::Malformed(
                "missing DXIL type in callable signature",
            ));
        }
        if fvararg {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "varargs function call in DXIL",
            ));
        }
        if !types_compatible(module, fret, ret)
            || fparams.len() != params.len()
            || fparams
                .iter()
                .zip(params.iter())
                .any(|(&a, &b)| !types_compatible(module, a, b))
        {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported console intrinsic signature in DXIL",
            ));
        }
    }

    let is_void = |tid: usize| matches!(module.types.get(tid), Some(LlvmType::Void));
    let is_i32 = |tid: usize| matches!(module.types.get(tid), Some(LlvmType::Integer(32)));
    let is_i64 = |tid: usize| matches!(module.types.get(tid), Some(LlvmType::Integer(64)));
    let is_f32 = |tid: usize| matches!(module.types.get(tid), Some(LlvmType::Float));
    let is_i32_struct = |tid: usize, n: usize| {
        matches!(
            module.types.get(tid),
            Some(LlvmType::Struct(fields)) if fields.len() == n && fields.iter().all(|&ft| is_i32(ft))
        )
    };
    let bad_sig = || {
        Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ))
    };

    match kind {
        ConsoleMemIntrinsic::ScalarLoadDword => {
            if res_id == usize::MAX || !is_i32(ret) || !is_i32(call_ty) {
                return bad_sig();
            }
            if params.len() != 4 || args.len() != 4 {
                return bad_sig();
            }
            if !is_i32(params[0]) || !is_i64(params[1]) || !is_i32(params[2]) || !is_i32(params[3])
            {
                return bad_sig();
            }
        }
        ConsoleMemIntrinsic::GlobalStoreDwordX3 => {
            if res_id != usize::MAX || !is_void(ret) || !is_void(call_ty) {
                return bad_sig();
            }
            if params.len() != 5 || args.len() != 5 {
                return bad_sig();
            }
            if !is_i32(params[0])
                || !is_i64(params[1])
                || !is_i32_struct(params[2], 3)
                || !is_i32(params[3])
                || !is_i32(params[4])
            {
                return bad_sig();
            }
        }
        ConsoleMemIntrinsic::TypedLoadI32 => {
            if res_id == usize::MAX || !is_i32_struct(ret, 5) || !is_i32_struct(call_ty, 5) {
                return bad_sig();
            }
            if params.len() != 4 || args.len() != 4 {
                return bad_sig();
            }
            if !is_i32(params[0])
                || !is_handle_ty(module, params[1])
                || !is_i32(params[2])
                || !is_i32(params[3])
            {
                return bad_sig();
            }
        }
        ConsoleMemIntrinsic::GlobalAtomicAdd | ConsoleMemIntrinsic::GlobalAtomicSub => {
            if res_id == usize::MAX || !is_i32(ret) || !is_i32(call_ty) {
                return bad_sig();
            }
            if params.len() != 3 || args.len() != 3 {
                return bad_sig();
            }
            if !is_i32(params[0]) || !is_i64(params[1]) || !is_i32(params[2]) {
                return bad_sig();
            }
        }
        ConsoleMemIntrinsic::GlobalAtomicFMax | ConsoleMemIntrinsic::GlobalAtomicFMin => {
            if res_id == usize::MAX || !is_f32(ret) || !is_f32(call_ty) {
                return bad_sig();
            }
            if params.len() != 3 || args.len() != 3 {
                return bad_sig();
            }
            if !is_i32(params[0]) || !is_i64(params[1]) || !is_f32(params[2]) {
                return bad_sig();
            }
        }
    }

    for (&arg, &param) in args.iter().zip(params.iter()) {
        let Some(&arg_ty) = caller.val_types.get(arg) else {
            return Err(ShaderBridgeError::Malformed(
                "missing call argument type in DXIL",
            ));
        };
        if !types_compatible(module, arg_ty, param) {
            return bad_sig();
        }
    }
    Ok(())
}

/// Emits a structured 4-block `OpAtomicCompareExchange` loop computing
/// `desired` from `expected` via `compute_desired`.
///
/// Updates `ctx.cur_block_lbl` to `%loop_merge` and returns `%old_bits` (`u32`).
/// Uses pure Vulkan 1.3 core instructions — zero float-atomic extensions.
/// When `skip_if_unchanged` is `false` (required for Release/AcqRel/SeqCst
/// `atomicrmw nand`), the CAS is always executed so release ordering is preserved.
#[allow(clippy::too_many_arguments)]
fn emit_cas_loop(
    ctx: &mut ConsoleMemCtx<'_>,
    ptr: u32,
    val_ty: u32,
    scope: u32,
    eq_sem: u32,
    uneq_sem: u32,
    skip_if_unchanged: bool,
    compute_desired: impl FnOnce(&mut ConsoleMemCtx<'_>, u32) -> u32,
) -> u32 {
    // OpAtomicLoad forbids Release / AcquireRelease semantics.
    let load_sem = uneq_sem;
    let scope_id = ctx.get_u32_const(scope);
    let eq_sem_id = ctx.get_u32_const(eq_sem);
    let uneq_sem_id = ctx.get_u32_const(uneq_sem);
    let load_sem_id = ctx.get_u32_const(load_sem);

    let pre_lbl = *ctx.cur_block_lbl;
    let hdr_lbl = ctx.b.alloc();
    let body_lbl = ctx.b.alloc();
    let cont_lbl = ctx.b.alloc();
    let merge_lbl = ctx.b.alloc();

    let init = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_ATOMIC_LOAD,
        &[val_ty, init, ptr, scope_id, load_sem_id],
    );
    SpvBuilder::emit(&mut ctx.b.body, OP_BRANCH, &[hdr_lbl]);

    // %loop_hdr
    SpvBuilder::emit(&mut ctx.b.body, OP_LABEL, &[hdr_lbl]);
    let expected = ctx.b.alloc();
    let observed = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_PHI,
        &[val_ty, expected, init, pre_lbl, observed, cont_lbl],
    );
    let desired = compute_desired(ctx, expected);
    if skip_if_unchanged {
        let no_change = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_I_EQUAL,
            &[ctx.types.ty_bool, no_change, desired, expected],
        );
        SpvBuilder::emit(&mut ctx.b.body, OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_BRANCH_CONDITIONAL,
            &[no_change, merge_lbl, body_lbl],
        );
    } else {
        SpvBuilder::emit(&mut ctx.b.body, OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
        SpvBuilder::emit(&mut ctx.b.body, OP_BRANCH, &[body_lbl]);
    }

    // %loop_body
    SpvBuilder::emit(&mut ctx.b.body, OP_LABEL, &[body_lbl]);
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_ATOMIC_COMPARE_EXCHANGE,
        &[
            val_ty,
            observed,
            ptr,
            scope_id,
            eq_sem_id,
            uneq_sem_id,
            desired,
            expected,
        ],
    );
    let succeeded = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_I_EQUAL,
        &[ctx.types.ty_bool, succeeded, observed, expected],
    );
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BRANCH_CONDITIONAL,
        &[succeeded, merge_lbl, cont_lbl],
    );

    // %loop_cont
    SpvBuilder::emit(&mut ctx.b.body, OP_LABEL, &[cont_lbl]);
    SpvBuilder::emit(&mut ctx.b.body, OP_BRANCH, &[hdr_lbl]);

    // %loop_merge
    SpvBuilder::emit(&mut ctx.b.body, OP_LABEL, &[merge_lbl]);
    *ctx.cur_block_lbl = merge_lbl;
    if skip_if_unchanged {
        let old_bits = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_PHI,
            &[val_ty, old_bits, expected, hdr_lbl, observed, body_lbl],
        );
        old_bits
    } else {
        observed
    }
}

/// Emits a race-free masked sub-dword update into a 4-byte aligned `u32` word
/// via `emit_cas_loop_u32`.
fn emit_cas_masked_update_u32(
    ctx: &mut ConsoleMemCtx<'_>,
    ptr: u32,
    shift_bits: u32,
    width_mask: u32,
    new_bits: u32,
) {
    let width_mask_id = ctx.get_u32_const(width_mask);
    let masked_new = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_AND,
        &[ctx.types.ty_u32, masked_new, new_bits, width_mask_id],
    );
    let shifted_new = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_SHIFT_LEFT_LOGICAL,
        &[ctx.types.ty_u32, shifted_new, masked_new, shift_bits],
    );
    let shifted_mask = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_SHIFT_LEFT_LOGICAL,
        &[ctx.types.ty_u32, shifted_mask, width_mask_id, shift_bits],
    );
    let clear_mask = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_NOT,
        &[ctx.types.ty_u32, clear_mask, shifted_mask],
    );
    let ty_u32 = ctx.types.ty_u32;
    emit_cas_loop(
        ctx,
        ptr,
        ty_u32,
        SCOPE_DEVICE,
        MEM_SEM_NONE,
        MEM_SEM_NONE,
        true,
        |c, expected| {
            let kept = c.b.alloc();
            SpvBuilder::emit(
                &mut c.b.body,
                OP_BITWISE_AND,
                &[c.types.ty_u32, kept, expected, clear_mask],
            );
            let desired = c.b.alloc();
            SpvBuilder::emit(
                &mut c.b.body,
                OP_BITWISE_OR,
                &[c.types.ty_u32, desired, kept, shifted_new],
            );
            desired
        },
    );
}

/// Emits a pure Vulkan 1.3 core `fmaxNum`/`fminNum` CAS loop on a `ptr_psb_u32`
/// pointer. Zero `SPV_EXT_shader_atomic_float_min_max`.
fn emit_cas_fminmax_u32(ctx: &mut ConsoleMemCtx<'_>, ptr: u32, op_f: u32, is_max: bool) -> u32 {
    let op_bits = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITCAST,
        &[ctx.types.ty_u32, op_bits, op_f],
    );
    let pos_zero = ctx.get_u32_const(0x0000_0000);
    let neg_zero = ctx.get_u32_const(0x8000_0000);
    let op_is_nan = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_IS_NAN,
        &[ctx.types.ty_bool, op_is_nan, op_f],
    );
    let not_op_nan = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_LOGICAL_NOT,
        &[ctx.types.ty_bool, not_op_nan, op_is_nan],
    );
    let (sz_exp_want, sz_op_want) = if is_max {
        (neg_zero, pos_zero)
    } else {
        (pos_zero, neg_zero)
    };
    let op_is_sz_want = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_I_EQUAL,
        &[ctx.types.ty_bool, op_is_sz_want, op_bits, sz_op_want],
    );
    let cmp_op = if is_max {
        OP_F_ORD_GREATER_THAN
    } else {
        OP_F_ORD_LESS_THAN
    };
    let ty_u32 = ctx.types.ty_u32;
    let old_bits = emit_cas_loop(
        ctx,
        ptr,
        ty_u32,
        SCOPE_DEVICE,
        MEM_SEM_NONE,
        MEM_SEM_NONE,
        true,
        |c, expected| {
            let cur_f = c.b.alloc();
            SpvBuilder::emit(
                &mut c.b.body,
                OP_BITCAST,
                &[c.types.ty_f32, cur_f, expected],
            );
            let better = c.b.alloc();
            SpvBuilder::emit(
                &mut c.b.body,
                cmp_op,
                &[c.types.ty_bool, better, op_f, cur_f],
            );
            let cur_nan = c.b.alloc();
            SpvBuilder::emit(&mut c.b.body, OP_IS_NAN, &[c.types.ty_bool, cur_nan, cur_f]);
            let replace_nan = c.b.alloc();
            SpvBuilder::emit(
                &mut c.b.body,
                OP_LOGICAL_AND,
                &[c.types.ty_bool, replace_nan, cur_nan, not_op_nan],
            );
            let cur_is_sz_want = c.b.alloc();
            SpvBuilder::emit(
                &mut c.b.body,
                OP_I_EQUAL,
                &[c.types.ty_bool, cur_is_sz_want, expected, sz_exp_want],
            );
            let sz_fix = c.b.alloc();
            SpvBuilder::emit(
                &mut c.b.body,
                OP_LOGICAL_AND,
                &[c.types.ty_bool, sz_fix, cur_is_sz_want, op_is_sz_want],
            );
            let better_or_nan = c.b.alloc();
            SpvBuilder::emit(
                &mut c.b.body,
                OP_LOGICAL_OR,
                &[c.types.ty_bool, better_or_nan, better, replace_nan],
            );
            let take_op = c.b.alloc();
            SpvBuilder::emit(
                &mut c.b.body,
                OP_LOGICAL_OR,
                &[c.types.ty_bool, take_op, better_or_nan, sz_fix],
            );
            let desired_f = c.b.alloc();
            SpvBuilder::emit(
                &mut c.b.body,
                OP_SELECT,
                &[c.types.ty_f32, desired_f, take_op, op_f, cur_f],
            );
            let desired = c.b.alloc();
            SpvBuilder::emit(
                &mut c.b.body,
                OP_BITCAST,
                &[c.types.ty_u32, desired, desired_f],
            );
            desired
        },
    );
    let old_f = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITCAST,
        &[ctx.types.ty_f32, old_f, old_bits],
    );
    old_f
}

/// Lowers any console memory/atomic intrinsic except `TypedLoad.i32` (which
/// additionally needs `base_va` and `handle_stride` from `load_handle_base_va`).
pub(crate) fn emit_console_mem_intrinsic(
    ctx: &mut ConsoleMemCtx<'_>,
    kind: ConsoleMemIntrinsic,
    res_id: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    if !ctx.types.use_psb64 {
        return Err(ShaderBridgeError::Malformed(
            "PSB64 not enabled for console memory intrinsic",
        ));
    }
    match kind {
        ConsoleMemIntrinsic::ScalarLoadDword => {
            if res_id == usize::MAX || args.len() != 4 {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported console intrinsic signature in DXIL",
                ));
            }
            let addr_val = ctx.resolve(args[1])?;
            let DxilVal::Scalar(addr_uvec2, SpirvScalarTy::U64) = addr_val else {
                return Err(ShaderBridgeError::Malformed(
                    "console scalar load address must be i64",
                ));
            };
            let (host_bda, _) = ctx.translate_guest_va(addr_uvec2, 4, false);
            let ptr = ctx.emit_psb_ptr_u32(host_bda);
            let w_u32 = ctx.b.alloc();
            SpvBuilder::emit(
                &mut ctx.b.body,
                OP_LOAD,
                &[ctx.types.ty_u32, w_u32, ptr, MEM_ACCESS_ALIGNED, 4],
            );
            let w_i32 = ctx.b.alloc();
            SpvBuilder::emit(
                &mut ctx.b.body,
                OP_BITCAST,
                &[ctx.types.ty_i32, w_i32, w_u32],
            );
            ctx.vals
                .insert(res_id, DxilVal::Scalar(w_i32, SpirvScalarTy::I32));
            Ok(())
        }
        ConsoleMemIntrinsic::GlobalStoreDwordX3 => {
            if res_id != usize::MAX || args.len() != 5 {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported console intrinsic signature in DXIL",
                ));
            }
            let addr_val = ctx.resolve(args[1])?;
            let DxilVal::Scalar(addr_uvec2, SpirvScalarTy::U64) = addr_val else {
                return Err(ShaderBridgeError::Malformed(
                    "console global store address must be i64",
                ));
            };
            let data_val = ctx.resolve(args[2])?;
            let DxilVal::Aggregate(elems) = data_val else {
                return Err(ShaderBridgeError::Malformed(
                    "console global store dwordx3 data must be 3-field struct",
                ));
            };
            if elems.len() != 3 {
                return Err(ShaderBridgeError::Malformed(
                    "console global store dwordx3 data must be 3-field struct",
                ));
            }
            for (k, elem) in elems.into_iter().enumerate() {
                let DxilAggElem::Scalar(v_id, v_s) = elem else {
                    return Err(ShaderBridgeError::Malformed(
                        "console global store dwordx3 field must be scalar",
                    ));
                };
                let v_u = ctx.coerce_32bit(v_id, v_s, SpirvScalarTy::U32)?;
                let elem_addr = if k == 0 {
                    addr_uvec2
                } else {
                    let off = ctx.get_u32_const((k * 4) as u32);
                    ctx.add_u64_offset(addr_uvec2, off)
                };
                let (host_bda, _) = ctx.translate_guest_va(elem_addr, 4, true);
                let ptr = ctx.emit_psb_ptr_u32(host_bda);
                SpvBuilder::emit(
                    &mut ctx.b.body,
                    OP_STORE,
                    &[ptr, v_u, MEM_ACCESS_ALIGNED, 4],
                );
            }
            Ok(())
        }
        ConsoleMemIntrinsic::GlobalAtomicAdd | ConsoleMemIntrinsic::GlobalAtomicSub => {
            if res_id == usize::MAX || args.len() != 3 {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported console intrinsic signature in DXIL",
                ));
            }
            let addr_val = ctx.resolve(args[1])?;
            let DxilVal::Scalar(addr_uvec2, SpirvScalarTy::U64) = addr_val else {
                return Err(ShaderBridgeError::Malformed(
                    "console global atomic address must be i64",
                ));
            };
            let val = ctx.resolve(args[2])?;
            let DxilVal::Scalar(v_id, v_s) = val else {
                return Err(ShaderBridgeError::Malformed(
                    "console global atomic value must be scalar",
                ));
            };
            reject_u64_dxop(v_s)?;
            let v_u = ctx.coerce_32bit(v_id, v_s, SpirvScalarTy::U32)?;
            let addend = if matches!(kind, ConsoleMemIntrinsic::GlobalAtomicSub) {
                let neg = ctx.b.alloc();
                SpvBuilder::emit(
                    &mut ctx.b.body,
                    OP_I_SUB,
                    &[ctx.types.ty_u32, neg, ctx.types.c_u32_0, v_u],
                );
                neg
            } else {
                v_u
            };
            let (host_bda, valid_opt) = ctx.translate_guest_va(addr_uvec2, 4, true);
            let dev_scope = ctx.get_u32_const(SCOPE_DEVICE);
            let sem_none = ctx.get_u32_const(MEM_SEM_NONE);
            let ty_u32 = ctx.types.ty_u32;
            let ptr_psb_u32 = ctx.types.ptr_psb_u32;
            let c_u32_0 = ctx.types.c_u32_0;
            let old_u = if let Some(valid_id) = valid_opt {
                emit_psb_guarded_value(
                    ctx.b,
                    ctx.cur_block_lbl,
                    valid_id,
                    ty_u32,
                    c_u32_0,
                    |b, _| {
                        let ptr = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ptr_psb_u32, ptr, host_bda]);
                        let res = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_ATOMIC_I_ADD,
                            &[ty_u32, res, ptr, dev_scope, sem_none, addend],
                        );
                        res
                    },
                )
            } else {
                let ptr = ctx.emit_psb_ptr_u32(host_bda);
                let res = ctx.b.alloc();
                SpvBuilder::emit(
                    &mut ctx.b.body,
                    OP_ATOMIC_I_ADD,
                    &[ty_u32, res, ptr, dev_scope, sem_none, addend],
                );
                res
            };
            let old_i = ctx.b.alloc();
            SpvBuilder::emit(
                &mut ctx.b.body,
                OP_BITCAST,
                &[ctx.types.ty_i32, old_i, old_u],
            );
            ctx.vals
                .insert(res_id, DxilVal::Scalar(old_i, SpirvScalarTy::I32));
            Ok(())
        }
        ConsoleMemIntrinsic::GlobalAtomicFMax | ConsoleMemIntrinsic::GlobalAtomicFMin => {
            if res_id == usize::MAX || args.len() != 3 {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported console intrinsic signature in DXIL",
                ));
            }
            let addr_val = ctx.resolve(args[1])?;
            let DxilVal::Scalar(addr_uvec2, SpirvScalarTy::U64) = addr_val else {
                return Err(ShaderBridgeError::Malformed(
                    "console global atomic address must be i64",
                ));
            };
            let val = ctx.resolve(args[2])?;
            let DxilVal::Scalar(v_id, v_s) = val else {
                return Err(ShaderBridgeError::Malformed(
                    "console global atomic value must be scalar",
                ));
            };
            reject_u64_dxop(v_s)?;
            let v_f = ctx.coerce_32bit(v_id, v_s, SpirvScalarTy::F32)?;
            let (host_bda, valid_opt) = ctx.translate_guest_va(addr_uvec2, 4, true);
            let is_max = matches!(kind, ConsoleMemIntrinsic::GlobalAtomicFMax);
            let old_f = if let Some(valid_id) = valid_opt {
                let (pre_lbl, merge_lbl) = emit_selection_begin(ctx.b, ctx.cur_block_lbl, valid_id);
                let ptr = ctx.emit_psb_ptr_u32(host_bda);
                let then_val = emit_cas_fminmax_u32(ctx, ptr, v_f, is_max);
                let then_exit_lbl = *ctx.cur_block_lbl;
                SpvBuilder::emit(&mut ctx.b.body, OP_BRANCH, &[merge_lbl]);
                SpvBuilder::emit(&mut ctx.b.body, OP_LABEL, &[merge_lbl]);
                *ctx.cur_block_lbl = merge_lbl;
                let merged = ctx.b.alloc();
                SpvBuilder::emit(
                    &mut ctx.b.body,
                    OP_PHI,
                    &[
                        ctx.types.ty_f32,
                        merged,
                        then_val,
                        then_exit_lbl,
                        ctx.types.c_f32_0,
                        pre_lbl,
                    ],
                );
                merged
            } else {
                let ptr = ctx.emit_psb_ptr_u32(host_bda);
                emit_cas_fminmax_u32(ctx, ptr, v_f, is_max)
            };
            ctx.vals
                .insert(res_id, DxilVal::Scalar(old_f, SpirvScalarTy::F32));
            Ok(())
        }
        ConsoleMemIntrinsic::TypedLoadI32 => Err(ShaderBridgeError::Malformed(
            "TypedLoad.i32 must be dispatched via emit_typed_load_i32",
        )),
    }
}

/// Lowers `xbox.TypedLoad.i32(opcode, handle, index, flags) -> %dx.types.ResRet.i32`.
/// Reuses `load_handle_base_va` and bounds-checks each of the 4 consecutive
/// `i32` words at `byte_off + ch * 4` against `byte_size` (defaulting
/// out-of-bounds lanes to `0`), with status `0`. For `RawBuffer` handles
/// (`handle_kind == 11`), `index` is used directly as `byte_off` without stride
/// scaling; for strided buffers (`handle_stride > 0`), `byte_off` is
/// `index * handle_stride` (overflow-checked). Other zero-stride handles fail closed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_typed_load_i32(
    ctx: &mut ConsoleMemCtx<'_>,
    res_id: usize,
    args: &[usize],
    base_va: u32,
    byte_size: u32,
    handle_kind: u32,
    handle_stride: u32,
) -> Result<(), ShaderBridgeError> {
    if !ctx.types.use_psb64 {
        return Err(ShaderBridgeError::Malformed(
            "PSB64 not enabled for TypedLoad.i32",
        ));
    }
    if res_id == usize::MAX || args.len() != 4 {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    let DxilVal::Scalar(idx_id, idx_s) = ctx.resolve(args[2])? else {
        return Err(ShaderBridgeError::Malformed(
            "TypedLoad.i32 index must be scalar",
        ));
    };
    reject_u64_dxop(idx_s)?;
    let idx_u = ctx.coerce_32bit(idx_id, idx_s, SpirvScalarTy::U32)?;
    let handle_access = ctx.handle_access;
    let carry_ty = ctx.ensure_carry_struct();
    let (byte_off, extra_ok) = if handle_kind == 11 {
        (idx_u, None)
    } else if handle_stride > 0 {
        let stride_c = ctx.get_u32_const(handle_stride);
        let (scaled, mul_ok) = emit_u32_mul_checked(
            ctx.b,
            ctx.types.ty_bool,
            ctx.types.ty_u32,
            carry_ty,
            ctx.types.c_u32_0,
            idx_u,
            stride_c,
        );
        (scaled, Some(mul_ok))
    } else {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "typed bufferLoad requires known element stride",
        ));
    };
    let ty_bool = ctx.types.ty_bool;
    let ty_u32 = ctx.types.ty_u32;
    let ty_i32 = ctx.types.ty_i32;
    let ty_v2u32 = ctx.types.ty_v2u32;
    let ptr_psb_u32 = ctx.types.ptr_psb_u32;
    let c_i32_0 = ctx.types.c_i32_0;
    let mut fields = Vec::with_capacity(5);
    for ch in 0..4u32 {
        let access_bytes_c = ctx.get_u32_const(ch * 4 + 4);
        let ch_off_c = if ch == 0 {
            0
        } else {
            ctx.get_u32_const(ch * 4)
        };
        let cond = emit_bounds_check_cond(
            ctx.b,
            ty_bool,
            ty_u32,
            byte_size,
            byte_off,
            access_bytes_c,
            extra_ok,
        );
        let w_i32 =
            emit_psb_guarded_value(ctx.b, ctx.cur_block_lbl, cond, ty_i32, c_i32_0, |b, _| {
                let off = if ch == 0 {
                    byte_off
                } else {
                    let total_off = b.alloc();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_I_ADD,
                        &[ty_u32, total_off, byte_off, ch_off_c],
                    );
                    total_off
                };
                let addr = add_u64_offset_raw(b, ty_u32, ty_v2u32, carry_ty, base_va, off);
                let ptr = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ptr_psb_u32, ptr, addr]);
                let w_u32 = b.alloc();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_LOAD,
                    &[ty_u32, w_u32, ptr, handle_access, 4],
                );
                let loaded_i32 = b.alloc();
                SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_i32, loaded_i32, w_u32]);
                loaded_i32
            });
        fields.push((w_i32, SpirvScalarTy::I32));
    }
    fields.push((c_i32_0, SpirvScalarTy::I32));
    ctx.vals.insert(res_id, DxilVal::scalar_aggregate(fields));
    Ok(())
}

/// Validates and lowers `dx.op.rawBufferLoad` (139) for all allowlisted element types.
/// Bounds-checks each enabled component against `byte_size` at exact element width,
/// returning `0` for out-of-bounds lanes.
/// Returns a 5-field `{ T, T, T, T, i32 }` `DxilVal` ready for `vals.insert`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_raw_buffer_load(
    ctx: &mut ConsoleMemCtx<'_>,
    elem_kind: RawBufferElemTy,
    ret_ty: usize,
    args: &[usize],
    base_va: u32,
    byte_size: u32,
    byte_off: u32,
    extra_in_bounds: Option<u32>,
) -> Result<DxilVal, ShaderBridgeError> {
    // Validate return struct field types for extended element widths.
    let field_ty_ok: Option<fn(Option<&LlvmType>) -> bool> = match elem_kind {
        RawBufferElemTy::I64 => {
            Some(|t: Option<&LlvmType>| matches!(t, Some(LlvmType::Integer(64))))
        }
        RawBufferElemTy::I16 | RawBufferElemTy::U16 => {
            Some(|t: Option<&LlvmType>| matches!(t, Some(LlvmType::Integer(16))))
        }
        RawBufferElemTy::I8 | RawBufferElemTy::U8 => {
            Some(|t: Option<&LlvmType>| matches!(t, Some(LlvmType::Integer(8))))
        }
        RawBufferElemTy::F16 => Some(|t: Option<&LlvmType>| matches!(t, Some(LlvmType::Half))),
        RawBufferElemTy::U32 | RawBufferElemTy::F32 => None,
    };
    if let Some(check_elem) = field_ty_ok {
        match ctx.module.types.get(ret_ty) {
            Some(LlvmType::Struct(fields))
                if fields.len() == 5
                    && fields[0..4]
                        .iter()
                        .all(|&ft| check_elem(ctx.module.types.get(ft)))
                    && matches!(ctx.module.types.get(fields[4]), Some(LlvmType::Integer(32))) => {}
            _ => {
                return Err(ShaderBridgeError::Malformed(
                    if matches!(elem_kind, RawBufferElemTy::I64) {
                        "rawBufferLoad.i64 result type mismatch"
                    } else {
                        "rawBufferLoad result type mismatch"
                    },
                ));
            }
        }
    }

    let mask = if matches!(elem_kind, RawBufferElemTy::U32 | RawBufferElemTy::F32) {
        let m = args.get(4).and_then(|&a| ctx.get_const_u32(a)).unwrap_or(1);
        if m > 0xF {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported rawBufferLoad mask in DXIL",
            ));
        }
        m
    } else {
        args.get(4)
            .and_then(|&a| ctx.get_const_u32(a))
            .filter(|&m| m <= 0xF)
            .ok_or(ShaderBridgeError::UnsupportedDxil(
                if matches!(elem_kind, RawBufferElemTy::I64) {
                    "unsupported rawBufferLoad.i64 mask in DXIL"
                } else {
                    "unsupported rawBufferLoad mask in DXIL"
                },
            ))?
    };

    if let Some(min_align) = elem_kind.min_align() {
        let err_msg = if matches!(elem_kind, RawBufferElemTy::I64) {
            "unsupported rawBufferLoad.i64 alignment in DXIL"
        } else {
            "unsupported rawBufferLoad alignment in DXIL"
        };
        ctx.check_raw_align(args, 5, min_align, err_msg)?;
    }
    if matches!(
        elem_kind,
        RawBufferElemTy::U16 | RawBufferElemTy::I16 | RawBufferElemTy::F16
    ) {
        ctx.check_raw_u16_static_offset(args, "unsupported rawBufferLoad alignment in DXIL")?;
    }

    let handle_access = ctx.handle_access;
    let carry_ty = ctx.ensure_carry_struct();
    let ty_bool = ctx.types.ty_bool;
    let ty_u32 = ctx.types.ty_u32;
    let ty_i32 = ctx.types.ty_i32;
    let ty_f32 = ctx.types.ty_f32;
    let ty_v2u32 = ctx.types.ty_v2u32;
    let ty_v2f32 = ctx.types.ty_v2f32;
    let ptr_psb_u32 = ctx.types.ptr_psb_u32;
    let ptr_psb_f32 = ctx.types.ptr_psb_f32;
    let glsl_ext = ctx.types.glsl_ext;

    match elem_kind {
        RawBufferElemTy::I64 => {
            let mut fields = Vec::with_capacity(5);
            for ch in 0..4u32 {
                if (mask & (1 << ch)) == 0 {
                    fields.push(DxilAggElem::Scalar(ctx.types.c_v2u32_0, SpirvScalarTy::U64));
                    continue;
                }
                let ch_off_c = if ch == 0 {
                    0
                } else {
                    ctx.get_u32_const(ch * 8)
                };
                let hi_ch_off = ctx.get_u32_const(ch * 8 + 4);
                let access_bytes_c = ctx.get_u32_const(ch * 8 + 8);
                let cond = emit_bounds_check_cond(
                    ctx.b,
                    ty_bool,
                    ty_u32,
                    byte_size,
                    byte_off,
                    access_bytes_c,
                    extra_in_bounds,
                );
                let val64 = emit_psb_guarded_value(
                    ctx.b,
                    ctx.cur_block_lbl,
                    cond,
                    ty_v2u32,
                    ctx.types.c_v2u32_0,
                    |b, _| {
                        let lo_addr = if ch == 0 {
                            add_u64_offset_raw(b, ty_u32, ty_v2u32, carry_ty, base_va, byte_off)
                        } else {
                            let total_off = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_I_ADD,
                                &[ty_u32, total_off, byte_off, ch_off_c],
                            );
                            add_u64_offset_raw(b, ty_u32, ty_v2u32, carry_ty, base_va, total_off)
                        };
                        let hi_total_off = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_I_ADD,
                            &[ty_u32, hi_total_off, byte_off, hi_ch_off],
                        );
                        let hi_addr = add_u64_offset_raw(
                            b,
                            ty_u32,
                            ty_v2u32,
                            carry_ty,
                            base_va,
                            hi_total_off,
                        );
                        let lo_ptr = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ptr_psb_u32, lo_ptr, lo_addr]);
                        let lo_word = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_LOAD,
                            &[ty_u32, lo_word, lo_ptr, handle_access, 4],
                        );
                        let hi_ptr = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ptr_psb_u32, hi_ptr, hi_addr]);
                        let hi_word = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_LOAD,
                            &[ty_u32, hi_word, hi_ptr, handle_access, 4],
                        );
                        let packed = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_COMPOSITE_CONSTRUCT,
                            &[ty_v2u32, packed, lo_word, hi_word],
                        );
                        packed
                    },
                );
                fields.push(DxilAggElem::Scalar(val64, SpirvScalarTy::U64));
            }
            fields.push(DxilAggElem::Scalar(ctx.types.c_i32_0, SpirvScalarTy::I32));
            Ok(DxilVal::Aggregate(fields))
        }
        RawBufferElemTy::U32 | RawBufferElemTy::F32 => {
            let is_f32 = matches!(elem_kind, RawBufferElemTy::F32);
            let (elem_ty, ptr_ty, scalar_ty, zero_id) = if is_f32 {
                (ty_f32, ptr_psb_f32, SpirvScalarTy::F32, ctx.types.c_f32_0)
            } else {
                (ty_u32, ptr_psb_u32, SpirvScalarTy::U32, ctx.types.c_u32_0)
            };
            let mut fields = Vec::with_capacity(5);
            for ch in 0..4u32 {
                if (mask & (1 << ch)) == 0 {
                    fields.push((zero_id, scalar_ty));
                    continue;
                }
                let ch_off_c = if ch == 0 {
                    0
                } else {
                    ctx.get_u32_const(ch * 4)
                };
                let access_bytes_c = ctx.get_u32_const(ch * 4 + 4);
                let cond = emit_bounds_check_cond(
                    ctx.b,
                    ty_bool,
                    ty_u32,
                    byte_size,
                    byte_off,
                    access_bytes_c,
                    extra_in_bounds,
                );
                let loaded = emit_psb_guarded_value(
                    ctx.b,
                    ctx.cur_block_lbl,
                    cond,
                    elem_ty,
                    zero_id,
                    |b, _| {
                        let off = if ch == 0 {
                            byte_off
                        } else {
                            let total_off = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_I_ADD,
                                &[ty_u32, total_off, byte_off, ch_off_c],
                            );
                            total_off
                        };
                        let addr = add_u64_offset_raw(b, ty_u32, ty_v2u32, carry_ty, base_va, off);
                        let elem_ptr = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ptr_ty, elem_ptr, addr]);
                        let v = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_LOAD,
                            &[elem_ty, v, elem_ptr, handle_access, 4],
                        );
                        v
                    },
                );
                fields.push((loaded, scalar_ty));
            }
            fields.push((ctx.types.c_i32_0, SpirvScalarTy::I32));
            Ok(DxilVal::scalar_aggregate(fields))
        }
        RawBufferElemTy::U16
        | RawBufferElemTy::I16
        | RawBufferElemTy::F16
        | RawBufferElemTy::U8
        | RawBufferElemTy::I8 => {
            let (stride, sub_mask, bit_width): (u32, u32, u32) = match elem_kind {
                RawBufferElemTy::U16 | RawBufferElemTy::I16 | RawBufferElemTy::F16 => (2, 2, 16),
                RawBufferElemTy::U8 | RawBufferElemTy::I8 => (1, 3, 8),
                _ => unreachable!(),
            };
            let align_down_mask = ctx.get_u32_const(!3u32);
            let sub_mask_c = ctx.get_u32_const(sub_mask);
            let c_3 = ctx.get_u32_const(3);
            let width_c = ctx.get_u32_const(bit_width);
            let (zero_id, val_ty, scalar_ty) = match elem_kind {
                RawBufferElemTy::F16 => (ctx.types.c_f32_0, ty_f32, SpirvScalarTy::F32),
                RawBufferElemTy::I16 | RawBufferElemTy::I8 => {
                    (ctx.types.c_i32_0, ty_i32, SpirvScalarTy::I32)
                }
                _ => (ctx.types.c_u32_0, ty_u32, SpirvScalarTy::U32),
            };
            let mut fields = Vec::with_capacity(5);
            for ch in 0..4u32 {
                if (mask & (1 << ch)) == 0 {
                    fields.push((zero_id, scalar_ty));
                    continue;
                }
                let ch_off_c = if ch == 0 {
                    0
                } else {
                    ctx.get_u32_const(ch * stride)
                };
                let access_bytes_c = ctx.get_u32_const(ch * stride + stride);
                let cond = emit_bounds_check_cond(
                    ctx.b,
                    ty_bool,
                    ty_u32,
                    byte_size,
                    byte_off,
                    access_bytes_c,
                    extra_in_bounds,
                );
                let val_id = emit_psb_guarded_value(
                    ctx.b,
                    ctx.cur_block_lbl,
                    cond,
                    val_ty,
                    zero_id,
                    |b, _| {
                        let total_off = if ch == 0 {
                            byte_off
                        } else {
                            let sum = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_I_ADD,
                                &[ty_u32, sum, byte_off, ch_off_c],
                            );
                            sum
                        };
                        let word_off = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_BITWISE_AND,
                            &[ty_u32, word_off, total_off, align_down_mask],
                        );
                        let sub_off = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_BITWISE_AND,
                            &[ty_u32, sub_off, total_off, sub_mask_c],
                        );
                        let shift_bits = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_SHIFT_LEFT_LOGICAL,
                            &[ty_u32, shift_bits, sub_off, c_3],
                        );
                        let addr =
                            add_u64_offset_raw(b, ty_u32, ty_v2u32, carry_ty, base_va, word_off);
                        let word_ptr = b.alloc();
                        SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ptr_psb_u32, word_ptr, addr]);
                        let word = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_LOAD,
                            &[ty_u32, word, word_ptr, handle_access, 4],
                        );
                        match elem_kind {
                            RawBufferElemTy::U16 | RawBufferElemTy::U8 => {
                                let ext = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_BIT_FIELD_U_EXTRACT,
                                    &[ty_u32, ext, word, shift_bits, width_c],
                                );
                                ext
                            }
                            RawBufferElemTy::I16 | RawBufferElemTy::I8 => {
                                let word_i = b.alloc();
                                SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ty_i32, word_i, word]);
                                let ext = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_BIT_FIELD_S_EXTRACT,
                                    &[ty_i32, ext, word_i, shift_bits, width_c],
                                );
                                ext
                            }
                            RawBufferElemTy::F16 => {
                                let shifted = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_SHIFT_RIGHT_LOGICAL,
                                    &[ty_u32, shifted, word, shift_bits],
                                );
                                let pair = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_EXT_INST,
                                    &[ty_v2f32, pair, glsl_ext, GLSL_UNPACK_HALF_2X16, shifted],
                                );
                                let fval = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[ty_f32, fval, pair, 0],
                                );
                                fval
                            }
                            _ => unreachable!(),
                        }
                    },
                );
                fields.push((val_id, scalar_ty));
            }
            fields.push((ctx.types.c_i32_0, SpirvScalarTy::I32));
            Ok(DxilVal::scalar_aggregate(fields))
        }
    }
}

/// Validates and lowers `dx.op.rawBufferStore` (140) for all allowlisted element types.
/// Bounds-checks each enabled component against `byte_size` at exact element width,
/// skipping out-of-bounds stores. Sub-dword stores (`.i16`/`.u16`/`.f16`/`.i8`/`.u8`)
/// use race-free CAS loops inside the bounds guard.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_raw_buffer_store(
    ctx: &mut ConsoleMemCtx<'_>,
    elem_kind: RawBufferElemTy,
    args: &[usize],
    base_va: u32,
    byte_size: u32,
    base_byte_off: u32,
    extra_in_bounds: Option<u32>,
) -> Result<(), ShaderBridgeError> {
    let mask = if matches!(elem_kind, RawBufferElemTy::U32 | RawBufferElemTy::F32) {
        let m = args.get(8).and_then(|&a| ctx.get_const_u32(a)).unwrap_or(1);
        if m > 0xF {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported rawBufferStore mask in DXIL",
            ));
        }
        m
    } else {
        args.get(8)
            .and_then(|&a| ctx.get_const_u32(a))
            .filter(|&m| m <= 0xF)
            .ok_or(ShaderBridgeError::UnsupportedDxil(
                if matches!(elem_kind, RawBufferElemTy::I64) {
                    "unsupported rawBufferStore.i64 mask in DXIL"
                } else {
                    "unsupported rawBufferStore mask in DXIL"
                },
            ))?
    };

    if let Some(min_align) = elem_kind.min_align() {
        let err_msg = if matches!(elem_kind, RawBufferElemTy::I64) {
            "unsupported rawBufferStore.i64 alignment in DXIL"
        } else {
            "unsupported rawBufferStore alignment in DXIL"
        };
        ctx.check_raw_align(args, 9, min_align, err_msg)?;
    }
    if matches!(
        elem_kind,
        RawBufferElemTy::U16 | RawBufferElemTy::I16 | RawBufferElemTy::F16
    ) {
        ctx.check_raw_u16_static_offset(args, "unsupported rawBufferStore alignment in DXIL")?;
    }

    let handle_access = ctx.handle_access;
    let carry_ty = ctx.ensure_carry_struct();
    let ty_bool = ctx.types.ty_bool;
    let ty_u32 = ctx.types.ty_u32;
    let ty_v2u32 = ctx.types.ty_v2u32;
    let ptr_psb_u32 = ctx.types.ptr_psb_u32;

    match elem_kind {
        RawBufferElemTy::U32 | RawBufferElemTy::F32 => {
            for ch in 0..4u32 {
                if (mask & (1 << ch)) == 0 {
                    continue;
                }
                let val_vid = *args
                    .get(4 + ch as usize)
                    .ok_or(ShaderBridgeError::Malformed("bufferStore missing value"))?;
                let DxilVal::Scalar(v_id, v_s) = ctx.resolve(val_vid)? else {
                    return Err(ShaderBridgeError::Malformed("bufferStore non-scalar value"));
                };
                reject_u64_dxop(v_s)?;
                let v_u = ctx.coerce_32bit(v_id, v_s, SpirvScalarTy::U32)?;
                let ch_off_c = if ch == 0 {
                    0
                } else {
                    ctx.get_u32_const(ch * 4)
                };
                let access_bytes_c = ctx.get_u32_const(ch * 4 + 4);
                let cond = emit_bounds_check_cond(
                    ctx.b,
                    ty_bool,
                    ty_u32,
                    byte_size,
                    base_byte_off,
                    access_bytes_c,
                    extra_in_bounds,
                );
                emit_psb_guarded_void(ctx.b, ctx.cur_block_lbl, cond, |b, _| {
                    let off = if ch == 0 {
                        base_byte_off
                    } else {
                        let total_off = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_I_ADD,
                            &[ty_u32, total_off, base_byte_off, ch_off_c],
                        );
                        total_off
                    };
                    let addr = add_u64_offset_raw(b, ty_u32, ty_v2u32, carry_ty, base_va, off);
                    let ptr = b.alloc();
                    SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ptr_psb_u32, ptr, addr]);
                    SpvBuilder::emit(&mut b.body, OP_STORE, &[ptr, v_u, handle_access, 4]);
                });
            }
            Ok(())
        }
        RawBufferElemTy::I64 => {
            for ch in 0..4u32 {
                if (mask & (1 << ch)) == 0 {
                    continue;
                }
                let val_vid = *args
                    .get(4 + ch as usize)
                    .ok_or(ShaderBridgeError::Malformed("bufferStore missing value"))?;
                let DxilVal::Scalar(v_id, SpirvScalarTy::U64) = ctx.resolve(val_vid)? else {
                    return Err(ShaderBridgeError::Malformed(
                        "rawBufferStore.i64 value must be i64",
                    ));
                };
                let lo = ctx.b.alloc();
                SpvBuilder::emit(
                    &mut ctx.b.body,
                    OP_COMPOSITE_EXTRACT,
                    &[ty_u32, lo, v_id, 0],
                );
                let hi = ctx.b.alloc();
                SpvBuilder::emit(
                    &mut ctx.b.body,
                    OP_COMPOSITE_EXTRACT,
                    &[ty_u32, hi, v_id, 1],
                );
                let ch_off_c = if ch == 0 {
                    0
                } else {
                    ctx.get_u32_const(ch * 8)
                };
                let hi_ch_off = ctx.get_u32_const(ch * 8 + 4);
                let access_bytes_c = ctx.get_u32_const(ch * 8 + 8);
                let cond = emit_bounds_check_cond(
                    ctx.b,
                    ty_bool,
                    ty_u32,
                    byte_size,
                    base_byte_off,
                    access_bytes_c,
                    extra_in_bounds,
                );
                emit_psb_guarded_void(ctx.b, ctx.cur_block_lbl, cond, |b, _| {
                    let lo_addr = if ch == 0 {
                        add_u64_offset_raw(b, ty_u32, ty_v2u32, carry_ty, base_va, base_byte_off)
                    } else {
                        let total_off = b.alloc();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_I_ADD,
                            &[ty_u32, total_off, base_byte_off, ch_off_c],
                        );
                        add_u64_offset_raw(b, ty_u32, ty_v2u32, carry_ty, base_va, total_off)
                    };
                    let hi_total_off = b.alloc();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_I_ADD,
                        &[ty_u32, hi_total_off, base_byte_off, hi_ch_off],
                    );
                    let hi_addr =
                        add_u64_offset_raw(b, ty_u32, ty_v2u32, carry_ty, base_va, hi_total_off);
                    let lo_ptr = b.alloc();
                    SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ptr_psb_u32, lo_ptr, lo_addr]);
                    SpvBuilder::emit(&mut b.body, OP_STORE, &[lo_ptr, lo, handle_access, 4]);
                    let hi_ptr = b.alloc();
                    SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ptr_psb_u32, hi_ptr, hi_addr]);
                    SpvBuilder::emit(&mut b.body, OP_STORE, &[hi_ptr, hi, handle_access, 4]);
                });
            }
            Ok(())
        }
        RawBufferElemTy::U16
        | RawBufferElemTy::I16
        | RawBufferElemTy::F16
        | RawBufferElemTy::U8
        | RawBufferElemTy::I8 => {
            let (stride, sub_mask, width_mask): (u32, u32, u32) = match elem_kind {
                RawBufferElemTy::U16 | RawBufferElemTy::I16 | RawBufferElemTy::F16 => {
                    (2, 2, 0xFFFF)
                }
                RawBufferElemTy::U8 | RawBufferElemTy::I8 => (1, 3, 0xFF),
                _ => unreachable!(),
            };
            let align_down_mask = ctx.get_u32_const(!3u32);
            let sub_mask_c = ctx.get_u32_const(sub_mask);
            let c_3 = ctx.get_u32_const(3);
            for ch in 0..4u32 {
                if (mask & (1 << ch)) == 0 {
                    continue;
                }
                let val_vid = *args
                    .get(4 + ch as usize)
                    .ok_or(ShaderBridgeError::Malformed("bufferStore missing value"))?;
                let DxilVal::Scalar(v_id, v_s) = ctx.resolve(val_vid)? else {
                    return Err(ShaderBridgeError::Malformed("bufferStore non-scalar value"));
                };
                reject_u64_dxop(v_s)?;
                let new_bits = if matches!(elem_kind, RawBufferElemTy::F16) {
                    let v_f = ctx.coerce_32bit(v_id, v_s, SpirvScalarTy::F32)?;
                    let pair = ctx.b.alloc();
                    SpvBuilder::emit(
                        &mut ctx.b.body,
                        OP_COMPOSITE_CONSTRUCT,
                        &[ctx.types.ty_v2f32, pair, v_f, ctx.types.c_f32_0],
                    );
                    let packed = ctx.b.alloc();
                    SpvBuilder::emit(
                        &mut ctx.b.body,
                        OP_EXT_INST,
                        &[
                            ctx.types.ty_u32,
                            packed,
                            ctx.types.glsl_ext,
                            GLSL_PACK_HALF_2X16,
                            pair,
                        ],
                    );
                    packed
                } else {
                    ctx.coerce_32bit(v_id, v_s, SpirvScalarTy::U32)?
                };
                let ch_off_c = if ch == 0 {
                    0
                } else {
                    ctx.get_u32_const(ch * stride)
                };
                let access_bytes_c = ctx.get_u32_const(ch * stride + stride);
                let cond = emit_bounds_check_cond(
                    ctx.b,
                    ty_bool,
                    ty_u32,
                    byte_size,
                    base_byte_off,
                    access_bytes_c,
                    extra_in_bounds,
                );
                let (_, merge_lbl) = emit_selection_begin(ctx.b, ctx.cur_block_lbl, cond);
                let total_off = if ch == 0 {
                    base_byte_off
                } else {
                    let sum = ctx.b.alloc();
                    SpvBuilder::emit(
                        &mut ctx.b.body,
                        OP_I_ADD,
                        &[ty_u32, sum, base_byte_off, ch_off_c],
                    );
                    sum
                };
                let word_off = ctx.b.alloc();
                SpvBuilder::emit(
                    &mut ctx.b.body,
                    OP_BITWISE_AND,
                    &[ty_u32, word_off, total_off, align_down_mask],
                );
                let sub_off = ctx.b.alloc();
                SpvBuilder::emit(
                    &mut ctx.b.body,
                    OP_BITWISE_AND,
                    &[ty_u32, sub_off, total_off, sub_mask_c],
                );
                let shift_bits = ctx.b.alloc();
                SpvBuilder::emit(
                    &mut ctx.b.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, shift_bits, sub_off, c_3],
                );
                let addr = ctx.add_u64_offset(base_va, word_off);
                let ptr = ctx.emit_psb_ptr_u32(addr);
                emit_cas_masked_update_u32(ctx, ptr, shift_bits, width_mask, new_bits);
                emit_selection_end_void(ctx.b, ctx.cur_block_lbl, merge_lbl);
            }
            Ok(())
        }
    }
}

/// Lowers LLVM `FUNC_CODE_INST_ATOMICRMW` (record 38) on a VA-translated global PSB64
/// address, skipping the atomic (and any CAS loop) and returning `0` whenever `valid_id` is
/// `false` so out-of-bounds atomics never touch the shared scratch sink.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_va_guarded_atomic_rmw(
    ctx: &mut ConsoleMemCtx<'_>,
    res_id: usize,
    ty: usize,
    host_bda: u32,
    valid_id: u32,
    val_vid: usize,
    op_code: u64,
    ordering: u64,
) -> Result<(), ShaderBridgeError> {
    // Validate operand/type/op/ordering BEFORE opening the selection block so malformed IR
    // returns errors cleanly without partial block emission.
    let _op = AtomicRmwOp::from_u64(op_code).ok_or(ShaderBridgeError::UnsupportedDxil(
        "unsupported atomicrmw operation in DXIL",
    ))?;
    if !matches!(ctx.module.types.get(ty), Some(LlvmType::Integer(32))) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported atomicrmw type in DXIL",
        ));
    }
    let DxilVal::Scalar(_, v_s) = ctx.resolve(val_vid)? else {
        return Err(ShaderBridgeError::Malformed(
            "atomicrmw operand must be scalar",
        ));
    };
    if !matches!(v_s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported atomicrmw type in DXIL",
        ));
    }
    if !matches!(ordering, 2..=6) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported atomicrmw ordering in DXIL",
        ));
    }
    let (pre_lbl, merge_lbl) = emit_selection_begin(ctx.b, ctx.cur_block_lbl, valid_id);
    let spv_ptr = ctx.emit_psb_ptr_u32(host_bda);
    emit_atomic_rmw(
        ctx,
        res_id,
        ty,
        spv_ptr,
        SpirvScalarTy::U32,
        false,
        val_vid,
        op_code,
        ordering,
    )?;
    let Some(&DxilVal::Scalar(then_val, SpirvScalarTy::I32)) = ctx.vals.get(&res_id) else {
        return Err(ShaderBridgeError::Malformed(
            "atomicrmw did not produce i32 result",
        ));
    };
    let then_exit_lbl = *ctx.cur_block_lbl;
    SpvBuilder::emit(&mut ctx.b.body, OP_BRANCH, &[merge_lbl]);
    SpvBuilder::emit(&mut ctx.b.body, OP_LABEL, &[merge_lbl]);
    *ctx.cur_block_lbl = merge_lbl;
    let merged = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_PHI,
        &[
            ctx.types.ty_i32,
            merged,
            then_val,
            then_exit_lbl,
            ctx.types.c_i32_0,
            pre_lbl,
        ],
    );
    ctx.vals
        .insert(res_id, DxilVal::Scalar(merged, SpirvScalarTy::I32));
    Ok(())
}

/// Lowers LLVM `FUNC_CODE_INST_ATOMICRMW` (record 38) on a resolved TGSM
/// (`addrspace(3)`) or global PSB64 pointer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_atomic_rmw(
    ctx: &mut ConsoleMemCtx<'_>,
    res_id: usize,
    ty: usize,
    spv_ptr: u32,
    ptr_elem_scalar: SpirvScalarTy,
    is_workgroup: bool,
    val_vid: usize,
    op_code: u64,
    ordering: u64,
) -> Result<(), ShaderBridgeError> {
    let op = AtomicRmwOp::from_u64(op_code).ok_or(ShaderBridgeError::UnsupportedDxil(
        "unsupported atomicrmw operation in DXIL",
    ))?;
    if !matches!(ctx.module.types.get(ty), Some(LlvmType::Integer(32))) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported atomicrmw type in DXIL",
        ));
    }
    let (atomic_ty, c_zero) = match ptr_elem_scalar {
        SpirvScalarTy::I32 => (ctx.types.ty_i32, ctx.types.c_i32_0),
        SpirvScalarTy::U32 => (ctx.types.ty_u32, ctx.types.c_u32_0),
        _ => {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported atomicrmw type in DXIL",
            ));
        }
    };
    let DxilVal::Scalar(v_id, v_s) = ctx.resolve(val_vid)? else {
        return Err(ShaderBridgeError::Malformed(
            "atomicrmw operand must be scalar",
        ));
    };
    if !matches!(v_s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported atomicrmw type in DXIL",
        ));
    }
    let (scope, sc_mem_bit) = if is_workgroup {
        (SCOPE_WORKGROUP, MEM_SEM_WORKGROUP_MEMORY)
    } else {
        (SCOPE_DEVICE, MEM_SEM_UNIFORM_MEMORY)
    };
    let (single_sem, eq_sem, uneq_sem) = match ordering {
        2 => (MEM_SEM_NONE, MEM_SEM_NONE, MEM_SEM_NONE),
        3 => (
            MEM_SEM_ACQUIRE | sc_mem_bit,
            MEM_SEM_ACQUIRE | sc_mem_bit,
            MEM_SEM_ACQUIRE | sc_mem_bit,
        ),
        4 => (
            MEM_SEM_RELEASE | sc_mem_bit,
            MEM_SEM_RELEASE | sc_mem_bit,
            MEM_SEM_NONE,
        ),
        5 | 6 => (
            // Vulkan 1.3 forbids SequentiallyConsistent memory semantics on
            // OpAtomic* (VUID-StandaloneSpirv-MemorySemantics-10866); map LLVM
            // SeqCst (6) to AcquireRelease on success / Acquire on failure.
            MEM_SEM_ACQUIRE_RELEASE | sc_mem_bit,
            MEM_SEM_ACQUIRE_RELEASE | sc_mem_bit,
            MEM_SEM_ACQUIRE | sc_mem_bit,
        ),
        _ => {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported atomicrmw ordering in DXIL",
            ));
        }
    };
    let v_val = ctx.coerce_32bit(v_id, v_s, ptr_elem_scalar)?;
    let old_val = if matches!(op, AtomicRmwOp::Nand) {
        // Release/AcqRel/SeqCst must always execute the CAS to preserve release ordering.
        let skip_if_unchanged = (eq_sem & (MEM_SEM_RELEASE | MEM_SEM_ACQUIRE_RELEASE)) == 0;
        emit_cas_loop(
            ctx,
            spv_ptr,
            atomic_ty,
            scope,
            eq_sem,
            uneq_sem,
            skip_if_unchanged,
            |c, expected| {
                let anded = c.b.alloc();
                SpvBuilder::emit(
                    &mut c.b.body,
                    OP_BITWISE_AND,
                    &[atomic_ty, anded, expected, v_val],
                );
                let nanded = c.b.alloc();
                SpvBuilder::emit(&mut c.b.body, OP_NOT, &[atomic_ty, nanded, anded]);
                nanded
            },
        )
    } else {
        let operand = if matches!(op, AtomicRmwOp::Sub) {
            let neg = ctx.b.alloc();
            SpvBuilder::emit(&mut ctx.b.body, OP_I_SUB, &[atomic_ty, neg, c_zero, v_val]);
            neg
        } else {
            v_val
        };
        let spv_op = match op {
            AtomicRmwOp::Xchg => OP_ATOMIC_EXCHANGE,
            AtomicRmwOp::Add | AtomicRmwOp::Sub => OP_ATOMIC_I_ADD,
            AtomicRmwOp::And => OP_ATOMIC_AND,
            AtomicRmwOp::Or => OP_ATOMIC_OR,
            AtomicRmwOp::Xor => OP_ATOMIC_XOR,
            AtomicRmwOp::Max => OP_ATOMIC_S_MAX,
            AtomicRmwOp::Min => OP_ATOMIC_S_MIN,
            AtomicRmwOp::UMax => OP_ATOMIC_U_MAX,
            AtomicRmwOp::UMin => OP_ATOMIC_U_MIN,
            AtomicRmwOp::Nand => unreachable!(),
        };
        let scope_id = ctx.get_u32_const(scope);
        let sem_id = ctx.get_u32_const(single_sem);
        let out = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            spv_op,
            &[atomic_ty, out, spv_ptr, scope_id, sem_id, operand],
        );
        out
    };
    let old_i = ctx.coerce_32bit(old_val, ptr_elem_scalar, SpirvScalarTy::I32)?;
    ctx.vals
        .insert(res_id, DxilVal::Scalar(old_i, SpirvScalarTy::I32));
    Ok(())
}
