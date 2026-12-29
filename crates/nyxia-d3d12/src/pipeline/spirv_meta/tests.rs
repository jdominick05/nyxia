use std::io::Write as _;
use std::process::{Command, Stdio};

use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::TableRange;

use super::{
    FssmVaRewriteOutcome, parse_compute_spirv_meta_with_roots, rewrite_fssm_compute_va_table,
};
use crate::root_sig::RootParamMeta;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_EXTENSION: u32 = 10;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_U_CONVERT: u32 = 113;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_I_ADD: u32 = 128;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u32 = 195;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_OR: u32 = 197;
const OP_BITWISE_AND: u32 = 199;
const OP_LABEL: u32 = 248;
const OP_RETURN: u32 = 253;

const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
const ADDR_MODEL_PHYSICAL_STORAGE_BUFFER64: u32 = 5348;
const MEM_MODEL_GLSL450: u32 = 1;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PSB: u32 = 5349;
const DEC_BLOCK: u32 = 2;
const DEC_OFFSET: u32 = 35;
const MEM_ACCESS_ALIGNED: u32 = 2;

fn emit_inst(dst: &mut Vec<u32>, op: u32, ops: &[u32]) {
    dst.push((((ops.len() + 1) as u32) << 16) | (op & 0xFFFF));
    dst.extend_from_slice(ops);
}

fn emit_str_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    let (chunks, remainder) = bytes.as_chunks::<4>();
    debug_assert!(remainder.is_empty());
    chunks.iter().map(|&c| u32::from_le_bytes(c)).collect()
}

fn validate_spirv_if_available(label: &str, words: &[u32]) {
    let mut cmd = Command::new("spirv-val");
    cmd.args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let Ok(mut child) = cmd.spawn() else {
        return;
    };
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(&bytes)
        .expect("write spirv");
    let out = child.wait_with_output().expect("wait spirv-val");
    assert!(
        out.status.success(),
        "spirv-val failed for {label}:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn table_and_uav_root_params() -> Vec<RootParamMeta> {
    vec![
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
        },
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ]
}

/// Helper building a valid Vulkan 1.3 `GLCompute` SPIR-V module with:
/// - PushConstant block `{ uvec2 table_ptr @ 0, uvec4 uav_desc @ 16 }`
/// - Standard integer/pointer types and constants
/// - A caller-supplied closure that emits the body instructions computing a `u64` address
///   (stored into `load_addr_id`) and optionally reading `table_ptr` / `uav_desc` words,
///   then loads a `u32` via `OpConvertUToPtr` -> `OpLoad` and writes it to `uav_desc` so
///   every instruction stays live and `spirv-val --target-env vulkan1.3` validates cleanly.
fn build_shift_test_module(
    emit_addr: impl FnOnce(&mut Vec<u32>, &ShiftModuleIds) -> u32,
) -> Vec<u32> {
    let ids = ShiftModuleIds {
        ty_u32: 2,
        ty_u64: 3,
        ty_v2u32: 4,
        ty_v4u32: 5,
        ty_ptr_psb_u32: 11,
        c_u32_0: 20,
        c_u32_1: 21,
        c_u32_5: 22,
        c_u32_8: 23,
        c_u32_16: 31,
        c_u32_32: 24,
        c_u32_0x3f: 25,
        c_u64_0: 26,
        c_u64_4: 27,
        c_u64_8: 28,
        c_u64_32: 29,
        c_u64_0x30: 30,
        table_base_u64: 50,
        uav_base_u64: 51,
        uav_lo: 52,
        uav_hi: 53,
        table_w0: 54,
        table_w1: 55,
        table_addr_u64: 56,
        next_id: 100,
    };

    let mut w = vec![SPIRV_MAGIC, 0x0001_0500, 0, 200, 0];

    emit_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
    emit_inst(&mut w, OP_CAPABILITY, &[CAP_INT64]);
    emit_inst(
        &mut w,
        OP_CAPABILITY,
        &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES],
    );
    emit_inst(
        &mut w,
        OP_EXTENSION,
        &emit_str_words("SPV_KHR_physical_storage_buffer"),
    );
    emit_inst(
        &mut w,
        OP_MEMORY_MODEL,
        &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER64, MEM_MODEL_GLSL450],
    );

    let main_fn = 1u32;
    let pc_var = 35u32;
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, main_fn];
    ep.extend(emit_str_words("main"));
    ep.push(pc_var);
    emit_inst(&mut w, OP_ENTRY_POINT, &ep);
    emit_inst(
        &mut w,
        OP_EXECUTION_MODE,
        &[main_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );

    // Annotations
    let ty_root = 6u32;
    emit_inst(&mut w, OP_DECORATE, &[ty_root, DEC_BLOCK]);
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 0, DEC_OFFSET, 0]);
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 1, DEC_OFFSET, 16]);

    // Types
    let ty_void = 10u32;
    let ty_fn = 12u32;
    let ty_ptr_pc_root = 7u32;
    let ty_ptr_pc_v2 = 8u32;
    let ty_ptr_pc_v4 = 9u32;
    emit_inst(&mut w, OP_TYPE_VOID, &[ty_void]);
    emit_inst(&mut w, OP_TYPE_INT, &[ids.ty_u32, 32, 0]);
    emit_inst(&mut w, OP_TYPE_INT, &[ids.ty_u64, 64, 0]);
    emit_inst(&mut w, OP_TYPE_VECTOR, &[ids.ty_v2u32, ids.ty_u32, 2]);
    emit_inst(&mut w, OP_TYPE_VECTOR, &[ids.ty_v4u32, ids.ty_u32, 4]);
    emit_inst(
        &mut w,
        OP_TYPE_STRUCT,
        &[ty_root, ids.ty_v2u32, ids.ty_v4u32],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_root, SC_PUSH_CONSTANT, ty_root],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_v2, SC_PUSH_CONSTANT, ids.ty_v2u32],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_v4, SC_PUSH_CONSTANT, ids.ty_v4u32],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ids.ty_ptr_psb_u32, SC_PSB, ids.ty_u32],
    );
    emit_inst(&mut w, OP_TYPE_FUNCTION, &[ty_fn, ty_void]);

    // Constants
    emit_inst(&mut w, OP_CONSTANT, &[ids.ty_u32, ids.c_u32_0, 0]);
    emit_inst(&mut w, OP_CONSTANT, &[ids.ty_u32, ids.c_u32_1, 1]);
    emit_inst(&mut w, OP_CONSTANT, &[ids.ty_u32, ids.c_u32_5, 5]);
    emit_inst(&mut w, OP_CONSTANT, &[ids.ty_u32, ids.c_u32_8, 8]);
    emit_inst(&mut w, OP_CONSTANT, &[ids.ty_u32, ids.c_u32_16, 16]);
    emit_inst(&mut w, OP_CONSTANT, &[ids.ty_u32, ids.c_u32_32, 32]);
    emit_inst(&mut w, OP_CONSTANT, &[ids.ty_u32, ids.c_u32_0x3f, 0x3f]);
    emit_inst(&mut w, OP_CONSTANT, &[ids.ty_u64, ids.c_u64_0, 0, 0]);
    emit_inst(&mut w, OP_CONSTANT, &[ids.ty_u64, ids.c_u64_4, 4, 0]);
    emit_inst(&mut w, OP_CONSTANT, &[ids.ty_u64, ids.c_u64_8, 8, 0]);
    emit_inst(&mut w, OP_CONSTANT, &[ids.ty_u64, ids.c_u64_32, 32, 0]);
    emit_inst(&mut w, OP_CONSTANT, &[ids.ty_u64, ids.c_u64_0x30, 0x30, 0]);

    // PushConstant global variable
    emit_inst(
        &mut w,
        OP_VARIABLE,
        &[ty_ptr_pc_root, pc_var, SC_PUSH_CONSTANT],
    );

    // Entry point
    emit_inst(&mut w, OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    emit_inst(&mut w, OP_LABEL, &[36]);

    // Load TableRooted table_ptr (member 0) -> table_base_u64
    emit_inst(
        &mut w,
        OP_ACCESS_CHAIN,
        &[ty_ptr_pc_v2, 40, pc_var, ids.c_u32_0],
    );
    emit_inst(&mut w, OP_LOAD, &[ids.ty_v2u32, 41, 40]);
    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ids.ty_u32, 42, 41, 0]);
    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ids.ty_u32, 43, 41, 1]);
    emit_inst(&mut w, OP_U_CONVERT, &[ids.ty_u64, 44, 42]);
    emit_inst(&mut w, OP_U_CONVERT, &[ids.ty_u64, 45, 43]);
    emit_inst(
        &mut w,
        OP_SHIFT_LEFT_LOGICAL,
        &[ids.ty_u64, 46, 45, ids.c_u32_32],
    );
    emit_inst(
        &mut w,
        OP_BITWISE_OR,
        &[ids.ty_u64, ids.table_base_u64, 46, 44],
    );

    // Load 1-hop descriptor words (table_w0, table_w1) from table_base_u64 (+0, +4) -> BufferRooted
    emit_inst(
        &mut w,
        OP_CONVERT_U_TO_PTR,
        &[ids.ty_ptr_psb_u32, 60, ids.table_base_u64],
    );
    emit_inst(
        &mut w,
        OP_LOAD,
        &[ids.ty_u32, ids.table_w0, 60, MEM_ACCESS_ALIGNED, 4],
    );
    emit_inst(
        &mut w,
        OP_I_ADD,
        &[ids.ty_u64, 61, ids.table_base_u64, ids.c_u64_4],
    );
    emit_inst(&mut w, OP_CONVERT_U_TO_PTR, &[ids.ty_ptr_psb_u32, 62, 61]);
    emit_inst(
        &mut w,
        OP_LOAD,
        &[ids.ty_u32, ids.table_w1, 62, MEM_ACCESS_ALIGNED, 4],
    );
    emit_inst(&mut w, OP_U_CONVERT, &[ids.ty_u64, 63, ids.table_w0]);
    emit_inst(&mut w, OP_U_CONVERT, &[ids.ty_u64, 64, ids.table_w1]);
    emit_inst(
        &mut w,
        OP_SHIFT_LEFT_LOGICAL,
        &[ids.ty_u64, 65, 64, ids.c_u32_32],
    );
    emit_inst(
        &mut w,
        OP_BITWISE_OR,
        &[ids.ty_u64, ids.table_addr_u64, 65, 63],
    );

    // Load BufferRooted root UAV (member 1) -> uav_lo, uav_hi, uav_base_u64
    emit_inst(
        &mut w,
        OP_ACCESS_CHAIN,
        &[ty_ptr_pc_v4, 70, pc_var, ids.c_u32_1],
    );
    emit_inst(&mut w, OP_LOAD, &[ids.ty_v4u32, 71, 70]);
    emit_inst(
        &mut w,
        OP_COMPOSITE_EXTRACT,
        &[ids.ty_u32, ids.uav_lo, 71, 0],
    );
    emit_inst(
        &mut w,
        OP_COMPOSITE_EXTRACT,
        &[ids.ty_u32, ids.uav_hi, 71, 1],
    );
    emit_inst(&mut w, OP_U_CONVERT, &[ids.ty_u64, 72, ids.uav_lo]);
    emit_inst(&mut w, OP_U_CONVERT, &[ids.ty_u64, 73, ids.uav_hi]);
    emit_inst(
        &mut w,
        OP_SHIFT_LEFT_LOGICAL,
        &[ids.ty_u64, 74, 73, ids.c_u32_32],
    );
    emit_inst(
        &mut w,
        OP_BITWISE_OR,
        &[ids.ty_u64, ids.uav_base_u64, 74, 72],
    );

    let target_addr_u64 = emit_addr(&mut w, &ids);

    // Dereference target_addr_u64 and store loaded dword to rooted uav_base_u64
    emit_inst(
        &mut w,
        OP_CONVERT_U_TO_PTR,
        &[ids.ty_ptr_psb_u32, 180, target_addr_u64],
    );
    emit_inst(
        &mut w,
        OP_LOAD,
        &[ids.ty_u32, 181, 180, MEM_ACCESS_ALIGNED, 4],
    );
    emit_inst(
        &mut w,
        OP_CONVERT_U_TO_PTR,
        &[ids.ty_ptr_psb_u32, 182, ids.uav_base_u64],
    );
    emit_inst(&mut w, OP_STORE, &[182, 181, MEM_ACCESS_ALIGNED, 4]);
    emit_inst(&mut w, OP_RETURN, &[]);
    emit_inst(&mut w, OP_FUNCTION_END, &[]);
    w
}

struct ShiftModuleIds {
    ty_u32: u32,
    ty_u64: u32,
    ty_v2u32: u32,
    ty_v4u32: u32,
    ty_ptr_psb_u32: u32,
    c_u32_0: u32,
    c_u32_1: u32,
    c_u32_5: u32,
    c_u32_8: u32,
    c_u32_16: u32,
    c_u32_32: u32,
    c_u32_0x3f: u32,
    c_u64_0: u32,
    c_u64_4: u32,
    c_u64_8: u32,
    c_u64_32: u32,
    c_u64_0x30: u32,
    table_base_u64: u32,
    uav_base_u64: u32,
    uav_lo: u32,
    uav_hi: u32,
    table_w0: u32,
    table_w1: u32,
    table_addr_u64: u32,
    next_id: u32,
}

#[test]
fn shift_recombine_32_and_scaled_offset_stay_rooted() {
    let params = table_and_uav_root_params();

    // 1. `(u64(hi) << 32) | u64(lo)` with u64 shift constant 32 stays rooted.
    let recombine_u64_shift = build_shift_test_module(|w, ids| {
        let lo64 = ids.next_id;
        let hi64 = ids.next_id + 1;
        let sh = ids.next_id + 2;
        let addr = ids.next_id + 3;
        emit_inst(w, OP_U_CONVERT, &[ids.ty_u64, lo64, ids.uav_lo]);
        emit_inst(w, OP_U_CONVERT, &[ids.ty_u64, hi64, ids.uav_hi]);
        emit_inst(
            w,
            OP_SHIFT_LEFT_LOGICAL,
            &[ids.ty_u64, sh, hi64, ids.c_u64_32],
        );
        emit_inst(w, OP_BITWISE_OR, &[ids.ty_u64, addr, sh, lo64]);
        addr
    });
    validate_spirv_if_available("recombine_u64_shift", &recombine_u64_shift);
    let meta = parse_compute_spirv_meta_with_roots(&recombine_u64_shift, Some(&params));
    assert!(
        !meta.uses_unrooted_bda,
        "u64(hi) << 32u64 | u64(lo) must stay rooted"
    );
    assert_eq!(
        rewrite_fssm_compute_va_table(&recombine_u64_shift, &params),
        FssmVaRewriteOutcome::NoOp
    );

    // 2. `u32(ptr >> 32)` split & recombined address stays rooted (both u32 and u64 shift 32).
    for (label, shift_const_fn) in [
        (
            "split_recombine_u32_32",
            (|ids: &ShiftModuleIds| ids.c_u32_32) as fn(&ShiftModuleIds) -> u32,
        ),
        (
            "split_recombine_u64_32",
            (|ids: &ShiftModuleIds| ids.c_u64_32) as fn(&ShiftModuleIds) -> u32,
        ),
    ] {
        let spv = build_shift_test_module(|w, ids| {
            let c32 = shift_const_fn(ids);
            let hi64 = ids.next_id;
            let hi32 = ids.next_id + 1;
            let lo32 = ids.next_id + 2;
            let hi_back = ids.next_id + 3;
            let lo_back = ids.next_id + 4;
            let hi_shifted = ids.next_id + 5;
            let recombined = ids.next_id + 6;
            emit_inst(
                w,
                OP_SHIFT_RIGHT_LOGICAL,
                &[ids.ty_u64, hi64, ids.uav_base_u64, c32],
            );
            emit_inst(w, OP_U_CONVERT, &[ids.ty_u32, hi32, hi64]);
            emit_inst(w, OP_U_CONVERT, &[ids.ty_u32, lo32, ids.uav_base_u64]);
            emit_inst(w, OP_U_CONVERT, &[ids.ty_u64, hi_back, hi32]);
            emit_inst(w, OP_U_CONVERT, &[ids.ty_u64, lo_back, lo32]);
            emit_inst(
                w,
                OP_SHIFT_LEFT_LOGICAL,
                &[ids.ty_u64, hi_shifted, hi_back, c32],
            );
            emit_inst(
                w,
                OP_BITWISE_OR,
                &[ids.ty_u64, recombined, hi_shifted, lo_back],
            );
            recombined
        });
        validate_spirv_if_available(label, &spv);
        let m = parse_compute_spirv_meta_with_roots(&spv, Some(&params));
        assert!(
            !m.uses_unrooted_bda,
            "{label}: u32(ptr >> 32) recombine must stay rooted"
        );
        assert_eq!(
            rewrite_fssm_compute_va_table(&spv, &params),
            FssmVaRewriteOutcome::NoOp
        );
    }

    // 3. `base + (idx << 5)` where `base` is rooted and `idx` is unrooted stays rooted.
    let base_plus_scaled_idx = build_shift_test_module(|w, ids| {
        // Load an unrooted index dword from the rooted UAV (`demote_load` on BufferRooted -> UNROOTED).
        let uav_ptr = ids.next_id;
        let idx32 = ids.next_id + 1;
        let idx_scaled32 = ids.next_id + 2;
        let idx_scaled64 = ids.next_id + 3;
        let sum = ids.next_id + 4;
        emit_inst(
            w,
            OP_CONVERT_U_TO_PTR,
            &[ids.ty_ptr_psb_u32, uav_ptr, ids.uav_base_u64],
        );
        emit_inst(
            w,
            OP_LOAD,
            &[ids.ty_u32, idx32, uav_ptr, MEM_ACCESS_ALIGNED, 4],
        );
        emit_inst(
            w,
            OP_SHIFT_LEFT_LOGICAL,
            &[ids.ty_u32, idx_scaled32, idx32, ids.c_u32_5],
        );
        emit_inst(w, OP_U_CONVERT, &[ids.ty_u64, idx_scaled64, idx_scaled32]);
        emit_inst(
            w,
            OP_I_ADD,
            &[ids.ty_u64, sum, ids.uav_base_u64, idx_scaled64],
        );
        sum
    });
    validate_spirv_if_available("base_plus_scaled_idx", &base_plus_scaled_idx);
    let m_idx = parse_compute_spirv_meta_with_roots(&base_plus_scaled_idx, Some(&params));
    assert!(
        !m_idx.uses_unrooted_bda,
        "base + (idx << 5) must stay rooted"
    );
    assert_eq!(
        rewrite_fssm_compute_va_table(&base_plus_scaled_idx, &params),
        FssmVaRewriteOutcome::NoOp
    );

    // 4. Zero-bit shifts (`<< 0`, logical `>> 0`, arithmetic `>> 0`) preserve provenance.
    for (label, op) in [
        ("shl_0", OP_SHIFT_LEFT_LOGICAL),
        ("lshr_0", OP_SHIFT_RIGHT_LOGICAL),
        ("ashr_0", OP_SHIFT_RIGHT_ARITHMETIC),
    ] {
        let spv = build_shift_test_module(|w, ids| {
            let shifted = ids.next_id;
            emit_inst(w, op, &[ids.ty_u64, shifted, ids.uav_base_u64, ids.c_u32_0]);
            shifted
        });
        validate_spirv_if_available(label, &spv);
        assert!(
            !parse_compute_spirv_meta_with_roots(&spv, Some(&params)).uses_unrooted_bda,
            "{label} must preserve provenance"
        );
    }
}

#[test]
fn descriptor_table_shifted_pointer_classifies_unrooted_and_rewrites_cleanly() {
    let params = table_and_uav_root_params();

    #[derive(Clone, Copy)]
    enum ShiftKind {
        DirectConstU32,
        DirectConstU64,
        DerivedAndMask,
    }

    for (label, kind) in [
        ("table_shift_direct_u32_8", ShiftKind::DirectConstU32),
        ("table_shift_direct_u64_8", ShiftKind::DirectConstU64),
        ("table_shift_derived_and_8_0x3f", ShiftKind::DerivedAndMask),
    ] {
        let spv = build_shift_test_module(|w, ids| {
            let shift_id = match kind {
                ShiftKind::DirectConstU32 => ids.c_u32_8,
                ShiftKind::DirectConstU64 => ids.c_u64_8,
                ShiftKind::DerivedAndMask => {
                    let masked = ids.next_id;
                    emit_inst(
                        w,
                        OP_BITWISE_AND,
                        &[ids.ty_u32, masked, ids.c_u32_8, ids.c_u32_0x3f],
                    );
                    masked
                }
            };
            let shr = ids.next_id + 1;
            let shl = ids.next_id + 2;
            let addr = ids.next_id + 3;
            emit_inst(
                w,
                OP_SHIFT_RIGHT_LOGICAL,
                &[ids.ty_u64, shr, ids.table_addr_u64, shift_id],
            );
            emit_inst(w, OP_SHIFT_LEFT_LOGICAL, &[ids.ty_u64, shl, shr, shift_id]);
            emit_inst(w, OP_BITWISE_OR, &[ids.ty_u64, addr, shl, ids.c_u64_0x30]);
            addr
        });

        validate_spirv_if_available(label, &spv);

        let before = parse_compute_spirv_meta_with_roots(&spv, Some(&params));
        assert!(
            before.uses_unrooted_bda,
            "{label}: descriptor-table shifted pointer must classify uses_unrooted_bda == true"
        );

        let rewritten = match rewrite_fssm_compute_va_table(&spv, &params) {
            FssmVaRewriteOutcome::Rewritten { words, stats } => {
                assert!(
                    stats.rewritten_load_sites >= 1,
                    "{label}: expected >= 1 rewritten load site, got {stats:?}"
                );
                words
            }
            other => panic!("{label}: expected Rewritten, got {other:?}"),
        };

        let after = parse_compute_spirv_meta_with_roots(&rewritten, Some(&params));
        assert!(
            after.uses_va_translated_bda
                && !after.uses_unrooted_bda
                && !after.uses_unguarded_psb_bitcast,
            "{label}: rewritten module must be VA-translated and clean, got {after:?}"
        );
        validate_spirv_if_available(&format!("{label}_rewritten"), &rewritten);
    }
}

#[test]
fn arithmetic_right_shift_nonzero_drops_provenance() {
    let params = table_and_uav_root_params();

    // Non-zero arithmetic right shift (both 8 and 32, u32 and u64 constants) MUST drop provenance.
    for (label, shift_fn) in [
        (
            "ashr_u32_8",
            (|ids: &ShiftModuleIds| ids.c_u32_8) as fn(&ShiftModuleIds) -> u32,
        ),
        (
            "ashr_u32_32",
            (|ids: &ShiftModuleIds| ids.c_u32_32) as fn(&ShiftModuleIds) -> u32,
        ),
        (
            "ashr_u64_8",
            (|ids: &ShiftModuleIds| ids.c_u64_8) as fn(&ShiftModuleIds) -> u32,
        ),
        (
            "ashr_u64_32",
            (|ids: &ShiftModuleIds| ids.c_u64_32) as fn(&ShiftModuleIds) -> u32,
        ),
    ] {
        let spv = build_shift_test_module(|w, ids| {
            let shifted = ids.next_id;
            emit_inst(
                w,
                OP_SHIFT_RIGHT_ARITHMETIC,
                &[ids.ty_u64, shifted, ids.uav_base_u64, shift_fn(ids)],
            );
            shifted
        });
        validate_spirv_if_available(label, &spv);
        let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&params));
        assert!(
            meta.uses_unrooted_bda,
            "{label}: arithmetic right shift by non-zero must drop provenance to UNROOTED"
        );
    }

    // Control: arithmetic right shift by 0 (u64 constant 0) stays rooted.
    let ashr_u64_0 = build_shift_test_module(|w, ids| {
        let shifted = ids.next_id;
        emit_inst(
            w,
            OP_SHIFT_RIGHT_ARITHMETIC,
            &[ids.ty_u64, shifted, ids.uav_base_u64, ids.c_u64_0],
        );
        shifted
    });
    validate_spirv_if_available("ashr_u64_0", &ashr_u64_0);
    assert!(
        !parse_compute_spirv_meta_with_roots(&ashr_u64_0, Some(&params)).uses_unrooted_bda,
        "ashr by u64 0 must preserve provenance"
    );

    // Exact canonical 48-bit sign-extension `((addr << 16) >>a 16)` preserves provenance,
    // while standalone `addr << 16`, standalone `addr >>a 16`, and `((addr << 8) >>a 8)` all
    // drop provenance to UNROOTED.
    let canon48 = build_shift_test_module(|w, ids| {
        let shl = ids.next_id;
        let sra = ids.next_id + 1;
        emit_inst(
            w,
            OP_SHIFT_LEFT_LOGICAL,
            &[ids.ty_u64, shl, ids.uav_base_u64, ids.c_u32_16],
        );
        emit_inst(
            w,
            OP_SHIFT_RIGHT_ARITHMETIC,
            &[ids.ty_u64, sra, shl, ids.c_u32_16],
        );
        sra
    });
    validate_spirv_if_available("canon48_sign_extend", &canon48);
    assert!(
        !parse_compute_spirv_meta_with_roots(&canon48, Some(&params)).uses_unrooted_bda,
        "((addr << 16) >>a 16) canonical 48-bit sign-extension must preserve provenance"
    );

    let shl16_only = build_shift_test_module(|w, ids| {
        let shl = ids.next_id;
        emit_inst(
            w,
            OP_SHIFT_LEFT_LOGICAL,
            &[ids.ty_u64, shl, ids.uav_base_u64, ids.c_u32_16],
        );
        shl
    });
    validate_spirv_if_available("shl16_only", &shl16_only);
    assert!(
        parse_compute_spirv_meta_with_roots(&shl16_only, Some(&params)).uses_unrooted_bda,
        "standalone addr << 16 must drop provenance"
    );

    let sra16_only = build_shift_test_module(|w, ids| {
        let sra = ids.next_id;
        emit_inst(
            w,
            OP_SHIFT_RIGHT_ARITHMETIC,
            &[ids.ty_u64, sra, ids.uav_base_u64, ids.c_u32_16],
        );
        sra
    });
    validate_spirv_if_available("sra16_only", &sra16_only);
    assert!(
        parse_compute_spirv_meta_with_roots(&sra16_only, Some(&params)).uses_unrooted_bda,
        "standalone addr >>a 16 without prior << 16 must drop provenance"
    );

    let shl8_sra8 = build_shift_test_module(|w, ids| {
        let shl = ids.next_id;
        let sra = ids.next_id + 1;
        emit_inst(
            w,
            OP_SHIFT_LEFT_LOGICAL,
            &[ids.ty_u64, shl, ids.uav_base_u64, ids.c_u32_8],
        );
        emit_inst(
            w,
            OP_SHIFT_RIGHT_ARITHMETIC,
            &[ids.ty_u64, sra, shl, ids.c_u32_8],
        );
        sra
    });
    validate_spirv_if_available("shl8_sra8", &shl8_sra8);
    assert!(
        parse_compute_spirv_meta_with_roots(&shl8_sra8, Some(&params)).uses_unrooted_bda,
        "((addr << 8) >>a 8) must drop provenance"
    );

    // 32-bit `Shl`/`Shr` by 32 must NOT inherit rooted origin (only 64-bit shift-by-32 does).
    for (label, op) in [
        ("u32_shl_32", OP_SHIFT_LEFT_LOGICAL),
        ("u32_lshr_32", OP_SHIFT_RIGHT_LOGICAL),
    ] {
        let spv = build_shift_test_module(|w, ids| {
            let shifted32 = ids.next_id;
            let hi64 = ids.next_id + 1;
            let lo64 = ids.next_id + 2;
            let hi_sh = ids.next_id + 3;
            let addr = ids.next_id + 4;
            emit_inst(w, op, &[ids.ty_u32, shifted32, ids.uav_hi, ids.c_u32_32]);
            emit_inst(w, OP_U_CONVERT, &[ids.ty_u64, hi64, shifted32]);
            emit_inst(w, OP_U_CONVERT, &[ids.ty_u64, lo64, ids.uav_lo]);
            emit_inst(
                w,
                OP_SHIFT_LEFT_LOGICAL,
                &[ids.ty_u64, hi_sh, hi64, ids.c_u32_32],
            );
            emit_inst(w, OP_BITWISE_OR, &[ids.ty_u64, addr, hi_sh, lo64]);
            addr
        });
        validate_spirv_if_available(label, &spv);
        assert!(
            parse_compute_spirv_meta_with_roots(&spv, Some(&params)).uses_unrooted_bda,
            "{label}: 32-bit shift by 32 must drop provenance to UNROOTED"
        );
    }
}

#[test]
fn mutating_va_translated_tracked_separately_from_unknown_root() {
    const OP_TYPE_BOOL: u32 = 20;
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_BITCAST: u32 = 124;
    const OP_I_SUB: u32 = 130;
    const OP_I_ADD_CARRY: u32 = 149;
    const OP_LOGICAL_AND: u32 = 167;
    const OP_U_LESS_THAN_EQUAL: u32 = 178;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_BRANCH: u32 = 249;
    const OP_BRANCH_CONDITIONAL: u32 = 250;

    let params = table_and_uav_root_params();

    let build_mixed = |va_via_convert_u_to_ptr: bool, va_is_write: bool| {
        let mut w = vec![SPIRV_MAGIC, 0x0001_0500, 0, 220, 0];
        let ty_void = 10u32;
        let ty_bool = 13u32;
        let ty_carry = 14u32;
        let ty_u32 = 2u32;
        let ty_u64 = 3u32;
        let ty_v2u32 = 4u32;
        let ty_v4u32 = 5u32;
        let ty_root = 6u32;
        let ty_ptr_pc_root = 7u32;
        let ty_ptr_pc_v2 = 8u32;
        let ty_ptr_pc_v4 = 9u32;
        let ty_ptr_psb_u32 = 11u32;
        let ty_fn = 12u32;
        let main_fn = 1u32;
        let pc_var = 35u32;

        emit_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
        emit_inst(&mut w, OP_CAPABILITY, &[CAP_INT64]);
        emit_inst(
            &mut w,
            OP_CAPABILITY,
            &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES],
        );
        emit_inst(
            &mut w,
            OP_EXTENSION,
            &emit_str_words("SPV_KHR_physical_storage_buffer"),
        );
        emit_inst(
            &mut w,
            OP_MEMORY_MODEL,
            &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER64, MEM_MODEL_GLSL450],
        );
        let mut ep = vec![EXEC_MODEL_GL_COMPUTE, main_fn];
        ep.extend(emit_str_words("main"));
        ep.push(pc_var);
        emit_inst(&mut w, OP_ENTRY_POINT, &ep);
        emit_inst(
            &mut w,
            OP_EXECUTION_MODE,
            &[main_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );
        emit_inst(&mut w, OP_DECORATE, &[ty_root, DEC_BLOCK]);
        emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 0, DEC_OFFSET, 0]);
        emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 1, DEC_OFFSET, 16]);

        emit_inst(&mut w, OP_TYPE_VOID, &[ty_void]);
        emit_inst(&mut w, OP_TYPE_BOOL, &[ty_bool]);
        emit_inst(&mut w, OP_TYPE_INT, &[ty_u32, 32, 0]);
        emit_inst(&mut w, OP_TYPE_INT, &[ty_u64, 64, 0]);
        emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v2u32, ty_u32, 2]);
        emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
        emit_inst(&mut w, OP_TYPE_STRUCT, &[ty_carry, ty_u32, ty_u32]);
        emit_inst(&mut w, OP_TYPE_STRUCT, &[ty_root, ty_v2u32, ty_v4u32]);
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ty_ptr_pc_root, SC_PUSH_CONSTANT, ty_root],
        );
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ty_ptr_pc_v2, SC_PUSH_CONSTANT, ty_v2u32],
        );
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ty_ptr_pc_v4, SC_PUSH_CONSTANT, ty_v4u32],
        );
        emit_inst(&mut w, OP_TYPE_POINTER, &[ty_ptr_psb_u32, SC_PSB, ty_u32]);
        emit_inst(&mut w, OP_TYPE_FUNCTION, &[ty_fn, ty_void]);

        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, 20, 0]); // c_u32_0
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, 21, 1]); // c_u32_1
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, 22, 4]); // c_u32_4
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, 23, 8]); // c_u32_8
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, 24, 32]); // c_u32_32
        emit_inst(&mut w, OP_CONSTANT, &[ty_u64, 27, 4, 0]); // c_u64_4
        emit_inst(&mut w, OP_CONSTANT, &[ty_u64, 30, 0x30, 0]); // c_u64_0x30

        emit_inst(
            &mut w,
            OP_VARIABLE,
            &[ty_ptr_pc_root, pc_var, SC_PUSH_CONSTANT],
        );

        emit_inst(&mut w, OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
        emit_inst(&mut w, OP_LABEL, &[36]);

        // Load TableRooted table_ptr (member 0) and 1-hop load a guest VA, then shift it so it
        // becomes unrooted and gets rewritten by `rewrite_fssm_compute_va_table`.
        emit_inst(&mut w, OP_ACCESS_CHAIN, &[ty_ptr_pc_v2, 40, pc_var, 20]);
        emit_inst(&mut w, OP_LOAD, &[ty_v2u32, 41, 40]);
        emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 42, 41, 0]);
        emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 43, 41, 1]);
        emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, 44, 42]);
        emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, 45, 43]);
        emit_inst(&mut w, OP_SHIFT_LEFT_LOGICAL, &[ty_u64, 46, 45, 24]);
        emit_inst(&mut w, OP_BITWISE_OR, &[ty_u64, 50, 46, 44]);

        emit_inst(&mut w, OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, 60, 50]);
        emit_inst(&mut w, OP_LOAD, &[ty_u32, 54, 60, MEM_ACCESS_ALIGNED, 4]);
        emit_inst(&mut w, OP_I_ADD, &[ty_u64, 61, 50, 27]);
        emit_inst(&mut w, OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, 62, 61]);
        emit_inst(&mut w, OP_LOAD, &[ty_u32, 55, 62, MEM_ACCESS_ALIGNED, 4]);
        emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, 63, 54]);
        emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, 64, 55]);
        emit_inst(&mut w, OP_SHIFT_LEFT_LOGICAL, &[ty_u64, 65, 64, 24]);
        emit_inst(&mut w, OP_BITWISE_OR, &[ty_u64, 56, 65, 63]);
        emit_inst(&mut w, OP_SHIFT_RIGHT_ARITHMETIC, &[ty_u64, 57, 56, 23]);
        emit_inst(&mut w, OP_BITWISE_OR, &[ty_u64, 58, 57, 30]);

        // Load BufferRooted root UAV (member 1: param index 1) -> base uvec2 & size.
        emit_inst(&mut w, OP_ACCESS_CHAIN, &[ty_ptr_pc_v4, 70, pc_var, 21]);
        emit_inst(&mut w, OP_LOAD, &[ty_v4u32, 71, 70]);
        emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 72, 71, 0]);
        emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 73, 71, 1]);
        emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 74, 71, 2]);

        // Exact #715 bounds check on root UAV param 1: (4 <= size) && (0 <= size - 4).
        emit_inst(&mut w, OP_U_LESS_THAN_EQUAL, &[ty_bool, 80, 22, 74]);
        emit_inst(&mut w, OP_I_SUB, &[ty_u32, 81, 74, 22]);
        emit_inst(&mut w, OP_U_LESS_THAN_EQUAL, &[ty_bool, 82, 20, 81]);
        emit_inst(&mut w, OP_LOGICAL_AND, &[ty_bool, 83, 80, 82]);
        emit_inst(&mut w, OP_SELECTION_MERGE, &[92, 0]);
        emit_inst(&mut w, OP_BRANCH_CONDITIONAL, &[83, 90, 92]);

        emit_inst(&mut w, OP_LABEL, &[90]);
        emit_inst(&mut w, OP_I_ADD_CARRY, &[ty_carry, 95, 72, 20]);
        emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 96, 95, 0]);
        emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 97, 95, 1]);
        emit_inst(&mut w, OP_I_ADD, &[ty_u32, 98, 73, 97]);
        emit_inst(&mut w, OP_COMPOSITE_CONSTRUCT, &[ty_v2u32, 100, 96, 98]);
        emit_inst(&mut w, OP_BITCAST, &[ty_ptr_psb_u32, 101, 100]);
        if va_via_convert_u_to_ptr {
            emit_inst(&mut w, OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, 102, 58]);
        } else {
            emit_inst(&mut w, OP_BITCAST, &[ty_ptr_psb_u32, 102, 58]);
        }
        if va_is_write {
            emit_inst(&mut w, OP_STORE, &[102, 21, MEM_ACCESS_ALIGNED, 4]);
            emit_inst(&mut w, OP_STORE, &[101, 21, MEM_ACCESS_ALIGNED, 4]);
        } else {
            emit_inst(&mut w, OP_LOAD, &[ty_u32, 103, 102, MEM_ACCESS_ALIGNED, 4]);
            emit_inst(&mut w, OP_STORE, &[101, 103, MEM_ACCESS_ALIGNED, 4]);
        }
        emit_inst(&mut w, OP_BRANCH, &[92]);

        emit_inst(&mut w, OP_LABEL, &[92]);
        emit_inst(&mut w, OP_RETURN, &[]);
        emit_inst(&mut w, OP_FUNCTION_END, &[]);
        w
    };

    for (label, via_convert) in [("bitcast", false), ("convert_u_to_ptr", true)] {
        let spv = build_mixed(via_convert, true);
        let rewritten = match rewrite_fssm_compute_va_table(&spv, &params) {
            FssmVaRewriteOutcome::Rewritten { words, .. } => words,
            other => panic!("{label}: expected Rewritten, got {other:?}"),
        };
        let meta = parse_compute_spirv_meta_with_roots(&rewritten, Some(&params));
        assert!(
            meta.uses_va_translated_bda,
            "{label}: expected uses_va_translated_bda, got {meta:?}"
        );
        assert!(
            !meta.uses_unguarded_psb_bitcast,
            "{label}: expected !uses_unguarded_psb_bitcast, got {meta:?}"
        );
        assert!(
            meta.uses_guarded_mutating_psb_bitcast,
            "{label}: expected uses_guarded_mutating_psb_bitcast, got {meta:?}"
        );
        assert_eq!(
            meta.mutating_root_param_mask,
            1u64 << 1,
            "{label}: expected root UAV param 1 bit"
        );
        assert!(
            meta.mutating_va_translated,
            "{label}: expected mutating_va_translated == true, got {meta:?}"
        );
        assert!(
            !meta.mutating_unknown_root,
            "{label}: verified VA-helper must NOT poison mutating_unknown_root, got {meta:?}"
        );

        // `root_params == None` still fails closed to unknown (never va_translated).
        let no_roots = parse_compute_spirv_meta_with_roots(&rewritten, None);
        assert!(no_roots.mutating_unknown_root);
        assert!(!no_roots.mutating_va_translated);

        // Read-only VA-translated load alongside a guarded root UAV write must stay
        // `mutating_va_translated == false` and `mutating_unknown_root == false`.
        let ro_spv = build_mixed(via_convert, false);
        let ro_rewritten = match rewrite_fssm_compute_va_table(&ro_spv, &params) {
            FssmVaRewriteOutcome::Rewritten { words, .. } => words,
            other => panic!("{label}_ro: expected Rewritten, got {other:?}"),
        };
        let ro_meta = parse_compute_spirv_meta_with_roots(&ro_rewritten, Some(&params));
        assert!(ro_meta.uses_va_translated_bda);
        assert!(ro_meta.uses_guarded_mutating_psb_bitcast);
        assert_eq!(ro_meta.mutating_root_param_mask, 1u64 << 1);
        assert!(!ro_meta.mutating_va_translated);
        assert!(!ro_meta.mutating_unknown_root);
    }
}

#[derive(Clone, Copy)]
enum RootConstPsbMode {
    GuardedUavPlusConst { use_copy_object: bool },
    UnguardedUavPlusConst,
    StandaloneConstPtr,
    SelectUavOrConst,
    PhiUavOrConst,
    BitwiseOrUavWithConst,
    BitwiseAndUavWithConst,
    UavPlusTableLane0,
    UavPlusResourceHeapLane0,
    UavPlusSamplerHeapLane0,
    UavPlusDescLane2,
    UavPlusDescLane3,
    UavPlusPrivateVaHeaderDword,
}

fn build_root_const_psb_module(
    mode: RootConstPsbMode,
    include_private_va_tail: bool,
) -> (Vec<u32>, Vec<RootParamMeta>) {
    const OP_TYPE_BOOL: u32 = 20;
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_COPY_OBJECT: u32 = 83;
    const OP_BITCAST: u32 = 124;
    const OP_I_SUB: u32 = 130;
    const OP_I_ADD_CARRY: u32 = 149;
    const OP_LOGICAL_AND: u32 = 167;
    const OP_SELECT: u32 = 169;
    const OP_I_NOT_EQUAL: u32 = 171;
    const OP_U_LESS_THAN_EQUAL: u32 = 178;
    const OP_PHI: u32 = 245;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_BRANCH: u32 = 249;
    const OP_BRANCH_CONDITIONAL: u32 = 250;

    // Guest RootBlock layout:
    //   member 0: Table (uvec2 @ 0)               -> param 0
    //   member 1: Constants { dword_count: 2 }    -> param 1 (c0: u32 @ 8, c1: u32 @ 12)
    //   member 2: Constants (c1)
    //   member 3: Uav (uvec4 @ 16)                -> param 2
    //   member 4: ResourceHeap (uvec4 @ 32)       -> param 3
    //   member 5: SamplerHeap (uvec4 @ 48)        -> param 4
    // Optional private tail (when `include_private_va_tail`):
    //   members 6..14: 8 u32 VA-table header dwords @ 64..96
    let params = vec![
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
        },
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::ResourceHeap,
        RootParamMeta::SamplerHeap,
    ];

    let mut w = vec![SPIRV_MAGIC, 0x0001_0500, 0, 300, 0];
    let ty_void = 10u32;
    let ty_bool = 13u32;
    let ty_carry = 14u32;
    let ty_u32 = 2u32;
    let ty_v2u32 = 4u32;
    let ty_v4u32 = 5u32;
    let ty_root = 6u32;
    let ty_ptr_pc_root = 7u32;
    let ty_ptr_pc_v2 = 8u32;
    let ty_ptr_pc_v4 = 9u32;
    let ty_ptr_pc_u32 = 15u32;
    let ty_ptr_psb_u32 = 11u32;
    let ty_fn = 12u32;
    let main_fn = 1u32;
    let pc_var = 35u32;

    emit_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
    emit_inst(&mut w, OP_CAPABILITY, &[CAP_INT64]);
    emit_inst(
        &mut w,
        OP_CAPABILITY,
        &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES],
    );
    emit_inst(
        &mut w,
        OP_EXTENSION,
        &emit_str_words("SPV_KHR_physical_storage_buffer"),
    );
    emit_inst(
        &mut w,
        OP_MEMORY_MODEL,
        &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER64, MEM_MODEL_GLSL450],
    );
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, main_fn];
    ep.extend(emit_str_words("main"));
    ep.push(pc_var);
    emit_inst(&mut w, OP_ENTRY_POINT, &ep);
    emit_inst(
        &mut w,
        OP_EXECUTION_MODE,
        &[main_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );

    emit_inst(&mut w, OP_DECORATE, &[ty_root, DEC_BLOCK]);
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 0, DEC_OFFSET, 0]);
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 1, DEC_OFFSET, 8]);
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 2, DEC_OFFSET, 12]);
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 3, DEC_OFFSET, 16]);
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 4, DEC_OFFSET, 32]);
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 5, DEC_OFFSET, 48]);
    if include_private_va_tail {
        for i in 0..8u32 {
            emit_inst(
                &mut w,
                OP_MEMBER_DECORATE,
                &[ty_root, 6 + i, DEC_OFFSET, 64 + i * 4],
            );
        }
    }

    emit_inst(&mut w, OP_TYPE_VOID, &[ty_void]);
    emit_inst(&mut w, OP_TYPE_BOOL, &[ty_bool]);
    emit_inst(&mut w, OP_TYPE_INT, &[ty_u32, 32, 0]);
    emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v2u32, ty_u32, 2]);
    emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
    emit_inst(&mut w, OP_TYPE_STRUCT, &[ty_carry, ty_u32, ty_u32]);
    let mut root_fields = vec![
        ty_root, ty_v2u32, ty_u32, ty_u32, ty_v4u32, ty_v4u32, ty_v4u32,
    ];
    if include_private_va_tail {
        root_fields.extend(std::iter::repeat_n(ty_u32, 8));
    }
    emit_inst(&mut w, OP_TYPE_STRUCT, &root_fields);
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_root, SC_PUSH_CONSTANT, ty_root],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_v2, SC_PUSH_CONSTANT, ty_v2u32],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_v4, SC_PUSH_CONSTANT, ty_v4u32],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_u32, SC_PUSH_CONSTANT, ty_u32],
    );
    emit_inst(&mut w, OP_TYPE_POINTER, &[ty_ptr_psb_u32, SC_PSB, ty_u32]);
    emit_inst(&mut w, OP_TYPE_FUNCTION, &[ty_fn, ty_void]);

    // Constants 0..=6
    let c0 = 20u32;
    let c1 = 21u32;
    let c2 = 22u32;
    let c3 = 23u32;
    let c4 = 24u32;
    let c5 = 25u32;
    let c6 = 26u32;
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c0, 0]);
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c1, 1]);
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c2, 2]);
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c3, 3]);
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c4, 4]);
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c5, 5]);
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c6, 6]);

    emit_inst(
        &mut w,
        OP_VARIABLE,
        &[ty_ptr_pc_root, pc_var, SC_PUSH_CONSTANT],
    );

    emit_inst(&mut w, OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    emit_inst(&mut w, OP_LABEL, &[36]);

    // Load root UAV (member 3, param index 2).
    emit_inst(&mut w, OP_ACCESS_CHAIN, &[ty_ptr_pc_v4, 40, pc_var, c3]);
    emit_inst(&mut w, OP_LOAD, &[ty_v4u32, 41, 40]);
    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 42, 41, 0]); // uav_lo
    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 43, 41, 1]); // uav_hi
    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 44, 41, 2]); // uav_size

    // Load root constant c0 (member 1) and c1 (member 2).
    let raw_c0_ptr = 50u32;
    emit_inst(
        &mut w,
        OP_ACCESS_CHAIN,
        &[ty_ptr_pc_u32, raw_c0_ptr, pc_var, c1],
    );
    let c0_ptr = if matches!(
        mode,
        RootConstPsbMode::GuardedUavPlusConst {
            use_copy_object: true
        }
    ) {
        emit_inst(&mut w, OP_COPY_OBJECT, &[ty_ptr_pc_u32, 51, raw_c0_ptr]);
        51u32
    } else {
        raw_c0_ptr
    };
    emit_inst(&mut w, OP_LOAD, &[ty_u32, 52, c0_ptr]); // rc0
    emit_inst(&mut w, OP_ACCESS_CHAIN, &[ty_ptr_pc_u32, 53, pc_var, c2]);
    emit_inst(&mut w, OP_LOAD, &[ty_u32, 54, 53]); // rc1

    // Pick scalar source value to combine with uav_lo / test adversarially.
    let offset_id = match mode {
        RootConstPsbMode::UavPlusTableLane0 => {
            emit_inst(&mut w, OP_ACCESS_CHAIN, &[ty_ptr_pc_v2, 60, pc_var, c0]);
            emit_inst(&mut w, OP_LOAD, &[ty_v2u32, 61, 60]);
            emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 62, 61, 0]);
            62u32
        }
        RootConstPsbMode::UavPlusResourceHeapLane0 => {
            emit_inst(&mut w, OP_ACCESS_CHAIN, &[ty_ptr_pc_v4, 60, pc_var, c4]);
            emit_inst(&mut w, OP_LOAD, &[ty_v4u32, 61, 60]);
            emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 62, 61, 0]);
            62u32
        }
        RootConstPsbMode::UavPlusSamplerHeapLane0 => {
            emit_inst(&mut w, OP_ACCESS_CHAIN, &[ty_ptr_pc_v4, 60, pc_var, c5]);
            emit_inst(&mut w, OP_LOAD, &[ty_v4u32, 61, 60]);
            emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 62, 61, 0]);
            62u32
        }
        RootConstPsbMode::UavPlusDescLane2 => {
            emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 62, 41, 2]);
            62u32
        }
        RootConstPsbMode::UavPlusDescLane3 => {
            emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 62, 41, 3]);
            62u32
        }
        RootConstPsbMode::UavPlusPrivateVaHeaderDword => {
            emit_inst(&mut w, OP_ACCESS_CHAIN, &[ty_ptr_pc_u32, 60, pc_var, c6]);
            emit_inst(&mut w, OP_LOAD, &[ty_u32, 62, 60]);
            62u32
        }
        _ => 52u32, // rc0
    };

    // Exact #715 bounds check: (4 <= size) && (offset <= size - 4).
    emit_inst(&mut w, OP_U_LESS_THAN_EQUAL, &[ty_bool, 70, c4, 44]);
    emit_inst(&mut w, OP_I_SUB, &[ty_u32, 71, 44, c4]);
    emit_inst(&mut w, OP_U_LESS_THAN_EQUAL, &[ty_bool, 72, offset_id, 71]);
    emit_inst(&mut w, OP_LOGICAL_AND, &[ty_bool, 73, 70, 72]);

    match mode {
        RootConstPsbMode::UnguardedUavPlusConst => {
            // No selection guard around the OpBitcast.
            emit_inst(&mut w, OP_I_ADD_CARRY, &[ty_carry, 80, 42, offset_id]);
            emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 81, 80, 0]);
            emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 82, 80, 1]);
            emit_inst(&mut w, OP_I_ADD, &[ty_u32, 83, 43, 82]);
            emit_inst(&mut w, OP_COMPOSITE_CONSTRUCT, &[ty_v2u32, 84, 81, 83]);
            emit_inst(&mut w, OP_BITCAST, &[ty_ptr_psb_u32, 85, 84]);
            emit_inst(&mut w, OP_STORE, &[85, c1, MEM_ACCESS_ALIGNED, 4]);
            emit_inst(&mut w, OP_RETURN, &[]);
        }
        RootConstPsbMode::PhiUavOrConst => {
            emit_inst(&mut w, OP_I_NOT_EQUAL, &[ty_bool, 74, 54, c0]);
            emit_inst(&mut w, OP_SELECTION_MERGE, &[92, 0]);
            emit_inst(&mut w, OP_BRANCH_CONDITIONAL, &[74, 90, 91]);

            emit_inst(&mut w, OP_LABEL, &[90]);
            emit_inst(&mut w, OP_BRANCH, &[92]);

            emit_inst(&mut w, OP_LABEL, &[91]);
            emit_inst(&mut w, OP_BRANCH, &[92]);

            emit_inst(&mut w, OP_LABEL, &[92]);
            emit_inst(&mut w, OP_PHI, &[ty_u32, 80, 42, 90, 52, 91]);
            emit_inst(&mut w, OP_COMPOSITE_CONSTRUCT, &[ty_v2u32, 84, 80, 43]);
            emit_inst(&mut w, OP_BITCAST, &[ty_ptr_psb_u32, 85, 84]);
            emit_inst(&mut w, OP_STORE, &[85, c1, MEM_ACCESS_ALIGNED, 4]);
            emit_inst(&mut w, OP_RETURN, &[]);
        }
        _ => {
            emit_inst(&mut w, OP_SELECTION_MERGE, &[92, 0]);
            emit_inst(&mut w, OP_BRANCH_CONDITIONAL, &[73, 90, 92]);

            emit_inst(&mut w, OP_LABEL, &[90]);
            let vec_id = match mode {
                RootConstPsbMode::StandaloneConstPtr => {
                    emit_inst(&mut w, OP_COMPOSITE_CONSTRUCT, &[ty_v2u32, 84, 52, 54]);
                    84u32
                }
                RootConstPsbMode::SelectUavOrConst => {
                    emit_inst(&mut w, OP_I_NOT_EQUAL, &[ty_bool, 74, 54, c0]);
                    emit_inst(&mut w, OP_SELECT, &[ty_u32, 80, 74, 42, 52]);
                    emit_inst(&mut w, OP_COMPOSITE_CONSTRUCT, &[ty_v2u32, 84, 80, 43]);
                    84u32
                }
                RootConstPsbMode::BitwiseOrUavWithConst => {
                    emit_inst(&mut w, OP_BITWISE_OR, &[ty_u32, 80, 42, 52]);
                    emit_inst(&mut w, OP_COMPOSITE_CONSTRUCT, &[ty_v2u32, 84, 80, 43]);
                    84u32
                }
                RootConstPsbMode::BitwiseAndUavWithConst => {
                    emit_inst(&mut w, OP_BITWISE_AND, &[ty_u32, 80, 42, 52]);
                    emit_inst(&mut w, OP_COMPOSITE_CONSTRUCT, &[ty_v2u32, 84, 80, 43]);
                    84u32
                }
                _ => {
                    emit_inst(&mut w, OP_I_ADD_CARRY, &[ty_carry, 80, 42, offset_id]);
                    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 81, 80, 0]);
                    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 82, 80, 1]);
                    emit_inst(&mut w, OP_I_ADD, &[ty_u32, 83, 43, 82]);
                    emit_inst(&mut w, OP_COMPOSITE_CONSTRUCT, &[ty_v2u32, 84, 81, 83]);
                    84u32
                }
            };
            emit_inst(&mut w, OP_BITCAST, &[ty_ptr_psb_u32, 85, vec_id]);
            emit_inst(&mut w, OP_STORE, &[85, c1, MEM_ACCESS_ALIGNED, 4]);
            emit_inst(&mut w, OP_BRANCH, &[92]);

            emit_inst(&mut w, OP_LABEL, &[92]);
            emit_inst(&mut w, OP_RETURN, &[]);
        }
    }

    emit_inst(&mut w, OP_FUNCTION_END, &[]);
    (w, params)
}

#[test]
fn root_const_scalar_offset_preserves_root_uav_provenance() {
    // Positive 1: #715-bounds-checked root_uav + RootParamMeta::Constants offset.
    // Positive 3: OpCopyObject on the RootParamMeta::Constants access chain pointer.
    for (label, use_copy_object) in [
        ("direct_const_scalar", false),
        ("copy_object_const_scalar", true),
    ] {
        let (spv, params) = build_root_const_psb_module(
            RootConstPsbMode::GuardedUavPlusConst { use_copy_object },
            false,
        );
        validate_spirv_if_available(label, &spv);
        let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&params));
        assert!(
            !meta.uses_unrooted_bda,
            "{label}: expected !uses_unrooted_bda, got {meta:?}"
        );
        assert!(
            !meta.uses_unguarded_psb_bitcast,
            "{label}: expected !uses_unguarded_psb_bitcast, got {meta:?}"
        );
        assert!(
            meta.uses_guarded_mutating_psb_bitcast,
            "{label}: expected uses_guarded_mutating_psb_bitcast, got {meta:?}"
        );
        assert_eq!(
            meta.mutating_root_param_mask,
            1u64 << 2,
            "{label}: expected root UAV param 2 bit, got {meta:?}"
        );
        assert!(
            !meta.mutating_unknown_root,
            "{label}: RootParamMeta::Constants scalar offset must NOT poison mutating_unknown_root, got {meta:?}"
        );
        assert!(!meta.mutating_va_translated);

        // `root_params == None` must still fail closed.
        let no_roots = parse_compute_spirv_meta_with_roots(&spv, None);
        assert!(
            no_roots.mutating_unknown_root,
            "{label}: root_params == None must fail closed"
        );
        assert_eq!(no_roots.mutating_root_param_mask, 0);
    }
}

#[test]
fn root_const_scalar_mixed_with_verified_va_atomic_write() {
    const OP_TYPE_BOOL: u32 = 20;
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_BITCAST: u32 = 124;
    const OP_I_SUB: u32 = 130;
    const OP_I_ADD_CARRY: u32 = 149;
    const OP_LOGICAL_AND: u32 = 167;
    const OP_U_LESS_THAN_EQUAL: u32 = 178;
    const OP_ATOMIC_I_ADD: u32 = 234;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_BRANCH: u32 = 249;
    const OP_BRANCH_CONDITIONAL: u32 = 250;
    const SCOPE_DEVICE: u32 = 1;
    const SEM_NONE: u32 = 0;

    let params = vec![
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
        },
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        },
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ];

    let mut w = vec![SPIRV_MAGIC, 0x0001_0500, 0, 260, 0];
    let ty_void = 10u32;
    let ty_bool = 13u32;
    let ty_carry = 14u32;
    let ty_u32 = 2u32;
    let ty_u64 = 3u32;
    let ty_v2u32 = 4u32;
    let ty_v4u32 = 5u32;
    let ty_root = 6u32;
    let ty_ptr_pc_root = 7u32;
    let ty_ptr_pc_v2 = 8u32;
    let ty_ptr_pc_u32 = 15u32;
    let ty_ptr_pc_v4 = 9u32;
    let ty_ptr_psb_u32 = 11u32;
    let ty_fn = 12u32;
    let main_fn = 1u32;
    let pc_var = 35u32;

    emit_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
    emit_inst(&mut w, OP_CAPABILITY, &[CAP_INT64]);
    emit_inst(
        &mut w,
        OP_CAPABILITY,
        &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES],
    );
    emit_inst(
        &mut w,
        OP_EXTENSION,
        &emit_str_words("SPV_KHR_physical_storage_buffer"),
    );
    emit_inst(
        &mut w,
        OP_MEMORY_MODEL,
        &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER64, MEM_MODEL_GLSL450],
    );
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, main_fn];
    ep.extend(emit_str_words("main"));
    ep.push(pc_var);
    emit_inst(&mut w, OP_ENTRY_POINT, &ep);
    emit_inst(
        &mut w,
        OP_EXECUTION_MODE,
        &[main_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );
    emit_inst(&mut w, OP_DECORATE, &[ty_root, DEC_BLOCK]);
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 0, DEC_OFFSET, 0]);
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 1, DEC_OFFSET, 8]);
    emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 2, DEC_OFFSET, 16]);

    emit_inst(&mut w, OP_TYPE_VOID, &[ty_void]);
    emit_inst(&mut w, OP_TYPE_BOOL, &[ty_bool]);
    emit_inst(&mut w, OP_TYPE_INT, &[ty_u32, 32, 0]);
    emit_inst(&mut w, OP_TYPE_INT, &[ty_u64, 64, 0]);
    emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v2u32, ty_u32, 2]);
    emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
    emit_inst(&mut w, OP_TYPE_STRUCT, &[ty_carry, ty_u32, ty_u32]);
    emit_inst(
        &mut w,
        OP_TYPE_STRUCT,
        &[ty_root, ty_v2u32, ty_u32, ty_v4u32],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_root, SC_PUSH_CONSTANT, ty_root],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_v2, SC_PUSH_CONSTANT, ty_v2u32],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_u32, SC_PUSH_CONSTANT, ty_u32],
    );
    emit_inst(
        &mut w,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_v4, SC_PUSH_CONSTANT, ty_v4u32],
    );
    emit_inst(&mut w, OP_TYPE_POINTER, &[ty_ptr_psb_u32, SC_PSB, ty_u32]);
    emit_inst(&mut w, OP_TYPE_FUNCTION, &[ty_fn, ty_void]);

    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, 20, 0]); // c_u32_0
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, 21, 1]); // c_u32_1
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, 22, 2]); // c_u32_2
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, 23, 4]); // c_u32_4
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, 24, 8]); // c_u32_8
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, 25, 32]); // c_u32_32
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, 26, SCOPE_DEVICE]);
    emit_inst(&mut w, OP_CONSTANT, &[ty_u32, 27, SEM_NONE]);
    emit_inst(&mut w, OP_CONSTANT, &[ty_u64, 28, 4, 0]); // c_u64_4
    emit_inst(&mut w, OP_CONSTANT, &[ty_u64, 29, 0x30, 0]); // c_u64_0x30

    emit_inst(
        &mut w,
        OP_VARIABLE,
        &[ty_ptr_pc_root, pc_var, SC_PUSH_CONSTANT],
    );

    emit_inst(&mut w, OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    emit_inst(&mut w, OP_LABEL, &[36]);

    // 1-hop load a guest VA from Table (member 0), shift to force VA-table rewrite.
    emit_inst(&mut w, OP_ACCESS_CHAIN, &[ty_ptr_pc_v2, 40, pc_var, 20]);
    emit_inst(&mut w, OP_LOAD, &[ty_v2u32, 41, 40]);
    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 42, 41, 0]);
    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 43, 41, 1]);
    emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, 44, 42]);
    emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, 45, 43]);
    emit_inst(&mut w, OP_SHIFT_LEFT_LOGICAL, &[ty_u64, 46, 45, 25]);
    emit_inst(&mut w, OP_BITWISE_OR, &[ty_u64, 50, 46, 44]);

    emit_inst(&mut w, OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, 60, 50]);
    emit_inst(&mut w, OP_LOAD, &[ty_u32, 54, 60, MEM_ACCESS_ALIGNED, 4]);
    emit_inst(&mut w, OP_I_ADD, &[ty_u64, 61, 50, 28]);
    emit_inst(&mut w, OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, 62, 61]);
    emit_inst(&mut w, OP_LOAD, &[ty_u32, 55, 62, MEM_ACCESS_ALIGNED, 4]);
    emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, 63, 54]);
    emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, 64, 55]);
    emit_inst(&mut w, OP_SHIFT_LEFT_LOGICAL, &[ty_u64, 65, 64, 25]);
    emit_inst(&mut w, OP_BITWISE_OR, &[ty_u64, 56, 65, 63]);
    emit_inst(&mut w, OP_SHIFT_RIGHT_ARITHMETIC, &[ty_u64, 57, 56, 24]);
    emit_inst(&mut w, OP_BITWISE_OR, &[ty_u64, 58, 57, 29]);

    // Load scalar RootParamMeta::Constants (member 1, param 1).
    emit_inst(&mut w, OP_ACCESS_CHAIN, &[ty_ptr_pc_u32, 66, pc_var, 21]);
    emit_inst(&mut w, OP_LOAD, &[ty_u32, 67, 66]);

    // Load BufferRooted root UAV (member 2, param 2).
    emit_inst(&mut w, OP_ACCESS_CHAIN, &[ty_ptr_pc_v4, 70, pc_var, 22]);
    emit_inst(&mut w, OP_LOAD, &[ty_v4u32, 71, 70]);
    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 72, 71, 0]);
    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 73, 71, 1]);
    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 74, 71, 2]);

    // #715 bounds check: (4 <= size) && (rc0 <= size - 4).
    emit_inst(&mut w, OP_U_LESS_THAN_EQUAL, &[ty_bool, 80, 23, 74]);
    emit_inst(&mut w, OP_I_SUB, &[ty_u32, 81, 74, 23]);
    emit_inst(&mut w, OP_U_LESS_THAN_EQUAL, &[ty_bool, 82, 67, 81]);
    emit_inst(&mut w, OP_LOGICAL_AND, &[ty_bool, 83, 80, 82]);
    emit_inst(&mut w, OP_SELECTION_MERGE, &[92, 0]);
    emit_inst(&mut w, OP_BRANCH_CONDITIONAL, &[83, 90, 92]);

    emit_inst(&mut w, OP_LABEL, &[90]);
    emit_inst(&mut w, OP_I_ADD_CARRY, &[ty_carry, 95, 72, 67]);
    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 96, 95, 0]);
    emit_inst(&mut w, OP_COMPOSITE_EXTRACT, &[ty_u32, 97, 95, 1]);
    emit_inst(&mut w, OP_I_ADD, &[ty_u32, 98, 73, 97]);
    emit_inst(&mut w, OP_COMPOSITE_CONSTRUCT, &[ty_v2u32, 100, 96, 98]);
    emit_inst(&mut w, OP_BITCAST, &[ty_ptr_psb_u32, 101, 100]);
    emit_inst(&mut w, OP_BITCAST, &[ty_ptr_psb_u32, 102, 58]);
    emit_inst(&mut w, OP_ATOMIC_I_ADD, &[ty_u32, 103, 102, 26, 27, 21]);
    emit_inst(&mut w, OP_STORE, &[101, 103, MEM_ACCESS_ALIGNED, 4]);
    emit_inst(&mut w, OP_BRANCH, &[92]);

    emit_inst(&mut w, OP_LABEL, &[92]);
    emit_inst(&mut w, OP_RETURN, &[]);
    emit_inst(&mut w, OP_FUNCTION_END, &[]);

    validate_spirv_if_available("root_const_mixed_va_atomic", &w);
    let rewritten = match rewrite_fssm_compute_va_table(&w, &params) {
        FssmVaRewriteOutcome::Rewritten { words, .. } => words,
        other => panic!("expected Rewritten, got {other:?}"),
    };
    validate_spirv_if_available("root_const_mixed_va_atomic_rewritten", &rewritten);
    let meta = parse_compute_spirv_meta_with_roots(&rewritten, Some(&params));
    assert!(meta.uses_va_translated_bda, "{meta:?}");
    assert!(!meta.uses_unguarded_psb_bitcast, "{meta:?}");
    assert!(meta.uses_guarded_mutating_psb_bitcast, "{meta:?}");
    assert_eq!(meta.mutating_root_param_mask, 1u64 << 2, "{meta:?}");
    assert!(meta.mutating_va_translated, "{meta:?}");
    assert!(!meta.mutating_unknown_root, "{meta:?}");
}

#[test]
fn root_const_scalar_adversarial_cases_fail_closed() {
    // Negative 1: 64-bit pointer assembled solely from two RootParamMeta::Constants dwords.
    let (standalone, params) =
        build_root_const_psb_module(RootConstPsbMode::StandaloneConstPtr, false);
    validate_spirv_if_available("standalone_const_ptr", &standalone);
    let m1 = parse_compute_spirv_meta_with_roots(&standalone, Some(&params));
    assert!(
        m1.uses_unrooted_bda,
        "standalone root-const pointer must set uses_unrooted_bda: {m1:?}"
    );
    assert!(
        m1.mutating_unknown_root,
        "standalone root-const pointer must set mutating_unknown_root: {m1:?}"
    );

    // Negative 2 & 3: OpSelect, OpPhi, OpBitwiseOr, OpBitwiseAnd mixing root UAV with root const.
    for (label, mode) in [
        ("select_uav_or_const", RootConstPsbMode::SelectUavOrConst),
        ("phi_uav_or_const", RootConstPsbMode::PhiUavOrConst),
        (
            "bitwise_or_uav_with_const",
            RootConstPsbMode::BitwiseOrUavWithConst,
        ),
        (
            "bitwise_and_uav_with_const",
            RootConstPsbMode::BitwiseAndUavWithConst,
        ),
    ] {
        let (spv, params) = build_root_const_psb_module(mode, false);
        validate_spirv_if_available(label, &spv);
        let m = parse_compute_spirv_meta_with_roots(&spv, Some(&params));
        assert!(
            m.mutating_unknown_root,
            "{label}: must remain mutating_unknown_root == true, got {m:?}"
        );
    }

    // Negative 4: Table, ResourceHeap, SamplerHeap, desc uvec4 lane 2/3, appended private
    // VA-table header dword must all stay mutating_unknown_root == true.
    for (label, mode, private_tail) in [
        (
            "uav_plus_table_lane0",
            RootConstPsbMode::UavPlusTableLane0,
            false,
        ),
        (
            "uav_plus_resource_heap_lane0",
            RootConstPsbMode::UavPlusResourceHeapLane0,
            false,
        ),
        (
            "uav_plus_sampler_heap_lane0",
            RootConstPsbMode::UavPlusSamplerHeapLane0,
            false,
        ),
        (
            "uav_plus_desc_lane2",
            RootConstPsbMode::UavPlusDescLane2,
            false,
        ),
        (
            "uav_plus_desc_lane3",
            RootConstPsbMode::UavPlusDescLane3,
            false,
        ),
        (
            "uav_plus_private_va_header_dword",
            RootConstPsbMode::UavPlusPrivateVaHeaderDword,
            true,
        ),
    ] {
        let (spv, params) = build_root_const_psb_module(mode, private_tail);
        validate_spirv_if_available(label, &spv);
        let m = parse_compute_spirv_meta_with_roots(&spv, Some(&params));
        assert!(
            m.mutating_unknown_root,
            "{label}: must remain mutating_unknown_root == true, got {m:?}"
        );
    }

    // Negative 5: root_uav + RootParamMeta::Constants WITHOUT #715 bounds check.
    let (unguarded, params) =
        build_root_const_psb_module(RootConstPsbMode::UnguardedUavPlusConst, false);
    validate_spirv_if_available("unguarded_uav_plus_const", &unguarded);
    let m5 = parse_compute_spirv_meta_with_roots(&unguarded, Some(&params));
    assert!(
        m5.uses_unguarded_psb_bitcast,
        "unguarded root_uav + root_const must set uses_unguarded_psb_bitcast: {m5:?}"
    );
}

#[test]
fn bvh_telemetry_va_table_guard_accepts_slots_0_through_15_chained_select_and_rejects_oob_or_bad_addend()
 {
    const OP_TYPE_BOOL: u32 = 20;
    const OP_CONSTANT_TRUE: u32 = 41;
    const OP_CONSTANT_FALSE: u32 = 42;
    const OP_FUNCTION_PARAMETER: u32 = 55;
    const OP_FUNCTION_CALL: u32 = 57;
    const OP_SELECT: u32 = 169;
    const OP_I_NOT_EQUAL: u32 = 171;
    const OP_ATOMIC_I_ADD: u32 = 234;
    const OP_PHI: u32 = 245;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_BRANCH: u32 = 249;
    const OP_BRANCH_CONDITIONAL: u32 = 250;
    const OP_RETURN_VALUE: u32 = 254;
    const FUNC_CONTROL_DONT_INLINE: u32 = 2;

    let params = vec![RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    }];

    let build_telem_module = |offset_bytes: u64, addend: u32| -> Vec<u32> {
        let mut w = vec![SPIRV_MAGIC, 0x0001_0500, 0, 120, 0];
        let main_fn = 1u32;
        let atomic_fn = 2u32;
        let helper_fn = 3u32;

        let ty_void = 10u32;
        let ty_bool = 11u32;
        let ty_u32 = 12u32;
        let ty_u64 = 13u32;
        let ty_v4u32 = 14u32;
        let ty_root = 15u32;
        let ty_ptr_pc_root = 16u32;
        let ty_ptr_pc_u32 = 17u32;
        let ty_ptr_psb_u32 = 18u32;
        let ty_fn_void = 19u32;
        let ty_fn_atomic = 20u32;
        let ty_fn_helper = 21u32;

        let c_u32_0 = 30u32;
        let c_u32_1 = 31u32;
        let c_u32_2 = 32u32;
        let c_u64_0 = 33u32;
        let c_u64_32 = 34u32;
        let c_u64_off = 35u32;
        let pc_var = 36u32;
        let c_u32_addend = 37u32;

        emit_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
        emit_inst(&mut w, OP_CAPABILITY, &[CAP_INT64]);
        emit_inst(
            &mut w,
            OP_CAPABILITY,
            &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES],
        );
        emit_inst(
            &mut w,
            OP_EXTENSION,
            &emit_str_words("SPV_KHR_physical_storage_buffer"),
        );
        emit_inst(
            &mut w,
            OP_MEMORY_MODEL,
            &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER64, MEM_MODEL_GLSL450],
        );
        let mut ep = vec![EXEC_MODEL_GL_COMPUTE, main_fn];
        ep.extend(emit_str_words("main"));
        ep.push(pc_var);
        emit_inst(&mut w, OP_ENTRY_POINT, &ep);
        emit_inst(
            &mut w,
            OP_EXECUTION_MODE,
            &[main_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );

        emit_inst(&mut w, OP_DECORATE, &[ty_root, DEC_BLOCK]);
        emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 0, DEC_OFFSET, 0]);
        emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 1, DEC_OFFSET, 16]);
        emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 2, DEC_OFFSET, 20]);

        emit_inst(&mut w, OP_TYPE_VOID, &[ty_void]);
        emit_inst(&mut w, OP_TYPE_BOOL, &[ty_bool]);
        emit_inst(&mut w, OP_TYPE_INT, &[ty_u32, 32, 0]);
        emit_inst(&mut w, OP_TYPE_INT, &[ty_u64, 64, 0]);
        emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
        emit_inst(&mut w, OP_TYPE_STRUCT, &[ty_root, ty_v4u32, ty_u32, ty_u32]);
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ty_ptr_pc_root, SC_PUSH_CONSTANT, ty_root],
        );
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ty_ptr_pc_u32, SC_PUSH_CONSTANT, ty_u32],
        );
        emit_inst(&mut w, OP_TYPE_POINTER, &[ty_ptr_psb_u32, SC_PSB, ty_u32]);
        emit_inst(&mut w, OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
        emit_inst(
            &mut w,
            OP_TYPE_FUNCTION,
            &[ty_fn_atomic, ty_u32, ty_u64, ty_u32, ty_bool],
        );
        emit_inst(&mut w, OP_TYPE_FUNCTION, &[ty_fn_helper, ty_void, ty_u64]);

        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c_u32_2, 2]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c_u32_addend, addend]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u64, c_u64_0, 0, 0]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u64, c_u64_32, 32, 0]);
        emit_inst(
            &mut w,
            OP_CONSTANT,
            &[
                ty_u64,
                c_u64_off,
                offset_bytes as u32,
                (offset_bytes >> 32) as u32,
            ],
        );
        emit_inst(
            &mut w,
            OP_VARIABLE,
            &[ty_ptr_pc_root, pc_var, SC_PUSH_CONSTANT],
        );

        // DontInline guarded_phys_atomic_helper(u64 addr, u32 val, bool allowed) -> u32
        emit_inst(
            &mut w,
            OP_FUNCTION,
            &[ty_u32, atomic_fn, FUNC_CONTROL_DONT_INLINE, ty_fn_atomic],
        );
        emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_u64, 40]);
        emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_u32, 41]);
        emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_bool, 42]);
        emit_inst(&mut w, OP_LABEL, &[43]);
        emit_inst(&mut w, OP_SELECTION_MERGE, &[45, 0]);
        emit_inst(&mut w, OP_BRANCH_CONDITIONAL, &[42, 44, 45]);
        emit_inst(&mut w, OP_LABEL, &[44]);
        emit_inst(&mut w, OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, 46, 40]);
        emit_inst(
            &mut w,
            OP_ATOMIC_I_ADD,
            &[ty_u32, 47, 46, c_u32_1, c_u32_0, 41],
        );
        emit_inst(&mut w, OP_BRANCH, &[45]);
        emit_inst(&mut w, OP_LABEL, &[45]);
        emit_inst(&mut w, OP_PHI, &[ty_u32, 48, 47, 44, c_u32_0, 43]);
        emit_inst(&mut w, OP_RETURN_VALUE, &[48]);
        emit_inst(&mut w, OP_FUNCTION_END, &[]);

        // helper(u64 telem_bda) -> void
        emit_inst(
            &mut w,
            OP_FUNCTION,
            &[ty_void, helper_fn, FUNC_CONTROL_DONT_INLINE, ty_fn_helper],
        );
        emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_u64, 50]);
        emit_inst(&mut w, OP_LABEL, &[51]);
        emit_inst(&mut w, OP_I_NOT_EQUAL, &[ty_bool, 52, 50, c_u64_0]);
        emit_inst(&mut w, OP_I_ADD, &[ty_u64, 53, 50, c_u64_off]);
        emit_inst(
            &mut w,
            OP_FUNCTION_CALL,
            &[ty_u32, 54, atomic_fn, 53, c_u32_addend, 52],
        );
        emit_inst(&mut w, OP_RETURN, &[]);
        emit_inst(&mut w, OP_FUNCTION_END, &[]);

        // main() -> load (telem_lo, telem_hi), assemble BDA, call helper(bda)
        emit_inst(&mut w, OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn_void]);
        emit_inst(&mut w, OP_LABEL, &[60]);
        emit_inst(
            &mut w,
            OP_ACCESS_CHAIN,
            &[ty_ptr_pc_u32, 61, pc_var, c_u32_1],
        );
        emit_inst(&mut w, OP_LOAD, &[ty_u32, 62, 61]);
        emit_inst(
            &mut w,
            OP_ACCESS_CHAIN,
            &[ty_ptr_pc_u32, 63, pc_var, c_u32_2],
        );
        emit_inst(&mut w, OP_LOAD, &[ty_u32, 64, 63]);
        emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, 65, 62]);
        emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, 66, 64]);
        emit_inst(&mut w, OP_SHIFT_LEFT_LOGICAL, &[ty_u64, 67, 66, c_u64_32]);
        emit_inst(&mut w, OP_BITWISE_OR, &[ty_u64, 68, 65, 67]);
        emit_inst(&mut w, OP_FUNCTION_CALL, &[ty_void, 69, helper_fn, 68]);
        emit_inst(&mut w, OP_RETURN, &[]);
        emit_inst(&mut w, OP_FUNCTION_END, &[]);

        w
    };

    // All 16 Gantry `#236` BVH telemetry slots ({0..=60} step 4) must pass with addend == 1.
    for valid_off in (0u64..=60).step_by(4) {
        let spv = build_telem_module(valid_off, 1);
        validate_spirv_if_available(&format!("bvh_telem_off_{valid_off}"), &spv);
        let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&params));
        assert_eq!(
            meta.bvh_telemetry_root_param,
            Some(1),
            "valid Gantry slot offset {valid_off} must pass va_table_guard: {meta:?}"
        );
        assert!(!meta.uses_unrooted_bda, "offset {valid_off}: {meta:?}");
        assert!(
            !meta.uses_unguarded_psb_bitcast,
            "offset {valid_off}: {meta:?}"
        );
    }

    // Misaligned offsets and slots >= 64 (including Nyxia F_va offsets 64/68/72 in a non-F_va
    // helper!) MUST fail closed.
    for invalid_off in [2u64, 26, 62, 64, 68, 72, 76, 80] {
        let spv = build_telem_module(invalid_off, 1);
        validate_spirv_if_available(&format!("bvh_telem_invalid_off_{invalid_off}"), &spv);
        let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&params));
        assert_eq!(
            meta.bvh_telemetry_root_param, None,
            "out-of-bounds or misaligned Gantry telemetry offset {invalid_off} must fail closed: {meta:?}"
        );
    }

    // Non-1 addend MUST fail closed even on a valid slot offset.
    {
        let spv = build_telem_module(16, 2);
        validate_spirv_if_available("bvh_telem_bad_addend", &spv);
        let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&params));
        assert_eq!(
            meta.bvh_telemetry_root_param, None,
            "non-1 telemetry atomic addend must fail closed: {meta:?}"
        );
    }

    // Chained 3-deep `OpSelect` offset derivation (matching Gantry #236's box-outcome / child-tag
    // selectors): valid when all leaves are in {0..=60} step 4, fail-closed when any leaf is >= 64.
    let build_chained_select_module = |leaves: [u64; 4]| -> Vec<u32> {
        let mut w = vec![SPIRV_MAGIC, 0x0001_0500, 0, 140, 0];
        let main_fn = 1u32;
        let atomic_fn = 2u32;
        let helper_fn = 3u32;

        let ty_void = 10u32;
        let ty_bool = 11u32;
        let ty_u32 = 12u32;
        let ty_u64 = 13u32;
        let ty_v4u32 = 14u32;
        let ty_root = 15u32;
        let ty_ptr_pc_root = 16u32;
        let ty_ptr_pc_u32 = 17u32;
        let ty_ptr_psb_u32 = 18u32;
        let ty_fn_void = 19u32;
        let ty_fn_atomic = 20u32;
        let ty_fn_helper = 21u32;

        let c_u32_0 = 30u32;
        let c_u32_1 = 31u32;
        let c_u32_2 = 32u32;
        let c_u64_0 = 33u32;
        let c_u64_32 = 34u32;
        let c_true = 35u32;
        let c_false = 36u32;
        let c_leaf = [37u32, 38u32, 39u32, 40u32];
        let pc_var = 41u32;

        emit_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
        emit_inst(&mut w, OP_CAPABILITY, &[CAP_INT64]);
        emit_inst(
            &mut w,
            OP_CAPABILITY,
            &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES],
        );
        emit_inst(
            &mut w,
            OP_EXTENSION,
            &emit_str_words("SPV_KHR_physical_storage_buffer"),
        );
        emit_inst(
            &mut w,
            OP_MEMORY_MODEL,
            &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER64, MEM_MODEL_GLSL450],
        );
        let mut ep = vec![EXEC_MODEL_GL_COMPUTE, main_fn];
        ep.extend(emit_str_words("main"));
        ep.push(pc_var);
        emit_inst(&mut w, OP_ENTRY_POINT, &ep);
        emit_inst(
            &mut w,
            OP_EXECUTION_MODE,
            &[main_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );

        emit_inst(&mut w, OP_DECORATE, &[ty_root, DEC_BLOCK]);
        emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 0, DEC_OFFSET, 0]);
        emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 1, DEC_OFFSET, 16]);
        emit_inst(&mut w, OP_MEMBER_DECORATE, &[ty_root, 2, DEC_OFFSET, 20]);

        emit_inst(&mut w, OP_TYPE_VOID, &[ty_void]);
        emit_inst(&mut w, OP_TYPE_BOOL, &[ty_bool]);
        emit_inst(&mut w, OP_TYPE_INT, &[ty_u32, 32, 0]);
        emit_inst(&mut w, OP_TYPE_INT, &[ty_u64, 64, 0]);
        emit_inst(&mut w, OP_TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
        emit_inst(&mut w, OP_TYPE_STRUCT, &[ty_root, ty_v4u32, ty_u32, ty_u32]);
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ty_ptr_pc_root, SC_PUSH_CONSTANT, ty_root],
        );
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[ty_ptr_pc_u32, SC_PUSH_CONSTANT, ty_u32],
        );
        emit_inst(&mut w, OP_TYPE_POINTER, &[ty_ptr_psb_u32, SC_PSB, ty_u32]);
        emit_inst(&mut w, OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
        emit_inst(
            &mut w,
            OP_TYPE_FUNCTION,
            &[ty_fn_atomic, ty_u32, ty_u64, ty_u32, ty_bool],
        );
        emit_inst(&mut w, OP_TYPE_FUNCTION, &[ty_fn_helper, ty_void, ty_u64]);

        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c_u32_2, 2]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u64, c_u64_0, 0, 0]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u64, c_u64_32, 32, 0]);
        emit_inst(&mut w, OP_CONSTANT_TRUE, &[ty_bool, c_true]);
        emit_inst(&mut w, OP_CONSTANT_FALSE, &[ty_bool, c_false]);
        for (i, &lv) in leaves.iter().enumerate() {
            emit_inst(
                &mut w,
                OP_CONSTANT,
                &[ty_u64, c_leaf[i], lv as u32, (lv >> 32) as u32],
            );
        }
        emit_inst(
            &mut w,
            OP_VARIABLE,
            &[ty_ptr_pc_root, pc_var, SC_PUSH_CONSTANT],
        );

        // atomic_fn
        emit_inst(
            &mut w,
            OP_FUNCTION,
            &[ty_u32, atomic_fn, FUNC_CONTROL_DONT_INLINE, ty_fn_atomic],
        );
        emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_u64, 50]);
        emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_u32, 51]);
        emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_bool, 52]);
        emit_inst(&mut w, OP_LABEL, &[53]);
        emit_inst(&mut w, OP_SELECTION_MERGE, &[55, 0]);
        emit_inst(&mut w, OP_BRANCH_CONDITIONAL, &[52, 54, 55]);
        emit_inst(&mut w, OP_LABEL, &[54]);
        emit_inst(&mut w, OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, 56, 50]);
        emit_inst(
            &mut w,
            OP_ATOMIC_I_ADD,
            &[ty_u32, 57, 56, c_u32_1, c_u32_0, 51],
        );
        emit_inst(&mut w, OP_BRANCH, &[55]);
        emit_inst(&mut w, OP_LABEL, &[55]);
        emit_inst(&mut w, OP_PHI, &[ty_u32, 58, 57, 54, c_u32_0, 53]);
        emit_inst(&mut w, OP_RETURN_VALUE, &[58]);
        emit_inst(&mut w, OP_FUNCTION_END, &[]);

        // helper(u64 telem_bda) -> 3-deep chained OpSelect
        emit_inst(
            &mut w,
            OP_FUNCTION,
            &[ty_void, helper_fn, FUNC_CONTROL_DONT_INLINE, ty_fn_helper],
        );
        emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_u64, 60]);
        emit_inst(&mut w, OP_LABEL, &[61]);
        emit_inst(&mut w, OP_I_NOT_EQUAL, &[ty_bool, 62, 60, c_u64_0]);
        emit_inst(
            &mut w,
            OP_SELECT,
            &[ty_u64, 63, c_true, c_leaf[0], c_leaf[1]],
        );
        emit_inst(&mut w, OP_SELECT, &[ty_u64, 64, c_false, c_leaf[2], 63]);
        emit_inst(&mut w, OP_SELECT, &[ty_u64, 65, 62, 64, c_leaf[3]]);
        emit_inst(&mut w, OP_I_ADD, &[ty_u64, 66, 60, 65]);
        emit_inst(
            &mut w,
            OP_FUNCTION_CALL,
            &[ty_u32, 67, atomic_fn, 66, c_u32_1, 62],
        );
        emit_inst(&mut w, OP_RETURN, &[]);
        emit_inst(&mut w, OP_FUNCTION_END, &[]);

        // main
        emit_inst(&mut w, OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn_void]);
        emit_inst(&mut w, OP_LABEL, &[70]);
        emit_inst(
            &mut w,
            OP_ACCESS_CHAIN,
            &[ty_ptr_pc_u32, 71, pc_var, c_u32_1],
        );
        emit_inst(&mut w, OP_LOAD, &[ty_u32, 72, 71]);
        emit_inst(
            &mut w,
            OP_ACCESS_CHAIN,
            &[ty_ptr_pc_u32, 73, pc_var, c_u32_2],
        );
        emit_inst(&mut w, OP_LOAD, &[ty_u32, 74, 73]);
        emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, 75, 72]);
        emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, 76, 74]);
        emit_inst(&mut w, OP_SHIFT_LEFT_LOGICAL, &[ty_u64, 77, 76, c_u64_32]);
        emit_inst(&mut w, OP_BITWISE_OR, &[ty_u64, 78, 75, 77]);
        emit_inst(&mut w, OP_FUNCTION_CALL, &[ty_void, 79, helper_fn, 78]);
        emit_inst(&mut w, OP_RETURN, &[]);
        emit_inst(&mut w, OP_FUNCTION_END, &[]);
        w
    };

    let valid_chained = build_chained_select_module([36, 40, 44, 48]);
    validate_spirv_if_available("bvh_telem_chained_select_valid", &valid_chained);
    let m_ok = parse_compute_spirv_meta_with_roots(&valid_chained, Some(&params));
    assert_eq!(m_ok.bvh_telemetry_root_param, Some(1), "{m_ok:?}");
    assert!(!m_ok.uses_unrooted_bda);

    let invalid_chained = build_chained_select_module([36, 40, 44, 64]);
    validate_spirv_if_available("bvh_telem_chained_select_invalid", &invalid_chained);
    let m_bad = parse_compute_spirv_meta_with_roots(&invalid_chained, Some(&params));
    assert_eq!(
        m_bad.bvh_telemetry_root_param, None,
        "chained OpSelect with leaf 64 in non-F_va helper must fail closed: {m_bad:?}"
    );
}

#[test]
fn fva_miss_sample_helper_verifier_accepts_valid_and_rejects_bad_offset_or_missing_ring_guard() {
    use std::collections::{HashMap, HashSet};

    const STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
    const OP_TYPE_BOOL: u32 = 20;
    const OP_FUNCTION_PARAMETER: u32 = 55;
    const OP_STORE: u32 = 62;
    const OP_U_CONVERT: u32 = 113;
    const OP_SELECT: u32 = 169;
    const OP_I_EQUAL: u32 = 170;
    const OP_U_LESS_THAN: u32 = 176;
    const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
    const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
    const OP_ATOMIC_I_ADD: u32 = 234;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_BRANCH: u32 = 249;
    const OP_BRANCH_CONDITIONAL: u32 = 250;
    const OP_RETURN_VALUE: u32 = 254;
    const FUNC_CONTROL_DONT_INLINE: u32 = 2;

    let build_module = |cursor_read: u64,
                        cursor_write: u64,
                        ring_cap: u32,
                        base_read: u64,
                        base_write: u64,
                        field2_off: u64,
                        skip_ring_branch: bool| {
        let mut w = vec![SPIRV_MAGIC, 0x0001_0500, 0, 160, 0];
        let ty_bool = 11u32;
        let ty_u32 = 12u32;
        let ty_u64 = 13u32;
        let ty_ptr_psb_u32 = 14u32;
        let ty_fn_sample = 15u32;
        let c_u32_0 = 20u32;
        let c_u32_1 = 21u32;
        let c_u32_cap = 22u32;
        let c_u32_28 = 23u32;
        let c_u64_4 = 24u32;
        let c_u64_f2 = 25u32;
        let c_u64_cur_r = 26u32;
        let c_u64_cur_w = 27u32;
        let c_u64_base_r = 28u32;
        let c_u64_base_w = 29u32;
        let sample_fn = 30u32;

        emit_inst(&mut w, OP_TYPE_BOOL, &[ty_bool]);
        emit_inst(&mut w, OP_TYPE_INT, &[ty_u32, 32, 0]);
        emit_inst(&mut w, OP_TYPE_INT, &[ty_u64, 64, 0]);
        emit_inst(
            &mut w,
            OP_TYPE_POINTER,
            &[
                ty_ptr_psb_u32,
                STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER,
                ty_u32,
            ],
        );
        emit_inst(
            &mut w,
            OP_TYPE_FUNCTION,
            &[
                ty_fn_sample,
                ty_u32,
                ty_u64,
                ty_u32,
                ty_u32,
                ty_u32,
                ty_bool,
            ],
        );
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c_u32_cap, ring_cap]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u32, c_u32_28, 28]);
        emit_inst(&mut w, OP_CONSTANT, &[ty_u64, c_u64_4, 4, 0]);
        emit_inst(
            &mut w,
            OP_CONSTANT,
            &[
                ty_u64,
                c_u64_f2,
                field2_off as u32,
                (field2_off >> 32) as u32,
            ],
        );
        emit_inst(
            &mut w,
            OP_CONSTANT,
            &[
                ty_u64,
                c_u64_cur_r,
                cursor_read as u32,
                (cursor_read >> 32) as u32,
            ],
        );
        emit_inst(
            &mut w,
            OP_CONSTANT,
            &[
                ty_u64,
                c_u64_cur_w,
                cursor_write as u32,
                (cursor_write >> 32) as u32,
            ],
        );
        emit_inst(
            &mut w,
            OP_CONSTANT,
            &[
                ty_u64,
                c_u64_base_r,
                base_read as u32,
                (base_read >> 32) as u32,
            ],
        );
        emit_inst(
            &mut w,
            OP_CONSTANT,
            &[
                ty_u64,
                c_u64_base_w,
                base_write as u32,
                (base_write >> 32) as u32,
            ],
        );

        // sample_fn(u64 bda, u32 lo, u32 hi, u32 kind_access, bool cond) -> u32
        emit_inst(
            &mut w,
            OP_FUNCTION,
            &[ty_u32, sample_fn, FUNC_CONTROL_DONT_INLINE, ty_fn_sample],
        );
        emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_u64, 40]);
        emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_u32, 41]);
        emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_u32, 42]);
        emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_u32, 43]);
        emit_inst(&mut w, OP_FUNCTION_PARAMETER, &[ty_bool, 44]);

        // %entry (50)
        emit_inst(&mut w, OP_LABEL, &[50]);
        emit_inst(&mut w, OP_SELECTION_MERGE, &[54, 0]);
        emit_inst(&mut w, OP_BRANCH_CONDITIONAL, &[44, 51, 54]);

        // %do_sample (51)
        emit_inst(&mut w, OP_LABEL, &[51]);
        emit_inst(&mut w, OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, 57, 43, c_u32_28]);
        emit_inst(&mut w, OP_I_EQUAL, &[ty_bool, 58, 57, c_u32_1]);
        emit_inst(
            &mut w,
            OP_SELECT,
            &[ty_u64, 59, 58, c_u64_cur_r, c_u64_cur_w],
        );
        emit_inst(&mut w, OP_I_ADD, &[ty_u64, 60, 40, 59]);
        emit_inst(&mut w, OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, 61, 60]);
        emit_inst(
            &mut w,
            OP_ATOMIC_I_ADD,
            &[ty_u32, 62, 61, c_u32_1, c_u32_0, c_u32_1],
        );
        emit_inst(&mut w, OP_U_LESS_THAN, &[ty_bool, 63, 62, c_u32_cap]);
        emit_inst(&mut w, OP_SELECTION_MERGE, &[53, 0]);
        let ring_cond = if skip_ring_branch { 44 } else { 63 };
        emit_inst(&mut w, OP_BRANCH_CONDITIONAL, &[ring_cond, 52, 53]);

        // %write_slot (52)
        emit_inst(&mut w, OP_LABEL, &[52]);
        emit_inst(&mut w, OP_U_CONVERT, &[ty_u64, 70, 62]);
        emit_inst(&mut w, OP_SHIFT_LEFT_LOGICAL, &[ty_u64, 71, 70, c_u64_4]);
        emit_inst(
            &mut w,
            OP_SELECT,
            &[ty_u64, 69, 58, c_u64_base_r, c_u64_base_w],
        );
        emit_inst(&mut w, OP_I_ADD, &[ty_u64, 72, 69, 71]);
        emit_inst(&mut w, OP_I_ADD, &[ty_u64, 73, 40, 72]);
        emit_inst(&mut w, OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, 74, 73]);
        emit_inst(&mut w, OP_STORE, &[74, 41, 2, 4]);
        emit_inst(&mut w, OP_I_ADD, &[ty_u64, 75, 73, c_u64_4]);
        emit_inst(&mut w, OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, 76, 75]);
        emit_inst(&mut w, OP_STORE, &[76, 42, 2, 4]);
        emit_inst(&mut w, OP_I_ADD, &[ty_u64, 77, 73, c_u64_f2]);
        emit_inst(&mut w, OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, 78, 77]);
        emit_inst(&mut w, OP_STORE, &[78, 43, 2, 4]);
        emit_inst(&mut w, OP_BRANCH, &[53]);

        // %inner_merge (53)
        emit_inst(&mut w, OP_LABEL, &[53]);
        emit_inst(&mut w, OP_BRANCH, &[54]);

        // %merge (54)
        emit_inst(&mut w, OP_LABEL, &[54]);
        emit_inst(&mut w, OP_RETURN_VALUE, &[c_u32_0]);
        emit_inst(&mut w, OP_FUNCTION_END, &[]);
        w
    };

    let check = |words: &[u32]| -> bool {
        let mut bool_types = HashSet::new();
        let mut int32_types = HashMap::new();
        let mut int64_types = HashMap::new();
        let mut psb_ptr_types = HashSet::new();
        let mut const_u32 = HashMap::new();
        let mut const_u64 = HashMap::new();
        let mut funcs = Vec::new();
        let mut at = 5usize;
        let mut cur: Option<super::parse::SpirvFunc> = None;
        while at < words.len() {
            let wc = (words[at] >> 16) as usize;
            let op = words[at] & 0xFFFF;
            let ops = &words[at + 1..at + wc];
            match op {
                OP_TYPE_BOOL => {
                    bool_types.insert(ops[0]);
                }
                OP_TYPE_INT if ops[1] == 32 => {
                    int32_types.insert(ops[0], ops[2]);
                }
                OP_TYPE_INT if ops[1] == 64 => {
                    int64_types.insert(ops[0], ops[2]);
                }
                OP_TYPE_POINTER if ops[1] == STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER => {
                    psb_ptr_types.insert(ops[0]);
                }
                OP_CONSTANT if ops.len() == 3 && int32_types.contains_key(&ops[0]) => {
                    const_u32.insert(ops[1], (ops[0], ops[2]));
                }
                OP_CONSTANT if ops.len() == 4 && int64_types.contains_key(&ops[0]) => {
                    const_u64.insert(
                        ops[1],
                        (ops[0], u64::from(ops[2]) | (u64::from(ops[3]) << 32)),
                    );
                }
                OP_FUNCTION => {
                    cur = Some(super::parse::SpirvFunc {
                        id: ops[1],
                        return_type: ops[0],
                        func_control: ops[2],
                        params: Vec::new(),
                        insts: Vec::new(),
                    });
                }
                OP_FUNCTION_PARAMETER => {
                    cur.as_mut().unwrap().params.push((ops[0], ops[1]));
                }
                OP_FUNCTION_END => {
                    funcs.push(cur.take().unwrap());
                }
                _ if cur.is_some() => {
                    cur.as_mut()
                        .unwrap()
                        .insts
                        .push(super::parse::SpirvFuncInst {
                            opcode: op,
                            start: at,
                            len: wc,
                        });
                }
                _ => {}
            }
            at += wc;
        }
        !super::va_table_guard::find_verified_fva_miss_sample_fns(
            words,
            &funcs,
            &[],
            &bool_types,
            &int32_types,
            &int64_types,
            &psb_ptr_types,
            &const_u32,
            &const_u64,
        )
        .is_empty()
    };

    use crate::rt_control::{
        FVA_SAMPLE_BUCKETS, FVA_TELEMETRY_SUBRING_COUNT, FvaSamplePath, FvaSampleRings,
    };
    let cap = u32::try_from(FVA_TELEMETRY_SUBRING_COUNT).expect("slots");
    let module = |r: FvaSampleRings, cap: u32, field2: u64, skip: bool| {
        build_module(
            r.read_cursor,
            r.write_cursor,
            cap,
            r.read_base,
            r.write_base,
            field2,
            skip,
        )
    };
    for path in FvaSamplePath::ALL {
        for bucket in 0..FVA_SAMPLE_BUCKETS {
            assert!(
                check(&module(path.rings(bucket), cap, 8, false)),
                "{path:?} bucket {bucket}"
            );
        }
    }
    let good = FvaSamplePath::Dxil.rings(0);
    for (label, other) in [
        ("another bucket", FvaSamplePath::Dxil.rings(1)),
        ("another path", FvaSamplePath::Fssm.rings(0)),
    ] {
        for (field, mixed) in [
            (
                "read base",
                FvaSampleRings {
                    read_base: other.read_base,
                    ..good
                },
            ),
            (
                "write base",
                FvaSampleRings {
                    write_base: other.write_base,
                    ..good
                },
            ),
            (
                "write cursor",
                FvaSampleRings {
                    write_cursor: other.write_cursor,
                    ..good
                },
            ),
        ] {
            assert!(
                !check(&module(mixed, cap, 8, false)),
                "{field} of {label} must be rejected"
            );
        }
    }
    for (label, bad) in [
        (
            "swapped cursors",
            FvaSampleRings {
                read_cursor: good.write_cursor,
                write_cursor: good.read_cursor,
                ..good
            },
        ),
        (
            "swapped bases",
            FvaSampleRings {
                read_base: good.write_base,
                write_base: good.read_base,
                ..good
            },
        ),
        (
            "base off by a word",
            FvaSampleRings {
                write_base: good.write_base + 4,
                ..good
            },
        ),
        (
            "cursor on a counter",
            FvaSampleRings {
                read_cursor: 64,
                ..good
            },
        ),
    ] {
        assert!(!check(&module(bad, cap, 8, false)), "{label}");
    }
    assert!(
        !check(&module(good, cap + 1, 8, false)),
        "one slot too many must be rejected"
    );
    assert!(
        !check(&module(good, cap, 12, false)),
        "bad field offset must be rejected"
    );
    assert!(
        !check(&module(good, cap, 8, true)),
        "missing ring guard branch must be rejected"
    );
}

/// The dispatch-time scan for guest addresses a shader writes through has to reach the same
/// answer for an FSSM module whether or not it counts and samples misses.
#[test]
fn fssm_miss_samples_leave_the_mutating_va_scan_unchanged() {
    use gfx10_spv::io::Io;
    use gfx10_spv::ir;
    use gfx10_spv::spirv::{
        EmitOptions, RootBlock, RootShape, SgprBinding, emit_compute_root_with,
    };

    let mut isa: Vec<u32> = vec![
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0200, // v_mov_b32 v2, s0
        0x7E06_0201, // v_mov_b32 v3, s1
    ];
    // global_load_dword v4, v[2:3]; global_store_dword v[2:3], v4 offset:4;
    // global_atomic_add v5, v[2:3], v4 glc; s_endpgm
    isa.extend_from_slice(&[0xDC30_8000, 0x047D_0002]);
    isa.extend_from_slice(&[0xDC70_8004, 0x007D_0402]);
    isa.extend_from_slice(&[0xDCC9_8000, 0x057D_0402]);
    isa.push(0xBF81_0000);
    let bytes: Vec<u8> = isa.iter().flat_map(|w| w.to_le_bytes()).collect();

    let params = vec![RootParamMeta::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 2,
    }];
    let program = ir::build(&bytes, false, 256).expect("ir::build");
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let raw = emit_compute_root_with(
        &program,
        &Io {
            inputs: Vec::new(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        },
        &root,
        &[
            (0, SgprBinding::Constant { field: 0, dword: 0 }),
            (1, SgprBinding::Constant { field: 0, dword: 1 }),
        ],
        [1, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("raw emit");
    let rewritten =
        |tag| match super::rewrite_fssm_compute_va_table_tagged(&raw.words, &params, tag) {
            FssmVaRewriteOutcome::Rewritten { words, .. } => words,
            other => panic!("expected a rewrite with tag {tag:?}, got {other:?}"),
        };
    let (off, on) = (rewritten(None), rewritten(Some(0x0BAD_F00D)));
    assert_ne!(off, on);

    let scan_off = crate::pipeline::scan_mutating_va_sources(&off, &params);
    let scan_on = crate::pipeline::scan_mutating_va_sources(&on, &params);
    assert_eq!(scan_on.root_const_va_pairs.len(), 1, "{scan_on:?}");
    assert_eq!(scan_off, scan_on);
    let off_meta = parse_compute_spirv_meta_with_roots(&off, Some(&params));
    let on_meta = parse_compute_spirv_meta_with_roots(&on, Some(&params));
    assert_eq!(
        off_meta.mutating_va_translated,
        on_meta.mutating_va_translated
    );
    assert_eq!(
        off_meta.mutating_unknown_root,
        on_meta.mutating_unknown_root
    );
    assert_eq!(
        off_meta.mutating_root_param_mask,
        on_meta.mutating_root_param_mask
    );
}
