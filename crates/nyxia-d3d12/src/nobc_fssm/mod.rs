//! Clean-room unpacker and `gfx10-spv` bridge for stripped `NOBC` DXIL chunks
//! carrying `XBCH` v3 zlib-compressed `FSSM` v0x101 native GFX10.3 shader binaries.
//!
//! Container layout:
//! - Standard DXBC container with `ISG1`/`OSG1` signatures, optional `PRIV`, and a `DXIL` chunk.
//! - Inside the `DXIL` chunk, the `DxilProgramHeader`-addressed bitcode payload starts with
//!   the 4-byte `b"NOBC"` sentinel (`0x4342_4F4E`).
//! - An `XBCH` v3 envelope (optionally preceded by an `XDAT`-style header/table) may reside in
//!   either of two bounded regions:
//!   - **Pre-bitcode extension region** (`&dxil_bytes[24..bitcode_start]` when
//!     `bitcode_start > 24`, i.e., `DxilProgramHeader.bitcode_offset > 16`), immediately before
//!     the `b"NOBC"` sentinel (allowing zero bytes after `b"NOBC"`).
//!   - **Post-`NOBC` tail** (`&dxil_bytes[bitcode_start + 4..]`), immediately after `b"NOBC"`.
//! - `XBCH` v3 envelope fields:
//!   - `+0x00`: `b"XBCH"` magic (4 bytes)
//!   - `+0x04`: version (`3`, `u32` LE)
//!   - `+0x08`: `compressed_size` (`u32` LE)
//!   - `+0x10`: `uncompressed_size` (`u32` LE)
//!   - `+0x18`: zlib stream of length `compressed_size`
//! - Decompressing the zlib stream yields an `FSSM` v0x101 image:
//!   - `+0x00`: `b"FSSM"` magic (4 bytes)
//!   - `+0x04`: version (`0x101`, `u32` LE)
//!   - `+0x08`: `body_len` (`u32` LE, `body_len + 16 <= raw.len()`)
//!   - `+0x10`: `section_count` (`u32` LE)
//!   - `+0xC0`: `code_off` (`u32` LE, `>= 0xF0`, 4-byte aligned)
//!   - `+0xC8`: `code_size` (`u32` LE, `> 0`, 4-byte aligned)
//!   - `+0xE8`: `code_end` (`u32` LE, `== code_off + code_size`, `<= raw.len()`)
//!   - Optional user-data SGPR table (when `code_off >= 0x100 && raw.len() >= 0x100`):
//!     - `+0xF0`: `user_data_off` (`u32` LE; `0xDEAD_BEEF` means absent)
//!     - `+0xFC`: `user_data_count` (`u32` LE; `0` means absent)
//!     - Each 20-byte entry: `[param_index, dword_count, root_dword_offset, sgpr_start, flags]`
//! - `&raw[code_off..code_end]` holds raw AMD RDNA2 / GFX10.3 machine code dwords,
//!   typically terminated by `s_endpgm` (`0xBF81_0000`) and optional trailing
//!   `s_code_end` (`0xBF9F_0000`) padding.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::Hash;
use std::io::Read;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use flate2::read::ZlibDecoder;
use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::ShaderStage;
use gfx10_spv::PositionOutputs;
use gfx10_spv::gfx10::{self, Fields, Operand};
use gfx10_spv::io::{Barycentric, Input, Io};
use gfx10_spv::ir::{self, Reg, Value};
use gfx10_spv::spirv::{
    BvhAddressMode, BvhFloatMode, BvhMode, BvhSpec, BvhTelemetry, EmitOptions, F32DenormMode,
    HeapBinding, HeapKind, HelperLanePolicy, MeshOptions, MeshShape, RootBlock, RootField,
    RootShape, SgprBinding, SpirvModule, StaticSamplerSite, VertexOptions, emit_compute_root_with,
    emit_fragment_root_with_options, emit_mesh_root_with_options, emit_vertex_root_with_options,
};

use crate::dxbc::{DxbcContainer, DxbcSignatureElement, parse_dxbc_psv0_mesh_info};
use crate::dxil::parse_dxil_program_header_raw;
use crate::pipeline::{FssmVaRewriteOutcome, rewrite_fssm_compute_va_table_tagged};
use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::shader::{CompiledSpirv, InlineStaticSampler, ShaderBridgeError, ShaderCompileOptions};

mod diag;
mod inline_samplers;
mod isa_patch;
mod param_map;
mod param_widths;
mod root_layout;
mod stage_io;
mod unpack;

pub use diag::{
    FssmDiagHeader, FssmEmitCounters, MAX_FSSM_EXP_TARGET_DIAG_LINES, MAX_FSSM_FALLBACK_DIAG_LINES,
    MAX_FSSM_HDR_DIAG_LINES, MAX_FSSM_SGPR_DIAG_LINES, MAX_FSSM_SPV_ERR_DIAG_LINES,
    MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG, MAX_FSSM_VGPR_DIAG_LINES,
    collect_uncovered_sgpr_insts_from_isa, format_fssm_compute_hdr_diag,
    format_fssm_compute_spv_err_diag, format_fssm_exp_target_diag, format_fssm_hdr_diag,
    format_fssm_sgpr_diag, format_fssm_spv_err_diag, format_fssm_vgpr_diag,
    fssm_bvh_float_mode_requested, fssm_bvh_telemetry_enabled, fssm_emit_counters,
    fssm_f32_denorm_mode_override, fssm_force_bvh_stub_enabled, normalize_spv_err_for_dedup,
    parse_bvh_float_mode, parse_f32_denorm_mode_override, parse_force_bvh_stub,
    resolve_bvh_float_mode, resolve_f32_denorm_mode,
};
pub use isa_patch::detect_wave64;
pub(crate) use param_map::check_stage_link;
#[cfg(test)]
use param_widths::infer_param_widths_from_decoded;
use param_widths::infer_param_widths_from_fields;
pub(crate) use param_widths::{infer_nobc_fssm_param_widths, nobc_fssm_compute_uses_bvh};
pub use unpack::{
    FssmTable1Entry, FssmUserDataEntry, UnpackedFssm, has_xbch_tail, is_nobc_dxil,
    unpack_nobc_fssm, unpack_nobc_fssm_with_limit, unpack_xbch_zlib,
};

#[cfg(test)]
use crate::shader::ParamWidthsSpec;
#[cfg(test)]
use diag::program_needs_bvh_stub;
#[cfg(test)]
use diag::{
    DiagDeduper, FSSM_T1_SAMPLE_MAX_DWORDS, MAX_FSSM_DIAG_ERR_CHARS, MAX_FSSM_DIAG_INSTS,
    MAX_FSSM_SPV_ERR_IR_CHARS, MAX_FSSM_SPV_ERR_WIN_OPS_CHARS, SpvErrDiagDeduper,
    StagedDiagDeduper, collect_uncovered_sgpr_insts, collect_unmapped_vgpr_insts,
    extract_fssm_ext_diag, extract_spv_err_op_window, extract_spv_err_op_window_from_decoded,
    format_fssm_io_from_builders, format_fssm_spv_err_cfg_summary,
    format_fssm_spv_err_cfg_summary_with_caps, format_fssm_spv_err_ir_summary,
    format_fssm_spv_err_ir_summary_with_cap, format_fssm_vgpr_diag_with_details,
    format_inst_operand_summary, format_mapped_vgprs_summary, format_spv_err_win_ops_with_cap,
    is_cfg_structurizer_refusal, sanitize_diag_error, spv_err_offset, stage_label,
};
use diag::{
    FSSM_T1_COUNT_OFFSET, FssmComputeW64EmitCtx, FssmEmitMode, FssmSgprDiagCtx, SGPR_DIAG_DEDUPER,
    emit_compute_with_fallback, format_osg_summary, is_helper_lane_approx_refusal,
    is_recognized_preamble_hdr, maybe_emit_fssm_compute_hdr_diag, maybe_emit_fssm_exp_target_diag,
    maybe_emit_fssm_hdr_diag, maybe_emit_fssm_mesh_hdr_diag, maybe_emit_fssm_sgpr_diag,
    maybe_emit_fssm_spv_err_diag, maybe_emit_fssm_vgpr_diag, program_needs_helper_lane_approx,
    record_fssm_emit_success,
};
#[cfg(test)]
use gfx10_spv::spirv::ParamWidths;
use inline_samplers::resolve_inline_static_samplers;
#[cfg(test)]
use inline_samplers::{fold_s_bfe, fold_s_bfm_b32, fold_scalar_bitwise_u32};
#[cfg(test)]
use isa_patch::collect_real_source_reads_inner;
use isa_patch::{
    collect_elidable_vs_prolog_swappcs, collect_real_source_reads,
    collect_real_source_reads_with_init, compute_covered_sgprs, compute_initialized_sgprs,
    elide_prolog_insts_in_place, movrel_window_has_write,
};
use root_layout::{
    build_root_layout_and_bindings, build_root_layout_and_bindings_with_scratch,
    root_block_with_bvh_telemetry, root_block_with_sampler_table,
};
#[cfg(test)]
use stage_io::derive_stage_inputs_with_hw_vgprs;
use stage_io::{derive_position_outputs, derive_stage_inputs, validate_stage_exports};
use unpack::{
    FssmComputeMeta, compute_lds_bytes, has_no_binding_table, has_unrecognized_fssm_preamble,
    parse_fssm_compute_meta, read_u32_le, trim_trailing_code_end, unpack_nobc_fssm_with_diag_ctx,
};

/// 4-byte sentinel indicating stripped DXIL bitcode (`b"NOBC"`).
pub const NOBC_MAGIC: [u8; 4] = *b"NOBC";

/// `XBCH` envelope magic bytes.
pub const XBCH_MAGIC: [u8; 4] = *b"XBCH";

/// Supported `XBCH` envelope format version.
pub const XBCH_VERSION: u32 = 3;

/// Fixed byte length of the `XBCH` v3 header before the zlib stream.
pub const XBCH_HEADER_BYTES: usize = 0x18;

/// `FSSM` native shader container magic bytes.
pub const FSSM_MAGIC: [u8; 4] = *b"FSSM";

/// Supported `FSSM` container version.
pub const FSSM_VERSION: u32 = 0x101;

/// Minimum `FSSM` header size required to cover `code_end` at `+0xE8..+0xEC`.
pub const FSSM_MIN_HEADER_BYTES: usize = 0xF0;

/// Extended `FSSM` header size required to cover the optional user-data table
/// offset (`+0xF0`) and count (`+0xFC`).
const FSSM_USER_DATA_HEADER_BYTES: usize = 0x100;

/// Sentinel stored at `+0xF0` when no `FSSM` user-data table is present.
const FSSM_NO_USER_DATA_OFFSET: u32 = 0xDEAD_BEEF;

/// Byte stride of each entry in the `FSSM` v0x101 user-data table.
const FSSM_USER_DATA_ENTRY_BYTES: usize = 20;

/// Maximum accepted number of entries in an `FSSM` user-data table.
const MAX_FSSM_USER_DATA_ENTRIES: usize = 64;

/// Maximum accepted number of entries in an `FSSM` v0x101 Table 1 binding list
/// (`512 * 20 = 10,240` bytes).
const MAX_FSSM_TABLE1_ENTRIES: usize = 512;

/// Byte length of the 4 `s_code_end` dwords separating ISA from Table 1.
const FSSM_TABLE1_CODE_END_BYTES: usize = 16;

/// Maximum accepted `root_dword_offset + dword_count` per user-data entry.
const MAX_FSSM_ROOT_DWORDS: u32 = 64;

/// Strict upper bound on decompressed `FSSM` payload size (16 MiB).
pub const MAX_FSSM_UNCOMPRESSED_BYTES: usize = 16 * 1024 * 1024;

/// GFX10.3 `s_endpgm` instruction encoding.
pub const S_ENDPGM: u32 = 0xBF81_0000;

/// GFX10.3 `s_code_end` instruction padding encoding.
pub const S_CODE_END: u32 = 0xBF9F_0000;

/// GFX10.3 `s_nop 0` instruction encoding.
const S_NOP_0: u32 = 0xBF80_0000;

/// Fixed byte length of the `DxilProgramHeader` preceding extension/bitcode bytes.
const DXIL_PROGRAM_HEADER_BYTES: usize = 24;

/// First non-general-purpose scalar operand code (`vcc_lo`).
const FIRST_SPECIAL_SGPR: u8 = 106;

/// Hardware `m0` scalar register code used for `v_interp_*` primitive masks.
const M0_SGPR: u8 = 124;

/// Fixed byte length of the `FSSM` v0x101 code-block preamble preceding ISA.
const FSSM_CODE_PREAMBLE_BYTES: usize = 0x28;

/// Upper 16-bit tag identifying each 12-byte metadata record in the preamble.
const FSSM_PREAMBLE_RECORD_TAG: u32 = 0xD580;

/// Extended `FSSM` header size required to cover compute `COMPUTE_PGM_RSRC2`
/// (`+0x138`) and `COMPUTE_NUM_THREAD_X` (`+0x13C`).
const FSSM_COMPUTE_HEADER_BYTES: usize = 0x140;

/// Offset of AMD GFX10.3 `COMPUTE_PGM_RSRC2` (`u32` LE) in compute `FSSM` headers.
const FSSM_COMPUTE_PGM_RSRC2_OFFSET: usize = 0x138;

/// Offset of `COMPUTE_NUM_THREAD_X` (`u32` LE) in compute `FSSM` headers.
const FSSM_COMPUTE_NUM_THREAD_X_OFFSET: usize = 0x13C;

/// Maximum invocations per compute workgroup (`1024`).
const MAX_COMPUTE_WORKGROUP_THREADS: u32 = 1024;

/// Maximum accepted value for compute preamble word `dw2`.
const MAX_COMPUTE_PREAMBLE_DW2: u32 = 65_536;

/// Fallback LDS allocation (32 KiB) when a compute shader executes `ds_*`
/// instructions but `COMPUTE_PGM_RSRC2.LDS_SIZE` is zero.
const COMPUTE_LDS_FALLBACK_BYTES: u32 = 32_768;

/// Maximum per-workgroup LDS allocation supported by `gfx10-spv` (64 KiB).
const MAX_COMPUTE_LDS_BYTES: u32 = 65_536;

/// `ds_*` operations that move a register between the lanes of a wave. They use the data
/// share's routing only: no address, no LDS word read or written (RDNA 2 ISA,
/// `DS_SWIZZLE_B32` and `DS_BPERMUTE_B32`), so they need no LDS allocation.
fn is_lane_only_ds(name: &str) -> bool {
    matches!(name, "ds_swizzle_b32" | "ds_bpermute_b32")
}

/// Unpack a stripped `NOBC` -> `XBCH` v3 -> `zlib` -> `FSSM` v0x101 shader and
/// compile its GFX10.3 machine code to Vulkan 1.3 SPIR-V via `gfx10-spv`.
///
/// Fails closed with descriptive [`ShaderBridgeError`] variants whenever the
/// shader depends on metadata not yet extracted from `FSSM`/`PRIV` (such as
/// vertex attribute fetch layouts, multiple barycentric sets, fragment system
/// value VGPRs, compute workgroup/LDS settings, or user-data SGPR bindings).
pub fn compile_nobc_fssm_to_spirv(
    container: &DxbcContainer<'_>,
    dxil_bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    compile_nobc_fssm_to_spirv_with_meta(container, dxil_bytes, expected_stage, root_sig)
        .map(|c| c.words)
}

/// Unpack a stripped `NOBC` -> `XBCH` v3 -> `zlib` -> `FSSM` v0x101 shader and
/// compile its GFX10.3 machine code to Vulkan 1.3 SPIR-V plus required subgroup
/// size and inline static sampler metadata via `gfx10-spv`.
pub fn compile_nobc_fssm_to_spirv_with_meta(
    container: &DxbcContainer<'_>,
    dxil_bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<CompiledSpirv, ShaderBridgeError> {
    compile_nobc_fssm_to_spirv_with_options_meta(
        container,
        dxil_bytes,
        expected_stage,
        root_sig,
        ShaderCompileOptions::default(),
    )
}

/// Unpack a stripped `NOBC` -> `XBCH` v3 -> `zlib` -> `FSSM` v0x101 shader and
/// compile its GFX10.3 machine code to Vulkan 1.3 SPIR-V with explicit
/// [`ShaderCompileOptions`] for paired VS/PS root-layout coordination.
pub fn compile_nobc_fssm_to_spirv_with_options_meta(
    container: &DxbcContainer<'_>,
    dxil_bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
    options: ShaderCompileOptions,
) -> Result<CompiledSpirv, ShaderBridgeError> {
    // Only the DXBC bridge holds the whole container the tag is a digest of; without it the miss
    // samples of a telemetry module say `unknown`.
    compile_nobc_fssm_to_spirv_tagged(
        container,
        dxil_bytes,
        expected_stage,
        root_sig,
        options,
        options.bvh_telemetry.then_some(0),
    )
}

/// [`compile_nobc_fssm_to_spirv_with_options_meta`] with the telemetry shader tag: `None` with
/// telemetry off, else [`crate::rt_control::shader_sample_tag`] of the guest bytecode.
pub(crate) fn compile_nobc_fssm_to_spirv_tagged(
    container: &DxbcContainer<'_>,
    dxil_bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
    options: ShaderCompileOptions,
    telemetry_tag: Option<u32>,
) -> Result<CompiledSpirv, ShaderBridgeError> {
    let mut unpacked =
        unpack_nobc_fssm_with_diag_ctx(dxil_bytes, MAX_FSSM_UNCOMPRESSED_BYTES, root_sig)?;
    match unpacked.stage {
        Some(hdr_stage) if hdr_stage == expected_stage => {}
        Some(_) => {
            return Err(ShaderBridgeError::Malformed(
                "NOBC FSSM shader stage does not match pipeline stage",
            ));
        }
        None => {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM header has unsupported shader stage",
            ));
        }
    }
    if !matches!(
        expected_stage,
        ShaderStage::Vertex | ShaderStage::Fragment | ShaderStage::Compute | ShaderStage::Mesh
    ) {
        maybe_emit_fssm_hdr_diag(
            Some(expected_stage),
            "NOBC FSSM stage requires unavailable metadata",
            &unpacked.raw,
            unpacked.section_count,
            unpacked.code_off,
            unpacked.code_end,
            root_sig,
        );
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM stage requires unavailable metadata",
        ));
    }

    let compute_meta = if expected_stage == ShaderStage::Compute {
        Some(parse_fssm_compute_meta(&unpacked, root_sig)?)
    } else {
        None
    };

    let mesh_psv = if expected_stage == ShaderStage::Mesh {
        let trimmed = unpacked
            .raw
            .get(unpacked.code_off..unpacked.code_end.min(unpacked.raw.len()))
            .map(trim_trailing_code_end)
            .unwrap_or(&[]);
        if has_unrecognized_fssm_preamble(trimmed, Some(ShaderStage::Mesh)) {
            maybe_emit_fssm_mesh_hdr_diag(
                "NOBC FSSM mesh preamble header unrecognized",
                &unpacked,
                container.psv0_bytes.is_some(),
                root_sig,
            );
            return Err(ShaderBridgeError::Malformed(
                "NOBC FSSM mesh preamble header unrecognized",
            ));
        }
        let Some(psv0) = container.psv0_bytes else {
            maybe_emit_fssm_mesh_hdr_diag(
                "NOBC FSSM mesh missing PSV0 metadata",
                &unpacked,
                false,
                root_sig,
            );
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM mesh missing PSV0 metadata",
            ));
        };
        match parse_dxbc_psv0_mesh_info(psv0) {
            Ok(info) => Some(info),
            Err(err) => {
                let reason = match err {
                    ShaderBridgeError::Malformed(msg) | ShaderBridgeError::Unsupported(msg) => msg,
                    _ => "NOBC FSSM mesh PSV0 parse error",
                };
                maybe_emit_fssm_mesh_hdr_diag(reason, &unpacked, true, root_sig);
                return Err(err);
            }
        }
    } else {
        None
    };

    // Validate raw decoding upfront and detect Wave64 lane-mask usage.
    param_map::renumber_pixel_attributes(&mut unpacked, &container.inputs)?;
    let decoded = gfx10::decode(&unpacked.isa).map_err(|e| {
        maybe_emit_fssm_spv_err_diag(
            expected_stage,
            "decode",
            &e,
            &unpacked,
            compute_meta,
            false,
            None,
            None,
        );
        ShaderBridgeError::Gfx10Spv(e)
    })?;
    let wave64 = detect_wave64(&decoded)?;
    let spv_err = |phase: &'static str,
                   err: gfx10_spv::ShaderError,
                   program: Option<&ir::Program>|
     -> ShaderBridgeError {
        maybe_emit_fssm_spv_err_diag(
            expected_stage,
            phase,
            &err,
            &unpacked,
            compute_meta,
            wave64,
            program,
            None,
        );
        ShaderBridgeError::Gfx10Spv(err)
    };
    let mut program =
        ir::build(&unpacked.isa, wave64, 256).map_err(|e| spv_err("ir_build", e, None))?;

    let osg_summary = if crate::trace::d3d12_trace_enabled() {
        format_osg_summary(&container.outputs)
    } else {
        String::new()
    };
    let derived_pos_outputs = derive_position_outputs(&container.outputs, expected_stage)?;
    let pos_slots = derived_pos_outputs.map_or([false; 3], |(_, slots)| slots);
    validate_stage_exports(&program, expected_stage, &unpacked, &osg_summary, pos_slots)?;

    let mut covered_sgprs = compute_covered_sgprs(&unpacked.user_data, &unpacked.table1);
    if expected_stage == ShaderStage::Mesh && covered_sgprs[3] {
        return Err(ShaderBridgeError::Malformed(
            "NOBC FSSM mesh user-data SGPR overlaps system SGPR",
        ));
    }
    if let Some(meta) = compute_meta {
        for sgpr in meta.user_sgpr..meta.system_sgpr_end {
            covered_sgprs[sgpr as usize] = true;
        }
    } else if expected_stage == ShaderStage::Mesh {
        // Hardware supplies `MergedWaveInfo` in `s3` for mesh shaders.
        covered_sgprs[3] = true;
    }
    let init_sgprs =
        compute_initialized_sgprs(&covered_sgprs, compute_meta.map(|m| m.system_sgpr_end));
    let (elided_swappcs, swappc_skip) =
        collect_elidable_vs_prolog_swappcs(&program, &decoded, unpacked.isa.len(), expected_stage);
    let reads = collect_real_source_reads_with_init(
        &program,
        &decoded,
        unpacked.isa.len(),
        expected_stage,
        &elided_swappcs,
        &covered_sgprs,
        init_sgprs,
    );
    let real_vgpr_reads = reads.vgprs;
    let real_sgpr_reads = reads.sgprs;
    let proven_scratch_sgprs = reads.proven_scratch_sgprs;
    let prim_mask_m0_inits = reads.prim_mask_m0_inits;
    let m0_other = reads.m0_other;
    let prim_skips = reads.prim_skips;
    if let Some(meta) = compute_meta
        && meta
            .tg_size_sgpr
            .is_some_and(|s| real_sgpr_reads.contains(&s))
    {
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM compute TG_SIZE_EN / GroupInfo input unsupported",
        ));
    }
    let user_sgpr_reads: BTreeSet<u8> = if let Some(meta) = compute_meta {
        real_sgpr_reads
            .iter()
            .copied()
            .filter(|&sgpr| !meta.is_system_sgpr(sgpr))
            .collect()
    } else if expected_stage == ShaderStage::Mesh {
        real_sgpr_reads
            .iter()
            .copied()
            .filter(|&sgpr| sgpr != 3)
            .collect()
    } else {
        real_sgpr_reads.clone()
    };
    let diag_ctx = FssmSgprDiagCtx {
        stage: expected_stage,
        program: &program,
        unpacked: &unpacked,
        swappc_skip,
        prim_skips,
        m0_other,
        suppress_diag: false,
    };
    let (root_block, bindings) = build_root_layout_and_bindings_with_scratch(
        &user_sgpr_reads,
        &proven_scratch_sgprs,
        &unpacked.user_data,
        &unpacked.table1,
        root_sig,
        &diag_ctx,
    )?;
    if let Some(meta) = compute_meta
        && bindings.iter().any(|&(sgpr, _)| meta.is_system_sgpr(sgpr))
    {
        return Err(ShaderBridgeError::Malformed(
            "NOBC FSSM compute user-data SGPR overlaps system SGPR",
        ));
    }
    if expected_stage == ShaderStage::Mesh && bindings.iter().any(|&(sgpr, _)| sgpr == 3) {
        return Err(ShaderBridgeError::Malformed(
            "NOBC FSSM mesh user-data SGPR overlaps system SGPR",
        ));
    }

    // Patch proved-dead 4-byte prolog instructions to `s_nop 0` (preserving all
    // byte offsets) and rebuild the IR once so `io_inputs` matches the module
    // emitted below:
    // - Fragment `s_mov_b32 m0, s<N>` when `m0` is used solely for `v_interp_*`.
    // - Vertex entry-block `s_swappc_b64 s[dst:dst+1], s[src:src+1]` when its
    //   return-PC pair has zero uses and its entry SGPR source pair has no other
    //   reads. Dropping the external fetch-subroutine call is sound because
    //   Vulkan fixed-function vertex input replaces the RDNA2 software fetch
    //   shader via `Input::Attribute { row, channel }`, while any VGPR not
    //   declared in `ISG1` or `v0`/`v3` fails closed in `derive_stage_inputs`
    //   and any uncovered SGPR fails closed in `build_root_layout_and_bindings`.
    if (!prim_mask_m0_inits.is_empty() || !elided_swappcs.is_empty())
        && !elide_prolog_insts_in_place(&mut program, &prim_mask_m0_inits, &elided_swappcs)
    {
        let mut patched_isa = unpacked.isa.clone();
        for off in prim_mask_m0_inits.into_iter().chain(elided_swappcs) {
            let end = off
                .checked_add(4)
                .filter(|&e| e <= patched_isa.len())
                .ok_or(ShaderBridgeError::Malformed(
                    "NOBC FSSM instruction offset out of bounds",
                ))?;
            patched_isa[off..end].copy_from_slice(&S_NOP_0.to_le_bytes());
        }
        program = ir::build(&patched_isa, wave64, 256)
            .map_err(|e| spv_err("ir_build_patched", e, None))?;
    }

    let io_inputs = derive_stage_inputs(
        &program,
        container,
        expected_stage,
        &real_vgpr_reads,
        &real_sgpr_reads,
        compute_meta,
        &unpacked,
    )?;
    let io = Io {
        inputs: io_inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        // Only activate Gantry's `initialized_sgprs` OpUndef lowering/gate when
        // at least one proven-scratch SGPR needs it so Wave32 `*_b64` dead upper
        // halves below `init_sgprs` do not regress on unrelated shaders.
        initialized_sgprs: if proven_scratch_sgprs.is_empty() {
            None
        } else {
            init_sgprs
        },
    };

    // Resolve compile-time inline GFX10 `SQ_IMG_SAMP` descriptors against the
    // final (post-patch) IR so `(block, inst)` site indices match emission.
    let inline_base_offset = match options.inline_sampler_base_offset {
        Some(base) => base,
        None => root_sig
            .map(|rs| u32::try_from(rs.static_samplers.len()))
            .transpose()
            .map_err(|_| {
                ShaderBridgeError::Unsupported("NOBC FSSM static sampler table count exceeds u32")
            })?
            .unwrap_or(0),
    };
    let (inline_static_samplers, static_sampler_sites) =
        resolve_inline_static_samplers(&program, inline_base_offset)?;
    let root_block = if options.force_sampler_table || !inline_static_samplers.is_empty() {
        root_block_with_sampler_table(&root_block)?
    } else {
        root_block
    };

    let own_param_widths = infer_param_widths_from_fields(
        program
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .map(|inst| (inst.name(), &inst.fields)),
        expected_stage,
    )?;
    let effective_param_widths = match options.param_widths {
        Some(paired) => paired.canonicalized().merge(own_param_widths),
        None => own_param_widths,
    };
    // Intentionally omit `ParamWidths::with_hardware_vgprs(...)`: `derive_stage_inputs`
    // already fail-closes on any real entry read that is neither mapped nor proven
    // scratch, whereas forwarding `hw_vgprs` makes `gfx10-spv` refuse old-value and
    // partial-write flows through sparse unread slots below `hw_vgprs` (unread VS
    // `v1`/`v2`/`v3`, ISG1 channel gaps, unread PS `v0`/`v1` barycentrics).
    let widths = effective_param_widths.to_gfx10_param_widths()?;
    let widths = match (expected_stage, derived_pos_outputs) {
        (ShaderStage::Vertex | ShaderStage::Mesh, Some((pos_outputs, _))) => {
            widths.with_position_outputs(pos_outputs)
        }
        _ => widths,
    };

    let module = match expected_stage {
        ShaderStage::Vertex => {
            // D3D12 clip-space is Y-up while Gantry `VkHost` enforces positive
            // Vulkan viewport height (`NDC y = -1` top) and maps D3D12
            // `FrontFace::Clockwise` directly. Negate `pos0.y` to preserve
            // clockwise front-face winding and `SV_Position` / scissor alignment.
            let vs_opts = EmitOptions::default()
                .with_static_sampler_sites(static_sampler_sites.iter().copied())
                .with_f32_denorm_mode(options.f32_denorm_mode);
            let module = emit_vertex_root_with_options(
                &program,
                &io,
                &root_block,
                &bindings,
                VertexOptions { flip_y: true },
                &widths,
                vs_opts,
            )
            .map_err(|e| spv_err("emit_vertex", e, Some(&program)))?;
            record_fssm_emit_success(expected_stage, FssmEmitMode::Strict, None);
            module
        }
        ShaderStage::Fragment => {
            let has_movrel = program_needs_helper_lane_approx(&program, expected_stage);
            let frag_widths = widths.with_raw_barycentrics(true);
            let base_opts = EmitOptions::default()
                .with_static_sampler_sites(static_sampler_sites.iter().copied())
                .with_f32_denorm_mode(options.f32_denorm_mode);
            let opts = if has_movrel {
                // `gfx10-spv` refuses `v_movrel*` in Fragment under `Strict`
                // because preserved window registers aren't tracked as
                // explicit operand reads; `Approximate` lowers them cleanly
                // through a function-scope register array.
                base_opts.with_helper_lane_policy(HelperLanePolicy::Approximate)
            } else {
                base_opts
            };
            match emit_fragment_root_with_options(
                &program,
                &io,
                &root_block,
                &bindings,
                &frag_widths,
                opts,
            ) {
                Ok(module) => {
                    if has_movrel {
                        record_fssm_emit_success(
                            expected_stage,
                            FssmEmitMode::Approx,
                            Some("movrel_preselect"),
                        );
                    } else {
                        record_fssm_emit_success(expected_stage, FssmEmitMode::Strict, None);
                    }
                    module
                }
                Err(err) if !has_movrel && is_helper_lane_approx_refusal(&err) => {
                    let strict_err_str = err.to_string();
                    let approx_opts = EmitOptions::default()
                        .with_helper_lane_policy(HelperLanePolicy::Approximate)
                        .with_static_sampler_sites(static_sampler_sites.iter().copied())
                        .with_f32_denorm_mode(options.f32_denorm_mode);
                    let module = emit_fragment_root_with_options(
                        &program,
                        &io,
                        &root_block,
                        &bindings,
                        &frag_widths,
                        approx_opts,
                    )
                    .map_err(|e| spv_err("emit_fragment", e, Some(&program)))?;
                    record_fssm_emit_success(
                        expected_stage,
                        FssmEmitMode::Approx,
                        Some(&strict_err_str),
                    );
                    module
                }
                Err(err) => return Err(spv_err("emit_fragment", err, Some(&program))),
            }
        }
        ShaderStage::Mesh => {
            let psv = mesh_psv.expect("mesh PSV0 metadata validated");
            let ds_names: Vec<&str> = program
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|inst| matches!(inst.fields, Fields::Ds { .. }))
                .map(|inst| inst.name())
                .collect();
            let lds_bytes = if ds_names.is_empty() {
                0
            } else if psv.group_shared_bytes_used == 0 {
                if !ds_names.iter().all(|name| is_lane_only_ds(name)) {
                    return Err(ShaderBridgeError::Malformed(
                        "NOBC FSSM mesh uses LDS without PSV0 GroupSharedBytesUsed",
                    ));
                }
                0
            } else {
                let rounded = psv
                    .group_shared_bytes_used
                    .checked_add(3)
                    .map(|n| n & !3)
                    .ok_or(ShaderBridgeError::Unsupported(
                        "NOBC FSSM mesh LDS size exceeds 64 KiB",
                    ))?;
                if rounded > MAX_COMPUTE_LDS_BYTES {
                    return Err(ShaderBridgeError::Unsupported(
                        "NOBC FSSM mesh LDS size exceeds 64 KiB",
                    ));
                }
                rounded
            };
            let shape = MeshShape {
                group_size: psv.group_size,
                max_vertices: u32::from(psv.max_output_vertices),
                max_primitives: u32::from(psv.max_output_primitives),
                topology: psv.topology,
                lds_bytes,
            };
            let mesh_opts = EmitOptions::default()
                .with_static_sampler_sites(static_sampler_sites.iter().copied())
                .with_f32_denorm_mode(options.f32_denorm_mode);
            let module = emit_mesh_root_with_options(
                &program,
                &io,
                &root_block,
                &bindings,
                shape,
                MeshOptions { flip_y: true },
                &widths,
                mesh_opts,
            )
            .map_err(|e| spv_err("emit_mesh", e, Some(&program)))?;
            record_fssm_emit_success(expected_stage, FssmEmitMode::Strict, None);
            module
        }
        ShaderStage::Compute => {
            let meta = compute_meta.expect("compute metadata validated");
            let lds_bytes = compute_lds_bytes(&program, meta.rsrc2_lds_bytes)?;
            let use_bvh_software_guest_va = root_sig.is_some()
                && !options.force_bvh_stub
                && (options.fssm_bvh_software_guest_va || !fssm_force_bvh_stub_enabled());
            let want_bvh_telemetry = use_bvh_software_guest_va
                && options.bvh_telemetry
                && diag::program_needs_bvh_stub(&program);
            let (compute_root_block, bvh_telemetry) = if want_bvh_telemetry {
                let (aug_block, telem_field) = root_block_with_bvh_telemetry(&root_block)?;
                (
                    aug_block,
                    BvhTelemetry::CountersAndRaySamplesAt {
                        field: telem_field,
                        lo_dword: 0,
                        sample_offset: crate::rt_control::BVH_RAY_SAMPLE_OFFSET,
                        // The same tag as this module's miss samples.
                        shader_tag: telemetry_tag.unwrap_or(0),
                    },
                )
            } else {
                (root_block, BvhTelemetry::Off)
            };
            let (mut module, mode, strict_err) = emit_compute_with_fallback(
                &program,
                &io,
                &compute_root_block,
                &bindings,
                meta.local_size,
                lds_bytes,
                &static_sampler_sites,
                use_bvh_software_guest_va,
                options.bvh_float_mode,
                bvh_telemetry,
                options.f32_denorm_mode,
            )
            .map_err(|e| {
                let probe_ctx = FssmComputeW64EmitCtx {
                    container,
                    decoded: &decoded,
                    covered_sgprs: &covered_sgprs,
                    root_sig,
                    use_bvh_software_guest_va,
                    bvh_float_mode: options.bvh_float_mode,
                };
                maybe_emit_fssm_spv_err_diag(
                    expected_stage,
                    "emit_compute",
                    &e,
                    &unpacked,
                    compute_meta,
                    wave64,
                    Some(&program),
                    Some(&probe_ctx),
                );
                ShaderBridgeError::Gfx10Spv(e)
            })?;
            record_fssm_emit_success(expected_stage, mode, strict_err.as_deref());
            if let Some(rs) = root_sig
                && let FssmVaRewriteOutcome::Rewritten { words, .. } =
                    rewrite_fssm_compute_va_table_tagged(
                        &module.words,
                        &rs.parameters,
                        telemetry_tag,
                    )
            {
                module.words = words;
            }
            module
        }
        _ => unreachable!("guarded above"),
    };

    Ok(CompiledSpirv {
        words: module.words,
        required_subgroup_size: module.required_subgroup_size,
        inline_static_samplers,
        param_widths: Some(effective_param_widths),
    })
}

#[cfg(test)]
#[path = "tests/unit.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/param_map.rs"]
pub(crate) mod param_map_tests;
