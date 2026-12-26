mod cfg;
mod dedup;
mod emit;
mod fallback;
mod format;
mod header;
mod insts;

#[allow(unused_imports)]
pub(super) use self::cfg::{
    MAX_FSSM_SPV_ERR_IR_CHARS, format_fssm_spv_err_cfg_summary,
    format_fssm_spv_err_cfg_summary_with_caps, format_fssm_spv_err_ir_summary,
    format_fssm_spv_err_ir_summary_with_cap, is_cfg_structurizer_refusal,
};
pub(super) use self::dedup::SGPR_DIAG_DEDUPER;
#[allow(unused_imports)]
pub(super) use self::dedup::{DiagDeduper, SpvErrDiagDeduper, StagedDiagDeduper};
pub use self::dedup::{
    MAX_FSSM_EXP_TARGET_DIAG_LINES, MAX_FSSM_HDR_DIAG_LINES, MAX_FSSM_SGPR_DIAG_LINES,
    MAX_FSSM_SPV_ERR_DIAG_LINES, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG, MAX_FSSM_VGPR_DIAG_LINES,
    normalize_spv_err_for_dedup,
};
#[allow(unused_imports)]
pub use self::emit::format_fssm_mesh_hdr_diag;
#[allow(unused_imports)]
pub(super) use self::emit::format_fssm_vgpr_diag_with_details;
pub(super) use self::emit::{
    FssmComputeW64EmitCtx, FssmSgprDiagCtx, maybe_emit_fssm_compute_hdr_diag,
    maybe_emit_fssm_exp_target_diag, maybe_emit_fssm_hdr_diag, maybe_emit_fssm_mesh_hdr_diag,
    maybe_emit_fssm_sgpr_diag, maybe_emit_fssm_spv_err_diag, maybe_emit_fssm_vgpr_diag,
};
pub use self::emit::{
    format_fssm_compute_hdr_diag, format_fssm_compute_spv_err_diag, format_fssm_exp_target_diag,
    format_fssm_hdr_diag, format_fssm_sgpr_diag, format_fssm_spv_err_diag, format_fssm_vgpr_diag,
};
pub use self::fallback::{
    FssmEmitCounters, MAX_FSSM_FALLBACK_DIAG_LINES, fssm_bvh_float_mode_requested,
    fssm_bvh_telemetry_enabled, fssm_emit_counters, fssm_f32_denorm_mode_override,
    fssm_force_bvh_stub_enabled, parse_bvh_float_mode, parse_f32_denorm_mode_override,
    parse_force_bvh_stub, resolve_bvh_float_mode, resolve_f32_denorm_mode,
};
pub(super) use self::fallback::{
    FssmEmitMode, emit_compute_with_fallback, is_helper_lane_approx_refusal,
    program_needs_helper_lane_approx, record_fssm_emit_success,
};
#[allow(unused_imports)]
pub(super) use self::fallback::{is_bvh_intersect_mnemonic, program_needs_bvh_stub};
pub(super) use self::format::format_osg_summary;
#[allow(unused_imports)]
pub(super) use self::format::{
    MAX_FSSM_DIAG_ERR_CHARS, MAX_FSSM_SPV_ERR_WIN_OPS_CHARS, format_inst_operand_summary,
    format_mapped_vgprs_summary, format_spv_err_win_ops_with_cap, sanitize_diag_error, stage_label,
};
pub use self::header::FssmDiagHeader;
pub(super) use self::header::{FSSM_T1_COUNT_OFFSET, is_recognized_preamble_hdr};
#[allow(unused_imports)]
pub(super) use self::header::{FSSM_T1_SAMPLE_MAX_DWORDS, FssmExtDiag, extract_fssm_ext_diag};
pub use self::insts::collect_uncovered_sgpr_insts_from_isa;
#[allow(unused_imports)]
pub(super) use self::insts::{
    FssmErrOpWindow, MAX_FSSM_DIAG_INSTS, collect_uncovered_sgpr_insts,
    collect_unmapped_vgpr_insts, extract_spv_err_op_window, extract_spv_err_op_window_from_decoded,
    format_fssm_io_from_builders, spv_err_offset,
};
