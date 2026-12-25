use super::super::*;
use super::dedup::{StagedDiagDeduper, normalize_spv_err_for_dedup};
use super::format::{MAX_FSSM_SPV_ERR_CHARS, sanitize_diag_error_with_cap, stage_label};

/// Maximum deduplicated `fssm_fallback_diag` lines emitted per shader stage.
pub const MAX_FSSM_FALLBACK_DIAG_LINES: u32 = 64;

/// Process-wide counters tracking successful `NOBC+FSSM` emissions by policy mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FssmEmitCounters {
    /// Successful emissions under default `Strict` + `BvhMode::Refuse`.
    pub strict_ok: u64,
    /// Successful emissions that required `HelperLanePolicy::Approximate`.
    pub approx_fallback_ok: u64,
    /// Successful emissions that required `BvhMode::StubMiss`.
    pub bvh_stub_fallback_ok: u64,
    /// Successful emissions that required both `Approximate` and `BvhMode::StubMiss`.
    pub approx_and_bvh_stub_ok: u64,
}

static FSSM_STRICT_OK: AtomicU64 = AtomicU64::new(0);
static FSSM_APPROX_FALLBACK_OK: AtomicU64 = AtomicU64::new(0);
static FSSM_BVH_STUB_FALLBACK_OK: AtomicU64 = AtomicU64::new(0);
static FSSM_APPROX_AND_BVH_STUB_OK: AtomicU64 = AtomicU64::new(0);

static FALLBACK_DIAG_DEDUPER: StagedDiagDeduper<(&'static str, &'static str, String)> =
    StagedDiagDeduper::new(MAX_FSSM_FALLBACK_DIAG_LINES);

/// Return a snapshot of successful `NOBC+FSSM` emission counters by policy mode.
#[must_use]
pub fn fssm_emit_counters() -> FssmEmitCounters {
    FssmEmitCounters {
        strict_ok: FSSM_STRICT_OK.load(Ordering::Relaxed),
        approx_fallback_ok: FSSM_APPROX_FALLBACK_OK.load(Ordering::Relaxed),
        bvh_stub_fallback_ok: FSSM_BVH_STUB_FALLBACK_OK.load(Ordering::Relaxed),
        approx_and_bvh_stub_ok: FSSM_APPROX_AND_BVH_STUB_OK.load(Ordering::Relaxed),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum FssmEmitMode {
    Strict,
    Approx,
    BvhStub,
    ApproxAndBvhStub,
}

impl FssmEmitMode {
    fn from_options(opts: &EmitOptions) -> Self {
        match (opts.helper_lane_policy(), opts.bvh_mode()) {
            (HelperLanePolicy::Strict, BvhMode::Refuse | BvhMode::Software(_)) => Self::Strict,
            (HelperLanePolicy::Approximate, BvhMode::Refuse | BvhMode::Software(_)) => Self::Approx,
            (HelperLanePolicy::Strict, BvhMode::StubMiss) => Self::BvhStub,
            (HelperLanePolicy::Approximate, BvhMode::StubMiss) => Self::ApproxAndBvhStub,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Approx => "approx",
            Self::BvhStub => "bvh_stub",
            Self::ApproxAndBvhStub => "approx+bvh_stub",
        }
    }
}

pub(in super::super) fn record_fssm_emit_success(
    stage: ShaderStage,
    mode: FssmEmitMode,
    strict_err: Option<&str>,
) {
    match mode {
        FssmEmitMode::Strict => {
            FSSM_STRICT_OK.fetch_add(1, Ordering::Relaxed);
            return;
        }
        FssmEmitMode::Approx => {
            FSSM_APPROX_FALLBACK_OK.fetch_add(1, Ordering::Relaxed);
        }
        FssmEmitMode::BvhStub => {
            FSSM_BVH_STUB_FALLBACK_OK.fetch_add(1, Ordering::Relaxed);
        }
        FssmEmitMode::ApproxAndBvhStub => {
            FSSM_APPROX_AND_BVH_STUB_OK.fetch_add(1, Ordering::Relaxed);
        }
    }
    if !crate::trace::d3d12_trace_enabled() || FALLBACK_DIAG_DEDUPER.is_full(Some(stage)) {
        return;
    }
    let stage_str = stage_label(Some(stage));
    let mode_str = mode.as_str();
    let sanitized_err =
        sanitize_diag_error_with_cap(strict_err.unwrap_or("unknown"), MAX_FSSM_SPV_ERR_CHARS);
    let normalized_err = normalize_spv_err_for_dedup(&sanitized_err);
    if FALLBACK_DIAG_DEDUPER.try_acquire(Some(stage), (stage_str, mode_str, normalized_err)) {
        eprintln!(
            "[nyxia-d3d12] fssm_fallback_diag stage={stage_str} mode={mode_str} strict_err={sanitized_err}"
        );
    }
}

fn is_bvh_refusal(err: &gfx10_spv::ShaderError) -> bool {
    matches!(
        err,
        gfx10_spv::ShaderError::Unsupported {
            what: "image_bvh_intersect_ray" | "image_bvh64_intersect_ray",
            ..
        }
    )
}

pub(in super::super) fn is_helper_lane_approx_refusal(err: &gfx10_spv::ShaderError) -> bool {
    matches!(
        err,
        gfx10_spv::ShaderError::Unsupported {
            what: "dpp helper lane"
                | "masked image sample"
                | "masked image sample helper lane"
                | "side effect in wqm"
                | "helper lane mask ballot"
                | "movrel in fragment"
                | "permlane helper lane"
                | "permlane unlaunched lane"
                | "unlaunched mask bits"
                | "old value is not defined"
                | "pc pointer read as data",
            ..
        }
    )
}

/// Pure name/field pre-selection predicate for shaders that are unconditionally
/// refused under [`HelperLanePolicy::Strict`] by `gfx10-spv` (mirroring the
/// emitter's pure opcode check in `emit_stage/mod.rs`).
///
/// Refusals that depend on emitter interference, region, or dataflow analyses
/// (`dpp helper lane`, `masked image sample*`, `side effect in wqm`,
/// `helper lane mask ballot`, `permlane*`, `unlaunched mask bits`,
/// `old value is not defined`, `pc pointer read as data`) stay on the
/// Strict-first fallback loop rather than being duplicated here.
pub(in super::super) fn program_needs_helper_lane_approx(
    program: &ir::Program,
    stage: ShaderStage,
) -> bool {
    if stage != ShaderStage::Fragment {
        return false;
    }
    program.blocks.iter().any(|b| {
        b.insts.iter().any(|inst| {
            matches!(
                inst.name(),
                "v_movrels_b32"
                    | "v_movreld_b32"
                    | "v_movrelsd_b32"
                    | "v_movrelsd_2_b32"
                    | "v_swaprel_b32"
                    | "v_swap_b32"
            )
        })
    })
}

/// Pure name pre-selection predicate for compute shaders containing
/// `image_bvh*_intersect_ray`, which `gfx10-spv` unconditionally refuses under
/// [`BvhMode::Refuse`].
pub(in super::super) fn program_needs_bvh_stub(program: &ir::Program) -> bool {
    program.blocks.iter().any(|b| {
        b.insts.iter().any(|inst| {
            matches!(
                inst.name(),
                "image_bvh_intersect_ray" | "image_bvh64_intersect_ray"
            )
        })
    })
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn emit_compute_with_fallback(
    program: &ir::Program,
    io: &Io,
    root_block: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    local_size: [u32; 3],
    lds_bytes: u32,
    static_sampler_sites: &[StaticSamplerSite],
    use_bvh_software_guest_va: bool,
) -> Result<(SpirvModule, FssmEmitMode, Option<String>), gfx10_spv::ShaderError> {
    let mut opts =
        EmitOptions::default().with_static_sampler_sites(static_sampler_sites.iter().copied());
    let mut first_strict_err: Option<String> = None;
    if program_needs_bvh_stub(program) {
        if use_bvh_software_guest_va {
            opts = opts
                .with_bvh_mode(BvhMode::Software(BvhSpec::rdna2_public_spec()))
                .with_bvh_address_mode(BvhAddressMode::GuestVaHook);
        } else {
            opts = opts.with_bvh_mode(BvhMode::StubMiss);
            first_strict_err = Some("bvh_stub_preselect".to_string());
        }
    }
    if program_needs_helper_lane_approx(program, ShaderStage::Compute) {
        opts = opts.with_helper_lane_policy(HelperLanePolicy::Approximate);
        if first_strict_err.is_none() {
            first_strict_err = Some("movrel_preselect".to_string());
        }
    }
    loop {
        match emit_compute_root_with(
            program,
            io,
            root_block,
            bindings,
            local_size,
            lds_bytes,
            opts.clone(),
        ) {
            Ok(module) => {
                return Ok((module, FssmEmitMode::from_options(&opts), first_strict_err));
            }
            Err(err) => {
                if is_bvh_refusal(&err) && opts.bvh_mode() == BvhMode::Refuse {
                    if use_bvh_software_guest_va {
                        opts = opts
                            .with_bvh_mode(BvhMode::Software(BvhSpec::rdna2_public_spec()))
                            .with_bvh_address_mode(BvhAddressMode::GuestVaHook);
                    } else {
                        if first_strict_err.is_none() {
                            first_strict_err = Some(err.to_string());
                        }
                        opts = opts.with_bvh_mode(BvhMode::StubMiss);
                    }
                } else if is_helper_lane_approx_refusal(&err)
                    && opts.helper_lane_policy() == HelperLanePolicy::Strict
                {
                    if first_strict_err.is_none() {
                        first_strict_err = Some(err.to_string());
                    }
                    opts = opts.with_helper_lane_policy(HelperLanePolicy::Approximate);
                } else {
                    return Err(err);
                }
            }
        }
    }
}
