use super::super::*;
use super::dedup::{StagedDiagDeduper, normalize_spv_err_for_dedup};
use super::format::{MAX_FSSM_SPV_ERR_CHARS, sanitize_diag_error_with_cap, stage_label};

/// Maximum deduplicated `fssm_fallback_diag` lines emitted per shader stage.
pub const MAX_FSSM_FALLBACK_DIAG_LINES: u32 = 64;

/// Parse the diagnostic `NYXIA_FORCE_BVH_STUB` environment variable.
///
/// Only explicit truthy values (`1`, `true`, `yes`, `on`, case-insensitive,
/// whitespace trimmed) force `BvhMode::StubMiss`; unset or anything else
/// keeps the default `BvhMode::Software` + `BvhAddressMode::GuestVaHook` path.
#[must_use]
pub fn parse_force_bvh_stub(raw: Option<&str>) -> bool {
    raw.is_some_and(|text| {
        matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Cached process-wide diagnostic override (`NYXIA_FORCE_BVH_STUB=1`) forcing
/// `BvhMode::StubMiss` instead of `BvhMode::Software` + `GuestVaHook` on the
/// `NOBC+FSSM` compute path.
///
/// Cached once per process via [`OnceLock`], following
/// [`crate::trace::d3d12_trace_enabled`].
#[must_use]
pub fn fssm_force_bvh_stub_enabled() -> bool {
    static FORCE_STUB: OnceLock<bool> = OnceLock::new();
    *FORCE_STUB.get_or_init(|| {
        let raw = std::env::var("NYXIA_FORCE_BVH_STUB").ok();
        parse_force_bvh_stub(raw.as_deref())
    })
}

/// Process-cached compile-time check for opt-in `NYXIA_RT_BVH_TELEMETRY=1`, sharing the single
/// [`crate::rt_control::env_rt_control_config`] cache so compile-time and default dispatch-time
/// settings stay aligned.
#[inline]
#[must_use]
pub fn fssm_bvh_telemetry_enabled() -> bool {
    crate::rt_control::rt_bvh_telemetry_env_enabled()
}

/// Parse the diagnostic `NYXIA_BVH_FLOAT_MODE` environment variable.
///
/// `"native"` (case-insensitive, whitespace trimmed) requests
/// [`BvhFloatMode::NativeFloatPreserve`]; unset or anything else selects
/// [`BvhFloatMode::CheckedPortable`]. Callers must still gate
/// [`BvhFloatMode::NativeFloatPreserve`] on
/// `HostGpu::features().shader_signed_zero_inf_nan_preserve_float32` via
/// [`resolve_bvh_float_mode`].
#[must_use]
pub fn parse_bvh_float_mode(raw: Option<&str>) -> BvhFloatMode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("native") => BvhFloatMode::NativeFloatPreserve,
        _ => BvhFloatMode::CheckedPortable,
    }
}

/// Cached process-wide diagnostic request from `NYXIA_BVH_FLOAT_MODE`
/// (`native` -> [`BvhFloatMode::NativeFloatPreserve`], default
/// [`BvhFloatMode::CheckedPortable`]).
///
/// Must be combined with [`resolve_bvh_float_mode`] against
/// `HostGpu::features().shader_signed_zero_inf_nan_preserve_float32` before
/// emitting SPIR-V.
#[must_use]
pub fn fssm_bvh_float_mode_requested() -> BvhFloatMode {
    static FLOAT_MODE: OnceLock<BvhFloatMode> = OnceLock::new();
    *FLOAT_MODE.get_or_init(|| {
        let raw = std::env::var("NYXIA_BVH_FLOAT_MODE").ok();
        parse_bvh_float_mode(raw.as_deref())
    })
}

/// Gate a requested [`BvhFloatMode`] against host support for Vulkan 1.2
/// `shaderSignedZeroInfNanPreserveFloat32`, falling back safely to
/// [`BvhFloatMode::CheckedPortable`] whenever the host lacks support.
#[must_use]
pub const fn resolve_bvh_float_mode(
    requested: BvhFloatMode,
    host_supports_preserve_f32: bool,
) -> BvhFloatMode {
    match requested {
        BvhFloatMode::NativeFloatPreserve if host_supports_preserve_f32 => {
            BvhFloatMode::NativeFloatPreserve
        }
        BvhFloatMode::NativeFloatPreserve | BvhFloatMode::CheckedPortable => {
            BvhFloatMode::CheckedPortable
        }
    }
}

/// Resolve the effective [`F32DenormMode`] against host support for Vulkan 1.2
/// `shaderDenormFlushToZeroFloat32`, failing closed to [`F32DenormMode::Software`]
/// whenever the host lacks support.
#[must_use]
pub const fn resolve_f32_denorm_mode(
    env_override: Option<F32DenormMode>,
    host_supports_ftz_f32: bool,
) -> F32DenormMode {
    match env_override {
        Some(F32DenormMode::Software) => F32DenormMode::Software,
        Some(F32DenormMode::HardwareFtz32) | None if host_supports_ftz_f32 => {
            F32DenormMode::HardwareFtz32
        }
        Some(F32DenormMode::HardwareFtz32) | None => F32DenormMode::Software,
    }
}

/// Parse the diagnostic `NYXIA_F32_DENORM_MODE` environment variable.
///
/// `"software"` forces [`F32DenormMode::Software`]; `"hw_ftz"` explicitly requests
/// [`F32DenormMode::HardwareFtz32`]; unset or anything else returns `None`
/// (capability-gated auto).
#[must_use]
pub fn parse_f32_denorm_mode_override(raw: Option<&str>) -> Option<F32DenormMode> {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("software") => Some(F32DenormMode::Software),
        Some("hw_ftz") => Some(F32DenormMode::HardwareFtz32),
        _ => None,
    }
}

/// Cached process-wide diagnostic override from `NYXIA_F32_DENORM_MODE`
/// (`software` | `hw_ftz`; unset/other = capability-gated auto).
///
/// Must be combined with [`resolve_f32_denorm_mode`] against
/// `HostGpu::features().shader_denorm_flush_to_zero_float32` before
/// emitting SPIR-V.
#[must_use]
pub fn fssm_f32_denorm_mode_override() -> Option<F32DenormMode> {
    static DENORM_OVERRIDE: OnceLock<Option<F32DenormMode>> = OnceLock::new();
    *DENORM_OVERRIDE.get_or_init(|| {
        let raw = std::env::var("NYXIA_F32_DENORM_MODE").ok();
        parse_f32_denorm_mode_override(raw.as_deref())
    })
}

/// Process-wide counters tracking successful `NOBC+FSSM` emissions by policy mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FssmEmitCounters {
    /// Successful emissions under default `Strict` + `BvhMode::Refuse`.
    pub strict_ok: u64,
    /// Successful emissions that required `HelperLanePolicy::Approximate`.
    pub approx_fallback_ok: u64,
    /// Successful emissions that lowered `image_bvh*_intersect_ray` via
    /// `BvhMode::Software` under `HelperLanePolicy::Strict`.
    pub bvh_software_ok: u64,
    /// Successful emissions that required `HelperLanePolicy::Approximate` and
    /// lowered `image_bvh*_intersect_ray` via `BvhMode::Software`.
    pub approx_and_bvh_software_ok: u64,
    /// Successful emissions that required `BvhMode::StubMiss` (traversal not performed).
    pub bvh_stub_fallback_ok: u64,
    /// Successful emissions that required both `Approximate` and `BvhMode::StubMiss`.
    pub approx_and_bvh_stub_ok: u64,
}

static FSSM_STRICT_OK: AtomicU64 = AtomicU64::new(0);
static FSSM_APPROX_FALLBACK_OK: AtomicU64 = AtomicU64::new(0);
static FSSM_BVH_SOFTWARE_OK: AtomicU64 = AtomicU64::new(0);
static FSSM_APPROX_AND_BVH_SOFTWARE_OK: AtomicU64 = AtomicU64::new(0);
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
        bvh_software_ok: FSSM_BVH_SOFTWARE_OK.load(Ordering::Relaxed),
        approx_and_bvh_software_ok: FSSM_APPROX_AND_BVH_SOFTWARE_OK.load(Ordering::Relaxed),
        bvh_stub_fallback_ok: FSSM_BVH_STUB_FALLBACK_OK.load(Ordering::Relaxed),
        approx_and_bvh_stub_ok: FSSM_APPROX_AND_BVH_STUB_OK.load(Ordering::Relaxed),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum FssmEmitMode {
    Strict,
    Approx,
    BvhSoftware,
    ApproxAndBvhSoftware,
    BvhStub,
    ApproxAndBvhStub,
}

impl FssmEmitMode {
    pub(in super::super) fn from_options(opts: &EmitOptions) -> Self {
        match (opts.helper_lane_policy(), opts.bvh_mode()) {
            (HelperLanePolicy::Strict, BvhMode::Refuse) => Self::Strict,
            (HelperLanePolicy::Approximate, BvhMode::Refuse) => Self::Approx,
            (HelperLanePolicy::Strict, BvhMode::Software(_)) => Self::BvhSoftware,
            (HelperLanePolicy::Approximate, BvhMode::Software(_)) => Self::ApproxAndBvhSoftware,
            (HelperLanePolicy::Strict, BvhMode::StubMiss) => Self::BvhStub,
            (HelperLanePolicy::Approximate, BvhMode::StubMiss) => Self::ApproxAndBvhStub,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Approx => "approx",
            Self::BvhSoftware => "bvh_software",
            Self::ApproxAndBvhSoftware => "approx+bvh_software",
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
        FssmEmitMode::BvhSoftware => {
            FSSM_BVH_SOFTWARE_OK.fetch_add(1, Ordering::Relaxed);
            return;
        }
        FssmEmitMode::Approx => {
            FSSM_APPROX_FALLBACK_OK.fetch_add(1, Ordering::Relaxed);
        }
        FssmEmitMode::ApproxAndBvhSoftware => {
            FSSM_APPROX_AND_BVH_SOFTWARE_OK.fetch_add(1, Ordering::Relaxed);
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

/// Pure mnemonic predicate for `image_bvh*_intersect_ray` instructions, which
/// `gfx10-spv` refuses under [`BvhMode::Refuse`] and lowers via `BvhMode::Software`
/// / `BvhMode::StubMiss` otherwise.
pub(in super::super) fn is_bvh_intersect_mnemonic(name: &str) -> bool {
    matches!(
        name,
        "image_bvh_intersect_ray" | "image_bvh64_intersect_ray"
    )
}

fn is_bvh_refusal(err: &gfx10_spv::ShaderError) -> bool {
    matches!(
        err,
        gfx10_spv::ShaderError::Unsupported { what, .. } if is_bvh_intersect_mnemonic(what)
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
        b.insts
            .iter()
            .any(|inst| is_bvh_intersect_mnemonic(inst.name()))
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
    bvh_float_mode: BvhFloatMode,
    bvh_telemetry: BvhTelemetry,
    f32_denorm_mode: F32DenormMode,
) -> Result<(SpirvModule, FssmEmitMode, Option<String>), gfx10_spv::ShaderError> {
    let mut opts = EmitOptions::default()
        .with_static_sampler_sites(static_sampler_sites.iter().copied())
        .with_f32_denorm_mode(f32_denorm_mode);
    let mut first_strict_err: Option<String> = None;
    if program_needs_bvh_stub(program) {
        if use_bvh_software_guest_va {
            opts = opts
                .with_bvh_mode(BvhMode::Software(BvhSpec::rdna2_public_spec()))
                .with_bvh_address_mode(BvhAddressMode::GuestVaHook)
                .with_bvh_float_mode(bvh_float_mode)
                .with_bvh_telemetry(bvh_telemetry);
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
                            .with_bvh_address_mode(BvhAddressMode::GuestVaHook)
                            .with_bvh_float_mode(bvh_float_mode)
                            .with_bvh_telemetry(bvh_telemetry);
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
