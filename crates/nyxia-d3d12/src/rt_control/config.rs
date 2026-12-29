//! Fail-closed RT stage gate (`NYXIA_RT_STAGE`), PSO hex-prefix allow/deny filters
//! (`NYXIA_RT_ALLOW_PSO` / `NYXIA_RT_DENY_PSO`), and opt-in timestamp toggle
//! (`NYXIA_RT_TIMESTAMPS`).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// Environment variable selecting the incremental RT bringup stage (`0`/`off`, `1`/`builders`,
/// `all`/`4`, or unset). Unrecognized non-empty values fail closed to [`RtStage::Off`].
pub const RT_STAGE_ENV: &str = "NYXIA_RT_STAGE";

/// Environment variable specifying comma-separated lowercase hex PSO shader-digest prefixes
/// allowed to run when a compute PSO uses VA-translated BDA.
pub const RT_ALLOW_PSO_ENV: &str = "NYXIA_RT_ALLOW_PSO";

/// Environment variable specifying comma-separated lowercase hex PSO shader-digest prefixes
/// denied (skipped) when a compute PSO uses VA-translated BDA. Deny always dominates allow.
pub const RT_DENY_PSO_ENV: &str = "NYXIA_RT_DENY_PSO";

/// Environment variable enabling internal per-pass RT GPU timestamp queries (`1`/`true`/`on`).
pub const RT_TIMESTAMPS_ENV: &str = "NYXIA_RT_TIMESTAMPS";

/// Environment variable enabling opt-in Gantry software BVH intersection telemetry counters
/// (`1`/`true`/`yes`/`on`; default `false`, fail-closed on invalid values).
pub const RT_BVH_TELEMETRY_ENV: &str = "NYXIA_RT_BVH_TELEMETRY";

/// Environment variable enabling opt-in bounded BVH shadow-subrange validation readbacks
/// (`1`/`true`/`yes`/`on`; default `false`, `#1016`).
pub const RT_DIAG_VALIDATE_ENV: &str = "NYXIA_RT_DIAG_VALIDATE";

/// Longest wait for any GPU readback submitted by the RT diagnostics. On expiry the sample is
/// lost and the handles of the unfinished copy are kept.
pub(crate) const DIAG_READBACK_TIMEOUT_NS: u64 = 5_000_000_000;

/// Environment variable selecting the opt-in safe PSB-UMA diagnostic execution mode (`#1009`, `#1015`).
///
/// Recognized values: `"verified_extent"`, `"shadow_arena"`. `"off"`, empty/unset, or any
/// unrecognized value fails closed to [`DiagPsbUmaMode::Off`].
pub const DIAG_PSB_UMA_MODE_ENV: &str = "NYXIA_DIAG_PSB_UMA_MODE";

/// Environment variable toggling Loop-3 indirect-VA task-buffer shadowing in `shadow_arena` mode
/// (`#1062`). Default `true`; `"0"`, `"false"`, `"off"`, or `"no"` disables Loop 3 for A/B
/// isolation.
pub const DIAG_SHADOW_LOOP3_ENV: &str = "NYXIA_DIAG_SHADOW_LOOP3";

/// Environment variable toggling exact-base GPU-written anchor tracking and copy redirection in
/// `shadow_arena` mode (`#1064`). Default `true`; `"0"`, `"false"`, `"off"`, or `"no"` disables
/// anchor recording and exact-base copy redirection for A/B isolation.
pub const DIAG_SHADOW_ANCHORS_ENV: &str = "NYXIA_DIAG_SHADOW_ANCHORS";

/// Environment variable toggling ordinary (non-PSB-guarded) compute root UAV write tracking on
/// already-shadowed UMA slabs in `shadow_arena` mode (`#1064`). Default `true`; `"0"`, `"false"`,
/// `"off"`, or `"no"` disables ordinary UAV write tracking for A/B isolation.
pub const DIAG_SHADOW_ORDINARY_UAV_ENV: &str = "NYXIA_DIAG_SHADOW_ORDINARY_UAV";

/// Opt-in safe diagnostic execution mode for guarded mutating PSB bitcasts over UMA (`#1009`, `#1015`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum DiagPsbUmaMode {
    /// Default fail-closed production gate (`#923`), code-path-identical with zero extra lookups.
    #[default]
    Off = 0,
    /// Opt-in diagnostic execution admitting guarded mutating PSB draws/dispatches only when
    /// `!mutating_unknown_root` and every param in `mutating_root_param_mask` is bound and
    /// bounded to a trustworthy logical extent (`placed`, `sparse_alias`, `xmem_alloc`,
    /// `xmem_mapping`). Coarse classes (`virtual_region`, `virtual_alloc`, `unknown`) stay
    /// fail-closed.
    VerifiedExtent = 1,
    /// Opt-in diagnostic execution isolating coarse host-imported `virtual_region` UMA slabs
    /// behind GPU-only shadow `VkBuffer`s with creation-only one-way guest -> shadow fill and
    /// presence-based all-readers redirection (root descriptors + GPU VA->BDA table).
    /// Trustworthy-extent params keep the `verified_extent` path; `uses_unguarded`,
    /// `mutating_unknown_root`, unbound/table-bound mutating params, chunk-crossing rooted
    /// descriptors, and graphics draws/dispatches stay fail-closed (`#1015`).
    ShadowArena = 2,
}

impl DiagPsbUmaMode {
    /// Privacy-safe static token for diagnostics and logs.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::VerifiedExtent => "verified_extent",
            Self::ShadowArena => "shadow_arena",
        }
    }

    /// Whether bind-time trustworthy logical-extent clamping (`#1009`) is active.
    #[inline]
    #[must_use]
    pub const fn uses_verified_extent(self) -> bool {
        matches!(self, Self::VerifiedExtent | Self::ShadowArena)
    }

    #[inline]
    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::VerifiedExtent,
            2 => Self::ShadowArena,
            _ => Self::Off,
        }
    }
}

/// Parse `NYXIA_DIAG_PSB_UMA_MODE`. Only `"verified_extent"` and `"shadow_arena"` enable
/// diagnostic admission; `"off"`, unset/empty, `"shadow_canary"`, or any unrecognized value fails
/// closed to [`DiagPsbUmaMode::Off`].
#[must_use]
pub fn parse_diag_psb_uma_mode(raw: Option<&str>) -> DiagPsbUmaMode {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return DiagPsbUmaMode::Off;
    };
    match s.to_ascii_lowercase().as_str() {
        "verified_extent" => DiagPsbUmaMode::VerifiedExtent,
        "shadow_arena" => DiagPsbUmaMode::ShadowArena,
        // Fail closed on "off", deferred modes like "shadow_canary", or any unrecognized string.
        _ => DiagPsbUmaMode::Off,
    }
}

static ENV_DIAG_PSB_UMA_MODE: OnceLock<DiagPsbUmaMode> = OnceLock::new();

/// Process-cached [`DiagPsbUmaMode`] parsed once from `NYXIA_DIAG_PSB_UMA_MODE`.
#[inline]
#[must_use]
pub fn env_diag_psb_uma_mode() -> DiagPsbUmaMode {
    *ENV_DIAG_PSB_UMA_MODE.get_or_init(|| {
        parse_diag_psb_uma_mode(std::env::var(DIAG_PSB_UMA_MODE_ENV).ok().as_deref())
    })
}

/// Parse `NYXIA_DIAG_SHADOW_LOOP3`. Default is `true`; `"0"`, `"false"`, `"off"`, or `"no"`
/// (case-insensitive) disables Loop-3 indirect-VA shadowing for A/B testing (`#1062`).
#[must_use]
pub fn parse_diag_shadow_loop3_enabled(raw: Option<&str>) -> bool {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !matches!(
        s.to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

static ENV_DIAG_SHADOW_LOOP3: OnceLock<bool> = OnceLock::new();

/// Process-cached `NYXIA_DIAG_SHADOW_LOOP3` flag (default `true`, `#1062`).
#[inline]
#[must_use]
pub fn env_diag_shadow_loop3_enabled() -> bool {
    *ENV_DIAG_SHADOW_LOOP3.get_or_init(|| {
        parse_diag_shadow_loop3_enabled(std::env::var(DIAG_SHADOW_LOOP3_ENV).ok().as_deref())
    })
}

/// Parse `NYXIA_DIAG_SHADOW_ANCHORS`. Default is `true`; `"0"`, `"false"`, `"off"`, or `"no"`
/// (case-insensitive) disables exact-base anchor tracking and copy redirection (`#1064`).
#[must_use]
pub fn parse_diag_shadow_anchors_enabled(raw: Option<&str>) -> bool {
    parse_diag_shadow_loop3_enabled(raw)
}

static ENV_DIAG_SHADOW_ANCHORS: OnceLock<bool> = OnceLock::new();

/// Process-cached `NYXIA_DIAG_SHADOW_ANCHORS` flag (default `true`, `#1064`).
#[inline]
#[must_use]
pub fn env_diag_shadow_anchors_enabled() -> bool {
    *ENV_DIAG_SHADOW_ANCHORS.get_or_init(|| {
        parse_diag_shadow_anchors_enabled(std::env::var(DIAG_SHADOW_ANCHORS_ENV).ok().as_deref())
    })
}

/// Parse `NYXIA_DIAG_SHADOW_ORDINARY_UAV`. Default is `true`; `"0"`, `"false"`, `"off"`, or `"no"`
/// (case-insensitive) disables ordinary compute root UAV tracking on already-shadowed slabs
/// (`#1064`).
#[must_use]
pub fn parse_diag_shadow_ordinary_uav_enabled(raw: Option<&str>) -> bool {
    parse_diag_shadow_loop3_enabled(raw)
}

static ENV_DIAG_SHADOW_ORDINARY_UAV: OnceLock<bool> = OnceLock::new();

/// Process-cached `NYXIA_DIAG_SHADOW_ORDINARY_UAV` flag (default `true`, `#1064`).
#[inline]
#[must_use]
pub fn env_diag_shadow_ordinary_uav_enabled() -> bool {
    *ENV_DIAG_SHADOW_ORDINARY_UAV.get_or_init(|| {
        parse_diag_shadow_ordinary_uav_enabled(
            std::env::var(DIAG_SHADOW_ORDINARY_UAV_ENV).ok().as_deref(),
        )
    })
}

/// Incremental RT bringup stage gate (`#937`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RtStage {
    /// `0` / `off`: skip ALL `uses_va_translated_bda` compute dispatches (controlled A/B baseline).
    Off,
    /// `1` / `builders`: admit VA builders/refits (`uses_va_translated_bda && !uses_bvh_software_traversal`),
    /// skip software BVH traversal (`uses_bvh_software_traversal`).
    BuildersOnly,
    /// Unset / `all` / `4`: admit both VA builders and software BVH traversal (default).
    #[default]
    All,
}

impl RtStage {
    /// Privacy-safe static label for diagnostics and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::BuildersOnly => "builders",
            Self::All => "all",
        }
    }
}

/// Structural classification of a VA-translated compute PSO (`#937`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RtPassKind {
    /// `uses_va_translated_bda && !uses_bvh_software_traversal`.
    VaBuilder,
    /// `uses_va_translated_bda && uses_bvh_software_traversal`.
    BvhTraversal,
}

impl RtPassKind {
    /// Classify from the structurally verified `uses_bvh_software_traversal` flag.
    #[inline]
    #[must_use]
    pub const fn from_bvh_flag(uses_bvh_software_traversal: bool) -> Self {
        if uses_bvh_software_traversal {
            Self::BvhTraversal
        } else {
            Self::VaBuilder
        }
    }

    /// Stable static token emitted in `frame_inspect`, traces, and `--probe-summary-json`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VaBuilder => "rt_va_builder",
            Self::BvhTraversal => "rt_bvh_traversal",
        }
    }
}

/// Reason a VA-translated compute dispatch was skipped by the RT stage/PSO gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtGateSkipReason {
    /// `NYXIA_RT_STAGE=0|off` (or unrecognized fail-closed value).
    StageOff,
    /// `NYXIA_RT_STAGE=1|builders` skipped a software BVH traversal dispatch.
    BuildersOnly,
    /// PSO hash matched a prefix in `NYXIA_RT_DENY_PSO`.
    PsoDenied,
    /// `NYXIA_RT_ALLOW_PSO` was active and the PSO hash matched none of its prefixes.
    PsoNotAllowed,
}

impl RtGateSkipReason {
    /// Stable static token emitted in `frame_inspect` skip events and D3D12 trace lines.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StageOff => "rt_stage_off",
            Self::BuildersOnly => "rt_stage_builders_only",
            Self::PsoDenied => "rt_pso_denied",
            Self::PsoNotAllowed => "rt_pso_not_allowed",
        }
    }
}

/// Decision returned by the RT dispatch gate for a `uses_va_translated_bda` compute dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RtGateDecision {
    /// Admit the dispatch for execution.
    Admit,
    /// Skip the dispatch before root flush / VA-table sync.
    Skip {
        kind: RtPassKind,
        reason: RtGateSkipReason,
        pso_hash: String,
    },
}

/// Format the leading 8 bytes (16 lowercase hex chars) of a 32-byte BLAKE3 shader digest.
#[must_use]
pub fn format_pso_hash_prefix(digest: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(16);
    for &b in &digest[..8] {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Zero-allocation nibble prefix match of a lowercase ASCII hex string (`1..=64` chars)
/// against a 32-byte BLAKE3 digest. Returns `false` for empty, oversized, or non-hex prefixes.
#[must_use]
pub fn digest_matches_hex_prefix(digest: &[u8; 32], prefix: &str) -> bool {
    let bytes = prefix.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    for (i, &ch) in bytes.iter().enumerate() {
        let nibble = match ch {
            b'0'..=b'9' => ch - b'0',
            b'a'..=b'f' => ch - b'a' + 10,
            b'A'..=b'F' => ch - b'A' + 10,
            _ => return false,
        };
        let byte = digest[i / 2];
        let expected = if i % 2 == 0 { byte >> 4 } else { byte & 0x0F };
        if nibble != expected {
            return false;
        }
    }
    true
}

/// Parse `NYXIA_RT_STAGE`. Unset/empty defaults to [`RtStage::All`]; unrecognized non-empty
/// values fail closed to [`RtStage::Off`].
#[must_use]
pub fn parse_rt_stage(raw: Option<&str>) -> RtStage {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return RtStage::All;
    };
    match s.to_ascii_lowercase().as_str() {
        "0" | "off" | "none" | "false" => RtStage::Off,
        "1" | "builders" | "builder" => RtStage::BuildersOnly,
        "all" | "4" | "full" | "on" | "true" => RtStage::All,
        // Fail closed on unrecognized stage strings so a typo never admits traversal unexpectedly.
        _ => RtStage::Off,
    }
}

/// Normalize one comma-separated hex prefix token (lowercase, optional `0x` stripped).
fn normalize_hex_prefix(token: &str) -> Option<String> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return None;
    }
    let stripped = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if stripped.is_empty()
        || stripped.len() > 64
        || !stripped.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return None;
    }
    Some(stripped.to_ascii_lowercase())
}

/// Parse a comma-separated PSO hex-prefix filter env var.
///
/// - `None` / empty / whitespace-only returns `None` (filter inactive).
/// - Non-empty input returns `Some(valid_lowercase_prefixes)`. If every token in a non-empty
///   allowlist is malformed, returns `Some(Vec::new())` so allowlists fail closed (admit nothing).
#[must_use]
pub fn parse_pso_hex_prefix_list(raw: Option<&str>) -> Option<Vec<String>> {
    let s = raw.map(str::trim).filter(|s| !s.is_empty())?;
    let mut out = Vec::new();
    for tok in s.split(',') {
        if let Some(norm) = normalize_hex_prefix(tok)
            && !out.contains(&norm)
        {
            out.push(norm);
        }
    }
    Some(out)
}

/// Parse `NYXIA_RT_TIMESTAMPS` (`1`/`true`/`yes`/`on` enables; default `false`).
#[must_use]
pub fn parse_rt_timestamps_enabled(raw: Option<&str>) -> bool {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    matches!(s.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
}

/// Parse `NYXIA_RT_BVH_TELEMETRY` (`1`/`true`/`yes`/`on` enables; default `false`, fail-closed
/// on unrecognized values).
#[must_use]
pub fn parse_rt_bvh_telemetry_enabled(raw: Option<&str>) -> bool {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    matches!(s.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
}

/// Parse `NYXIA_RT_DIAG_VALIDATE` (`1`/`true`/`yes`/`on` enables; default `false`, fails closed on
/// unrecognized values).
#[must_use]
pub fn parse_rt_diag_validate_enabled(raw: Option<&str>) -> bool {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    matches!(s.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
}

/// Immutable diagnostic control configuration for incremental RT bringup (`#937`, `#1016`, `#1019`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RtControlConfig {
    /// Active stage gate (`All` by default).
    pub stage: RtStage,
    /// Optional PSO hex-prefix allowlist (`Some(vec)` restricts VA-translated dispatches to
    /// matching PSOs; `Some(vec![])` fails closed by rejecting all).
    pub allow_pso: Option<Vec<String>>,
    /// PSO hex-prefix denylist (takes precedence over `allow_pso`).
    pub deny_pso: Vec<String>,
    /// Whether opt-in internal per-pass RT GPU timestamp queries are enabled.
    pub timestamps_enabled: bool,
    /// Whether opt-in software BVH intersection telemetry counters are enabled (`#1019`).
    pub bvh_telemetry_enabled: bool,
    /// Whether opt-in bounded BVH shadow-subrange validation readbacks are enabled (`#1016`).
    pub diag_validate_enabled: bool,
}

impl RtControlConfig {
    /// Parse an [`RtControlConfig`] from an arbitrary env-var lookup function (for unit tests).
    #[must_use]
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        let stage = parse_rt_stage(lookup(RT_STAGE_ENV).as_deref());
        let allow_pso = parse_pso_hex_prefix_list(lookup(RT_ALLOW_PSO_ENV).as_deref());
        let deny_pso =
            parse_pso_hex_prefix_list(lookup(RT_DENY_PSO_ENV).as_deref()).unwrap_or_default();
        let timestamps_enabled = parse_rt_timestamps_enabled(lookup(RT_TIMESTAMPS_ENV).as_deref());
        let bvh_telemetry_enabled =
            parse_rt_bvh_telemetry_enabled(lookup(RT_BVH_TELEMETRY_ENV).as_deref());
        let diag_validate_enabled =
            parse_rt_diag_validate_enabled(lookup(RT_DIAG_VALIDATE_ENV).as_deref());
        Self {
            stage,
            allow_pso,
            deny_pso,
            timestamps_enabled,
            bvh_telemetry_enabled,
            diag_validate_enabled,
        }
    }

    /// Return `true` when any stage or PSO filter could reject a VA-translated dispatch.
    #[inline]
    #[must_use]
    pub fn is_gate_active(&self) -> bool {
        self.stage != RtStage::All || self.allow_pso.is_some() || !self.deny_pso.is_empty()
    }

    /// Evaluate the RT gate for a compute PSO that has `uses_va_translated_bda == true`.
    #[must_use]
    pub fn evaluate_va_compute(
        &self,
        uses_bvh_software_traversal: bool,
        shader_digest: Option<[u8; 32]>,
    ) -> RtGateDecision {
        let kind = RtPassKind::from_bvh_flag(uses_bvh_software_traversal);
        let pso_hash = || {
            shader_digest
                .map(format_pso_hash_prefix)
                .unwrap_or_else(|| "0000000000000000".to_string())
        };

        match self.stage {
            RtStage::Off => {
                return RtGateDecision::Skip {
                    kind,
                    reason: RtGateSkipReason::StageOff,
                    pso_hash: pso_hash(),
                };
            }
            RtStage::BuildersOnly if uses_bvh_software_traversal => {
                return RtGateDecision::Skip {
                    kind,
                    reason: RtGateSkipReason::BuildersOnly,
                    pso_hash: pso_hash(),
                };
            }
            RtStage::BuildersOnly | RtStage::All => {}
        }

        if !self.deny_pso.is_empty()
            && let Some(ref digest) = shader_digest
            && self
                .deny_pso
                .iter()
                .any(|p| digest_matches_hex_prefix(digest, p))
        {
            return RtGateDecision::Skip {
                kind,
                reason: RtGateSkipReason::PsoDenied,
                pso_hash: pso_hash(),
            };
        }

        if let Some(ref allow) = self.allow_pso {
            let allowed = shader_digest
                .as_ref()
                .is_some_and(|digest| allow.iter().any(|p| digest_matches_hex_prefix(digest, p)));
            if !allowed {
                return RtGateDecision::Skip {
                    kind,
                    reason: RtGateSkipReason::PsoNotAllowed,
                    pso_hash: pso_hash(),
                };
            }
        }

        RtGateDecision::Admit
    }
}

static ENV_RT_CONTROL: OnceLock<Arc<RtControlConfig>> = OnceLock::new();

/// Process-cached [`RtControlConfig`] parsed once from environment variables.
#[must_use]
pub fn env_rt_control_config() -> &'static Arc<RtControlConfig> {
    ENV_RT_CONTROL.get_or_init(|| Arc::new(RtControlConfig::from_lookup(|k| std::env::var(k).ok())))
}

/// Whether `NYXIA_RT_TIMESTAMPS` is enabled in the process environment.
#[inline]
#[must_use]
pub fn rt_timestamps_env_enabled() -> bool {
    env_rt_control_config().timestamps_enabled
}

/// Whether `NYXIA_RT_BVH_TELEMETRY` is enabled in the process environment.
#[inline]
#[must_use]
pub fn rt_bvh_telemetry_env_enabled() -> bool {
    env_rt_control_config().bvh_telemetry_enabled
}

/// Whether `NYXIA_RT_DIAG_VALIDATE` is enabled in the process environment.
#[inline]
#[must_use]
pub fn rt_diag_validate_env_enabled() -> bool {
    env_rt_control_config().diag_validate_enabled
}

static OBSERVED_RT_BVH_TRAVERSAL_DISPATCHES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// The calling thread's own count, which tests running at the same time cannot change.
    static THREAD_BVH_TRAVERSAL_DISPATCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// What the calling thread has recorded since it last reset the count.
#[cfg(test)]
pub(crate) fn thread_rt_bvh_traversal_dispatches() -> u64 {
    THREAD_BVH_TRAVERSAL_DISPATCHES.get()
}

/// Increment the process-global counter of admitted [`RtPassKind::BvhTraversal`] dispatches.
///
/// Recorded unconditionally on every admitted traversal dispatch regardless of
/// `NYXIA_RT_TIMESTAMPS` so traversal-specific `frame_inspect` triggers work on both
/// instrumented and uninstrumented runs.
#[inline]
pub fn record_observed_rt_bvh_traversal_dispatch() {
    OBSERVED_RT_BVH_TRAVERSAL_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    THREAD_BVH_TRAVERSAL_DISPATCHES.set(THREAD_BVH_TRAVERSAL_DISPATCHES.get() + 1);
}

/// Return the number of admitted [`RtPassKind::BvhTraversal`] dispatches observed in the
/// current session.
#[inline]
#[must_use]
pub fn observed_rt_bvh_traversal_dispatches() -> u64 {
    OBSERVED_RT_BVH_TRAVERSAL_DISPATCHES.load(Ordering::Relaxed)
}

/// Reset the process-global admitted [`RtPassKind::BvhTraversal`] dispatch counter at session
/// begin so prior sessions cannot leak into a new run.
#[inline]
pub fn reset_observed_rt_bvh_traversal_dispatches() {
    OBSERVED_RT_BVH_TRAVERSAL_DISPATCHES.store(0, Ordering::Release);
    #[cfg(test)]
    THREAD_BVH_TRAVERSAL_DISPATCHES.set(0);
}

/// Device-scoped RT diagnostic control holder supporting lock-free hot-path checks and
/// race-free per-device test overrides (`DeviceState::set_rt_control`).
pub struct RtControlState {
    fast_gate_active: AtomicBool,
    timestamps_enabled: AtomicBool,
    bvh_telemetry_enabled: AtomicBool,
    diag_validate_enabled: AtomicBool,
    diag_psb_uma_mode: AtomicU8,
    diag_shadow_loop3_enabled: AtomicBool,
    diag_shadow_anchors_enabled: AtomicBool,
    diag_shadow_ordinary_uav_enabled: AtomicBool,
    config: RwLock<Arc<RtControlConfig>>,
    bvh_validation: Mutex<super::bvh_validate::BvhValidationSnapshot>,
    bvh_traversal_validation: Mutex<super::bvh_validate::BvhTraversalValidateSnapshot>,
}

impl RtControlState {
    /// Construct from the process-cached environment configuration.
    #[must_use]
    pub fn from_env() -> Self {
        let cfg = Arc::clone(env_rt_control_config());
        Self::from_arc(cfg, env_diag_psb_uma_mode())
    }

    /// Construct with an explicit [`RtControlConfig`] (for tests and programmatic overrides).
    #[must_use]
    pub fn with_config(cfg: RtControlConfig) -> Self {
        Self::from_arc(Arc::new(cfg), env_diag_psb_uma_mode())
    }

    fn from_arc(cfg: Arc<RtControlConfig>, diag_mode: DiagPsbUmaMode) -> Self {
        Self {
            fast_gate_active: AtomicBool::new(cfg.is_gate_active()),
            timestamps_enabled: AtomicBool::new(cfg.timestamps_enabled),
            bvh_telemetry_enabled: AtomicBool::new(cfg.bvh_telemetry_enabled),
            diag_validate_enabled: AtomicBool::new(cfg.diag_validate_enabled),
            diag_psb_uma_mode: AtomicU8::new(diag_mode as u8),
            diag_shadow_loop3_enabled: AtomicBool::new(env_diag_shadow_loop3_enabled()),
            diag_shadow_anchors_enabled: AtomicBool::new(env_diag_shadow_anchors_enabled()),
            diag_shadow_ordinary_uav_enabled: AtomicBool::new(
                env_diag_shadow_ordinary_uav_enabled(),
            ),
            config: RwLock::new(cfg),
            bvh_validation: Mutex::new(super::bvh_validate::BvhValidationSnapshot::default()),
            bvh_traversal_validation: Mutex::new(
                super::bvh_validate::BvhTraversalValidateSnapshot::default(),
            ),
        }
    }

    /// Override the opt-in PSB-UMA diagnostic mode on this device/command-list state without
    /// mutating process environment variables.
    pub fn set_diag_psb_uma_mode(&self, mode: DiagPsbUmaMode) {
        self.diag_psb_uma_mode.store(mode as u8, Ordering::Release);
    }

    /// Lock-free atomic read of the active [`DiagPsbUmaMode`].
    #[inline]
    #[must_use]
    pub fn diag_psb_uma_mode(&self) -> DiagPsbUmaMode {
        DiagPsbUmaMode::from_u8(self.diag_psb_uma_mode.load(Ordering::Acquire))
    }

    /// Override the opt-in Loop-3 indirect-VA shadowing toggle on this device/command-list state
    /// without mutating process environment variables (`#1062`).
    pub fn set_diag_shadow_loop3_enabled(&self, enabled: bool) {
        self.diag_shadow_loop3_enabled
            .store(enabled, Ordering::Release);
    }

    /// Lock-free atomic read of whether Loop-3 indirect-VA shadowing is enabled (`#1062`).
    #[inline]
    #[must_use]
    pub fn diag_shadow_loop3_enabled(&self) -> bool {
        self.diag_shadow_loop3_enabled.load(Ordering::Acquire)
    }

    /// Override the opt-in exact-base shadow anchor toggle on this device/command-list state
    /// without mutating process environment variables (`#1064`).
    pub fn set_diag_shadow_anchors_enabled(&self, enabled: bool) {
        self.diag_shadow_anchors_enabled
            .store(enabled, Ordering::Release);
    }

    /// Lock-free atomic read of whether exact-base shadow anchors are enabled (`#1064`).
    #[inline]
    #[must_use]
    pub fn diag_shadow_anchors_enabled(&self) -> bool {
        self.diag_shadow_anchors_enabled.load(Ordering::Acquire)
    }

    /// Override the opt-in ordinary compute root UAV shadow tracking toggle on this
    /// device/command-list state without mutating process environment variables (`#1064`).
    pub fn set_diag_shadow_ordinary_uav_enabled(&self, enabled: bool) {
        self.diag_shadow_ordinary_uav_enabled
            .store(enabled, Ordering::Release);
    }

    /// Lock-free atomic read of whether ordinary compute root UAV shadow tracking is enabled
    /// (`#1064`).
    #[inline]
    #[must_use]
    pub fn diag_shadow_ordinary_uav_enabled(&self) -> bool {
        self.diag_shadow_ordinary_uav_enabled
            .load(Ordering::Acquire)
    }

    /// Override the opt-in BVH shadow-subrange validator toggle on this device/command-list state
    /// without mutating process environment variables.
    pub fn set_diag_validate_enabled(&self, enabled: bool) {
        self.diag_validate_enabled.store(enabled, Ordering::Release);
    }

    /// Single lock-free atomic fast check: `false` when `NYXIA_RT_DIAG_VALIDATE` is disabled.
    #[inline]
    #[must_use]
    pub fn diag_validate_enabled(&self) -> bool {
        self.diag_validate_enabled.load(Ordering::Acquire)
    }

    /// Merge a BVH validation delta into this device state and the process-global accumulator.
    pub fn record_bvh_validation(&self, delta: &super::bvh_validate::BvhValidationSnapshot) {
        if delta.is_empty() {
            return;
        }
        {
            let mut accum = self
                .bvh_validation
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            accum.merge(delta);
        }
        super::bvh_validate::record_global_bvh_validation(delta);
    }

    /// Snapshot the accumulated [`super::bvh_validate::BvhValidationSnapshot`] on this device.
    #[must_use]
    pub fn bvh_validation_snapshot(&self) -> super::bvh_validate::BvhValidationSnapshot {
        *self
            .bvh_validation
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// Merge a 4-stage BVH traversal validation delta into this device state and the
    /// process-global accumulator (`#1067`).
    pub fn record_bvh_traversal_validation(
        &self,
        delta: &super::bvh_validate::BvhTraversalValidateSnapshot,
    ) {
        if delta.is_empty() {
            return;
        }
        {
            let mut accum = self
                .bvh_traversal_validation
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            accum.merge(delta);
        }
        super::bvh_validate::record_global_bvh_traversal_validation(delta);
    }

    /// Snapshot the accumulated [`super::bvh_validate::BvhTraversalValidateSnapshot`] on this
    /// device (`#1067`).
    #[must_use]
    pub fn bvh_traversal_validation_snapshot(
        &self,
    ) -> super::bvh_validate::BvhTraversalValidateSnapshot {
        *self
            .bvh_traversal_validation
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// Replace the active configuration on this device/command-list state without mutating
    /// process environment variables.
    pub fn set_config(&self, cfg: RtControlConfig) {
        let gate_active = cfg.is_gate_active();
        let ts_enabled = cfg.timestamps_enabled;
        let bvh_telem_enabled = cfg.bvh_telemetry_enabled;
        let validate_enabled = cfg.diag_validate_enabled;
        *self.config.write().unwrap_or_else(|p| p.into_inner()) = Arc::new(cfg);
        self.fast_gate_active.store(gate_active, Ordering::Release);
        self.timestamps_enabled.store(ts_enabled, Ordering::Release);
        self.bvh_telemetry_enabled
            .store(bvh_telem_enabled, Ordering::Release);
        self.diag_validate_enabled
            .store(validate_enabled, Ordering::Release);
    }

    /// Snapshot the current [`RtControlConfig`].
    #[must_use]
    pub fn snapshot(&self) -> Arc<RtControlConfig> {
        Arc::clone(&self.config.read().unwrap_or_else(|p| p.into_inner()))
    }

    /// Single relaxed-atomic fast check: `false` when stage is `All` with no allow/deny filters.
    #[inline]
    #[must_use]
    pub fn is_gate_active(&self) -> bool {
        self.fast_gate_active.load(Ordering::Acquire)
    }

    /// Single relaxed-atomic fast check: `false` when RT GPU timestamps are disabled.
    #[inline]
    #[must_use]
    pub fn timestamps_enabled(&self) -> bool {
        self.timestamps_enabled.load(Ordering::Acquire)
    }

    /// Single relaxed-atomic fast check: `false` when software BVH telemetry counters are disabled.
    #[inline]
    #[must_use]
    pub fn bvh_telemetry_enabled(&self) -> bool {
        self.bvh_telemetry_enabled.load(Ordering::Acquire)
    }

    /// Evaluate the RT dispatch gate for a `uses_va_translated_bda` compute dispatch.
    ///
    /// Takes zero locks on the default hot path (`stage == All`, no allow/deny filters), and
    /// increments [`observed_rt_bvh_traversal_dispatches`] whenever an
    /// [`RtPassKind::BvhTraversal`] dispatch is admitted.
    #[inline]
    #[must_use]
    pub fn evaluate_va_compute(
        &self,
        uses_bvh_software_traversal: bool,
        shader_digest: Option<[u8; 32]>,
    ) -> RtGateDecision {
        let decision = if !self.is_gate_active() {
            RtGateDecision::Admit
        } else {
            let cfg = self.config.read().unwrap_or_else(|p| p.into_inner());
            cfg.evaluate_va_compute(uses_bvh_software_traversal, shader_digest)
        };
        if uses_bvh_software_traversal && matches!(decision, RtGateDecision::Admit) {
            record_observed_rt_bvh_traversal_dispatch();
        }
        decision
    }
}
