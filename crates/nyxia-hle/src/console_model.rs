//! Which console model the title is told it runs on.
//!
//! Every model-dependent answer in `nyxia-hle` comes from this module so that all covered calls
//! agree on one model per title session:
//!
//! - `XSystemGetDeviceType`: `7` (`XboxScarlettAnaconda`, Xbox Series X) or `6`
//!   (`XboxScarlettLockhart`, Xbox Series S), from Microsoft's public GDK documentation of
//!   `XSystemDeviceType`.
//! - `XSystemGetAnalyticsInfo`: `form` is `"Xbox Series X"` or `"Xbox Series S"`, from
//!   Microsoft's public GDK documentation of `XSystemGetAnalyticsInfo`.
//! - `GlobalMemoryStatusEx`: `ullTotalPhys` / `ullTotalPageFile` is `16 GiB` or `10 GiB` (from
//!   Microsoft's public Xbox Series X|S hardware specifications), and `ullAvailPhys` /
//!   `ullAvailPageFile` keeps `main`'s 12/16 free ratio (`12 GiB` / `7.5 GiB`, matching
//!   `dwMemoryLoad = 25`), because retail title-usable memory limits are not published.
//! - `XMemGetWorkingSetStatistics`: `total_physical_bytes` is `16 GiB` or `10 GiB`.
//!
//! Processor counts, caches, and affinity masks stay 8 cores / 16 logical processors for both
//! models because both consoles ship with 8 Zen 2 cores (16 SMT threads) and per-model usable
//! core reservations are not published.
//!
//! One registry value tells the model too: Series S has it, Series X does not. Its name and its
//! number have no public source: they were read from a program and are included by the owner's
//! decision. `guest_registry` answers it from here, whatever a registry file says.
//!
//! The default is [`ConsoleModel::SeriesX`], matching prior fixed answers byte for byte.
//! `NYXIA_CONSOLE_MODEL` overrides the configured setting for test runs.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::gdk::{XSYSTEM_DEVICE_TYPE_XBOX_SERIES_S, XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X};
use crate::kernel::KernelContext;

/// Environment variable overriding the saved console model setting for test runs.
pub const CONSOLE_MODEL_ENV: &str = "NYXIA_CONSOLE_MODEL";

/// The console model the title is told it runs on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ConsoleModel {
    /// Xbox Series X (default — matches prior fixed answers byte for byte).
    #[default]
    SeriesX = 0,
    /// Xbox Series S.
    SeriesS = 1,
}

/// Physical memory totals and available share reported for a [`ConsoleModel`], in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryAnswer {
    /// Total physical memory in bytes (`16 GiB` for Series X, `10 GiB` for Series S).
    pub total: u64,
    /// Available physical memory in bytes (`12 GiB` for Series X, `7.5 GiB` for Series S).
    pub available: u64,
}

/// Privacy-safe summary of the console model reported for a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConsoleModelReport {
    /// Effective console model reported to the title.
    pub model: ConsoleModel,
    /// Whether [`CONSOLE_MODEL_ENV`] overrode the configured setting.
    pub env_override: bool,
    /// Reported total physical memory in MiB (`16384` or `10240`).
    pub memory_total_mib: u64,
    /// Reported available physical memory in MiB (`12288` or `7680`).
    pub memory_available_mib: u64,
}

impl Default for ConsoleModelReport {
    fn default() -> Self {
        Self::from_model(ConsoleModel::SeriesX, false)
    }
}

impl ConsoleModelReport {
    /// Construct a report snapshot for `model` and `env_override`.
    #[must_use]
    pub const fn from_model(model: ConsoleModel, env_override: bool) -> Self {
        let memory = model.memory();
        Self {
            model,
            env_override,
            memory_total_mib: memory.total >> 20,
            memory_available_mib: memory.available >> 20,
        }
    }
}

/// A model-dependent answer the title has asked for, to be named once in the log per session.
#[derive(Clone, Copy)]
pub(crate) enum Source {
    DeviceType = 1,
    AnalyticsInfo = 2,
    MemoryStatus = 4,
    WorkingSet = 8,
}

impl ConsoleModel {
    /// All supported console models in display order.
    pub const ALL: [Self; 2] = [Self::SeriesX, Self::SeriesS];

    /// Encode this model as a compact `u8` for atomic storage.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decode a compact `u8` back into a [`ConsoleModel`], falling back to [`Self::SeriesX`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::SeriesS,
            _ => Self::SeriesX,
        }
    }

    /// Short human-readable console name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SeriesX => "Xbox Series X",
            Self::SeriesS => "Xbox Series S",
        }
    }

    /// Stable `snake_case` identifier for logs and summaries.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::SeriesX => "series_x",
            Self::SeriesS => "series_s",
        }
    }

    /// Parse a setting string from config or [`CONSOLE_MODEL_ENV`].
    ///
    /// Accepts `x` / `s`, `series_x` / `series_s`, `series-x` / `series-s`, and
    /// `SeriesX` / `SeriesS` (ASCII case-insensitive, surrounding whitespace ignored).
    #[must_use]
    pub fn parse_setting(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("x")
            || trimmed.eq_ignore_ascii_case("seriesx")
            || trimmed.eq_ignore_ascii_case("series_x")
            || trimmed.eq_ignore_ascii_case("series-x")
        {
            Some(Self::SeriesX)
        } else if trimmed.eq_ignore_ascii_case("s")
            || trimmed.eq_ignore_ascii_case("seriess")
            || trimmed.eq_ignore_ascii_case("series_s")
            || trimmed.eq_ignore_ascii_case("series-s")
        {
            Some(Self::SeriesS)
        } else {
            None
        }
    }

    /// `XSystemDeviceType` value for this model.
    #[must_use]
    pub const fn device_type(self) -> u32 {
        match self {
            Self::SeriesX => XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X,
            Self::SeriesS => XSYSTEM_DEVICE_TYPE_XBOX_SERIES_S,
        }
    }

    /// `XSystemAnalyticsInfo::form` ASCII bytes for this model (without trailing NUL).
    #[must_use]
    pub const fn form(self) -> &'static [u8] {
        match self {
            Self::SeriesX => b"Xbox Series X",
            Self::SeriesS => b"Xbox Series S",
        }
    }

    /// The registry value that tells this model, as a line of a registry file. See the note on
    /// its source at the top of this module.
    pub(crate) const SERIES_S_REGISTRY_LINE: &'static str =
        r"HKLM\Software\Microsoft\Windows NT\CurrentVersion\OEM|ConsoleMode|REG_DWORD|0x60";

    /// Physical memory totals and available share reported for this model.
    #[must_use]
    pub const fn memory(self) -> MemoryAnswer {
        const GIB: u64 = 1 << 30;
        let total = match self {
            Self::SeriesX => 16 * GIB,
            Self::SeriesS => 10 * GIB,
        };
        // Keeps the existing 75% free ratio (12/16, matching `dw_memory_load = 25`).
        MemoryAnswer {
            total,
            available: total / 16 * 12,
        }
    }
}

/// Process-wide configured model used for newly created sessions and detached calls when
/// [`CONSOLE_MODEL_ENV`] is unset.
///
/// Written with `Ordering::Release` and read with `Ordering::Acquire` so configuration applied
/// before launching a session thread is visible across weakly ordered architectures (ARM64).
static CONFIGURED_MODEL: AtomicU8 = AtomicU8::new(ConsoleModel::SeriesX as u8);

fn parse_env_value(raw: Option<&str>) -> (Option<ConsoleModel>, bool) {
    let Some(text) = raw else {
        return (None, false);
    };
    if text.trim().is_empty() {
        return (None, false);
    }
    match ConsoleModel::parse_setting(text) {
        Some(model) => (Some(model), false),
        None => (None, true),
    }
}

/// Process-wide [`CONSOLE_MODEL_ENV`] override, parsed once on first read.
///
/// Returns `None` when the variable is unset, empty, or unrecognized (logging one warning on
/// stderr when a non-empty value is unrecognized).
#[must_use]
pub fn env_override() -> Option<ConsoleModel> {
    static OVERRIDE: OnceLock<Option<ConsoleModel>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let raw = std::env::var(CONSOLE_MODEL_ENV).ok();
        let (parsed, unknown) = parse_env_value(raw.as_deref());
        if unknown {
            eprintln!("[nyxia-console] warning: unknown {CONSOLE_MODEL_ENV} value; ignoring");
        }
        parsed
    })
}

/// Resolve the effective console model from a configured value and an optional env override.
#[must_use]
pub const fn resolve_console_model(
    configured: ConsoleModel,
    env: Option<ConsoleModel>,
) -> ConsoleModel {
    match env {
        Some(overridden) => overridden,
        None => configured,
    }
}

/// Set the process-wide configured console model for subsequent title starts.
///
/// Running sessions keep the model snapshotted on their own [`KernelContext`].
pub fn set_configured_console_model(model: ConsoleModel) {
    CONFIGURED_MODEL.store(model.as_u8(), Ordering::Release);
}

/// Return the currently configured process-wide console model (ignoring [`CONSOLE_MODEL_ENV`]).
#[must_use]
pub fn configured_console_model() -> ConsoleModel {
    ConsoleModel::from_u8(CONFIGURED_MODEL.load(Ordering::Acquire))
}

/// Effective console model for new sessions and detached calls (`NYXIA_CONSOLE_MODEL` > config).
#[must_use]
pub fn effective_console_model() -> ConsoleModel {
    resolve_console_model(configured_console_model(), env_override())
}

/// Resolve a [`ConsoleModelReport`] for `configured` with [`CONSOLE_MODEL_ENV`] precedence.
#[must_use]
pub fn resolve_report(configured: ConsoleModel) -> ConsoleModelReport {
    let env = env_override();
    ConsoleModelReport::from_model(resolve_console_model(configured, env), env.is_some())
}

/// Console model active on the calling thread: the active [`KernelContext`]'s snapshotted model
/// when inside a guest session, or [`effective_console_model`] for detached calls.
#[must_use]
pub fn active_console_model() -> ConsoleModel {
    if let Some(ctx) = KernelContext::current() {
        return ctx.console_model();
    }
    effective_console_model()
}

/// Memory answers for the calling thread's active console model.
#[must_use]
pub(crate) fn memory_answer() -> MemoryAnswer {
    active_console_model().memory()
}

/// Format a one-line summary for `model`.
#[must_use]
pub fn describe_model(model: ConsoleModel) -> String {
    let memory = model.memory();
    format!(
        "model={:?} memory_total_mib={} memory_free_mib={}",
        model,
        memory.total >> 20,
        memory.available >> 20
    )
}

/// Snapshot of the active console model for run summaries.
#[must_use]
pub fn report() -> ConsoleModelReport {
    ConsoleModelReport::from_model(active_console_model(), env_override().is_some())
}

/// Log once per session (or once per process for detached calls) that the title queried `source`.
pub(crate) fn asked(source: Source) {
    let bit = source as u8;
    let (model, first_time) = if let Some(ctx) = KernelContext::current() {
        (ctx.console_model(), ctx.mark_console_model_asked(bit))
    } else {
        static DETACHED_ASKED: AtomicU8 = AtomicU8::new(0);
        // Relaxed RMW on an independent monotonic dedup bitmask: atomic uniqueness of the
        // 0 -> 1 transition does not synchronize any other memory.
        let first = DETACHED_ASKED.fetch_or(bit, Ordering::Relaxed) & bit == 0;
        (effective_console_model(), first)
    };
    if first_time {
        let what = match source {
            Source::DeviceType => "XSystemGetDeviceType",
            Source::AnalyticsInfo => "XSystemGetAnalyticsInfo",
            Source::MemoryStatus => "GlobalMemoryStatusEx",
            Source::WorkingSet => "XMemGetWorkingSetStatistics",
        };
        eprintln!("[nyxia-console] {} asked: {what}", describe_model(model));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_series_x_and_answers_match_prior_fixed_values() {
        let default = ConsoleModel::default();
        assert_eq!(default, ConsoleModel::SeriesX);
        assert_eq!(default.device_type(), 7);
        assert_eq!(default.form(), b"Xbox Series X");
        assert_eq!(
            default.memory(),
            MemoryAnswer {
                total: 16 * 1024 * 1024 * 1024,
                available: 12 * 1024 * 1024 * 1024,
            }
        );
    }

    #[test]
    fn series_s_answers_change_all_covered_fields_together() {
        let s = ConsoleModel::SeriesS;
        assert_eq!(s.device_type(), 6);
        assert_eq!(s.form(), b"Xbox Series S");
        assert_eq!(
            s.memory(),
            MemoryAnswer {
                total: 10 * 1024 * 1024 * 1024,
                available: 7_680 * 1024 * 1024,
            }
        );
        let report = ConsoleModelReport::from_model(s, true);
        assert_eq!(report.model, ConsoleModel::SeriesS);
        assert!(report.env_override);
        assert_eq!(report.memory_total_mib, 10_240);
        assert_eq!(report.memory_available_mib, 7_680);
    }

    #[test]
    fn parse_setting_and_env_precedence() {
        for raw in ["x", "X", "SeriesX", "series_x", "series-x", "  SeriesX  "] {
            assert_eq!(
                ConsoleModel::parse_setting(raw),
                Some(ConsoleModel::SeriesX)
            );
        }
        for raw in ["s", "S", "SeriesS", "series_s", "series-s", " s "] {
            assert_eq!(
                ConsoleModel::parse_setting(raw),
                Some(ConsoleModel::SeriesS)
            );
        }
        for bad in [
            "", "   ", "xbox", "series_z", "lockhart", "anaconda", "6", "7",
        ] {
            assert_eq!(ConsoleModel::parse_setting(bad), None);
        }

        assert_eq!(parse_env_value(None), (None, false));
        assert_eq!(parse_env_value(Some("")), (None, false));
        assert_eq!(parse_env_value(Some("   ")), (None, false));
        assert_eq!(
            parse_env_value(Some("s")),
            (Some(ConsoleModel::SeriesS), false)
        );
        assert_eq!(
            parse_env_value(Some("X")),
            (Some(ConsoleModel::SeriesX), false)
        );
        assert_eq!(parse_env_value(Some("invalid")), (None, true));

        // Env override takes precedence in either direction.
        assert_eq!(
            resolve_console_model(ConsoleModel::SeriesX, Some(ConsoleModel::SeriesS)),
            ConsoleModel::SeriesS
        );
        assert_eq!(
            resolve_console_model(ConsoleModel::SeriesS, Some(ConsoleModel::SeriesX)),
            ConsoleModel::SeriesX
        );
        assert_eq!(
            resolve_console_model(ConsoleModel::SeriesS, None),
            ConsoleModel::SeriesS
        );
        assert_eq!(
            resolve_console_model(ConsoleModel::SeriesX, None),
            ConsoleModel::SeriesX
        );
    }

    #[test]
    fn u8_round_trip_falls_back_to_series_x() {
        assert_eq!(
            ConsoleModel::from_u8(ConsoleModel::SeriesX.as_u8()),
            ConsoleModel::SeriesX
        );
        assert_eq!(
            ConsoleModel::from_u8(ConsoleModel::SeriesS.as_u8()),
            ConsoleModel::SeriesS
        );
        assert_eq!(ConsoleModel::from_u8(99), ConsoleModel::SeriesX);
    }
}
