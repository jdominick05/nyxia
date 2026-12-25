//! SPIR-V word-budget and eager pipeline/translation environment configuration.

use std::sync::OnceLock;

/// Default maximum SPIR-V module size (in 32-bit words, i.e. 4 MiB) accepted for host pipeline
/// creation before failing closed with `E_FAIL`.
pub const DEFAULT_MAX_HOST_SPIRV_WORDS: usize = 1_000_000;

/// Parse the optional `NYXIA_MAX_SPIRV_WORDS` setting.
///
/// Whitespace is trimmed before parsing as `usize`. A value of `0` disables the budget (unlimited);
/// `None` or any parse error falls back to [`DEFAULT_MAX_HOST_SPIRV_WORDS`].
#[must_use]
pub fn parse_max_host_spirv_words(raw: Option<&str>) -> usize {
    let Some(text) = raw else {
        return DEFAULT_MAX_HOST_SPIRV_WORDS;
    };
    text.trim()
        .parse::<usize>()
        .unwrap_or(DEFAULT_MAX_HOST_SPIRV_WORDS)
}

/// Cached process-wide host SPIR-V word-count budget read from `NYXIA_MAX_SPIRV_WORDS`.
#[must_use]
pub fn max_host_spirv_words() -> usize {
    static MAX_WORDS: OnceLock<usize> = OnceLock::new();
    *MAX_WORDS.get_or_init(|| {
        let raw = std::env::var("NYXIA_MAX_SPIRV_WORDS").ok();
        parse_max_host_spirv_words(raw.as_deref())
    })
}

/// Parse the optional `NYXIA_EAGER_PIPELINES` diagnostic override.
///
/// Only an explicit truthy value (`1`, `true`, `yes`, `on`, case-insensitive, whitespace trimmed)
/// enables eager host pipeline creation inside `Create*PipelineState`; unset or anything else keeps
/// the default deferred (demand materialization at first bind/draw) behavior.
#[must_use]
pub fn parse_eager_pipelines(raw: Option<&str>) -> bool {
    raw.is_some_and(|text| {
        matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Parse the optional `NYXIA_EAGER_TRANSLATION` diagnostic override (same explicit-truthy rule as
/// [`parse_eager_pipelines`]).
///
/// Only an explicit truthy value restores create-time SPIR-V translation inside
/// `CreateComputePipelineState` on Xbox-origin devices; unset or anything else keeps the default
/// deferred translation at first bind or prewarm. Windows-origin devices always translate at
/// create.
#[must_use]
pub fn parse_eager_translation(raw: Option<&str>) -> bool {
    parse_eager_pipelines(raw)
}

/// Read `NYXIA_EAGER_TRANSLATION` (default `false`).
#[must_use]
pub(in crate::device) fn eager_translation_from_env() -> bool {
    parse_eager_translation(std::env::var("NYXIA_EAGER_TRANSLATION").ok().as_deref())
}

/// Read `NYXIA_EAGER_PIPELINES` (default `false`: deferred graphics `VkPipeline` creation).
///
/// Read once per device so tests and probes can flip
/// [`DeviceState::eager_pipelines`](super::super::DeviceState) after creation.
#[must_use]
pub(in crate::device) fn eager_pipelines_from_env() -> bool {
    parse_eager_pipelines(std::env::var("NYXIA_EAGER_PIPELINES").ok().as_deref())
}

/// Returns `true` when `limit` is non-zero and `word_len` exceeds `limit`.
#[inline]
#[must_use]
pub(crate) const fn exceeds_host_spirv_word_budget(word_len: usize, limit: usize) -> bool {
    limit > 0 && word_len > limit
}
