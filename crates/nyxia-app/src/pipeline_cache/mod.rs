//! Persistent Vulkan `VkPipelineCache` loading, atomic saving, and teardown guard helper.

mod checkpoint;
mod disk;
mod load;
mod saver;
mod shader_cache;
mod usage_journal;

pub(crate) use self::checkpoint::CheckpointSummary;
pub(crate) use self::disk::{
    DiskCacheSnapshot, clear_disk_caches, format_bytes_human, inspect_disk_caches,
};
#[cfg(windows)]
pub(crate) use self::load::current_exe_amd_pipeline_cache_warning;
#[cfg(test)]
pub(crate) use self::load::load_pipeline_cache_bytes;
#[allow(unused_imports)]
pub(crate) use self::load::{
    MAX_PIPELINE_CACHE_BYTES, PIPELINE_CACHE_ENV, default_gui_pipeline_cache_path,
    save_pipeline_cache_atomic,
};
pub(crate) use self::load::{
    PipelineCacheLoadOutcome, format_pipeline_cache_init_diagnostic,
    format_pipeline_cache_zero_hit_warning, load_pipeline_cache_bytes_with_outcome,
    pipeline_cache_init_status_str, pipeline_cache_reject_reason_str,
};
#[allow(unused_imports)]
pub(crate) use self::saver::{
    MAX_PORTABLE_PIPELINE_CACHE_SAVE_BYTES, PIPELINE_CACHE_ALLOW_OVER_4GIB_ENV,
    parse_allow_over_4gib_override,
};
pub(crate) use self::saver::{PipelineCacheInitInfo, PipelineCacheSaver};
#[allow(unused_imports)]
pub(crate) use self::shader_cache::{
    SHADER_CACHE_CHECKPOINT_INTERVAL, format_shader_cache_checkpoint_diagnostic,
    format_shader_cache_save_diagnostic,
};
pub(crate) use self::shader_cache::{
    ShaderCacheSaver, format_shader_cache_load_diagnostic, resolve_gui_cache_paths,
    resolve_shader_cache_path,
};
#[allow(unused_imports)]
pub(crate) use self::usage_journal::{
    USAGE_JOURNAL_CHECKPOINT_INTERVAL, checkpoint_usage_journal, resolve_usage_journal_path_with,
};
pub(crate) use self::usage_journal::{
    UsageJournalSaver, format_usage_journal_load_diagnostic, load_usage_journal,
    resolve_usage_journal_path,
};
