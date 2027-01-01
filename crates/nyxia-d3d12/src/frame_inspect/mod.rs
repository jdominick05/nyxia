//! Opt-in Native GPU Frame & Intermediate-Target Inspector (`#728`).
//!
//! Captures a single complete frame between present boundaries (`Present N-1` -> `Present N`)
//! when enabled by environment variables, producing:
//! - `<out_dir>/frame_inspect.json`: per-pass timeline, bound RTV/DSV/PSO/viewport/scissor/OM
//!   metadata, two-tier skipped-workload attribution (global 6-counter deltas + local per-pass
//!   skip events), explicit replay-op producer/consumer graph v1, and end-of-frame pixel stats.
//! - Selective full-resolution PNG exports (prioritizing presented target, depth targets, largest
//!   HDR scene-color targets, and largest G-buffer color targets) strictly bounded by
//!   `NYXIA_FRAME_INSPECT_MAX_BYTES`.
//!
//! Design invariants:
//! - Zero external crate dependencies (hand-emitted JSON + stored-DEFLATE PNG writer).
//! - Zero `.spvcache` invalidation (touches no `TRANSLATOR_FILES` or `Cargo.toml`/`Cargo.lock`).
//! - Zero hot-path overhead when `Off` or `Done`: one relaxed `AtomicU8` load.
//! - Privacy-safe stderr logging: emits basename-only or scalar fields, never full host paths.

mod boundary;
mod config;
mod decode;
mod descriptors;
mod finalize;
mod graph;
mod harvest;
mod indirect;
mod png;
mod registry;
mod state;

#[cfg(test)]
mod tests;

pub use config::{DEFAULT_MAX_BYTES, DEFAULT_PNG_TARGETS};
pub use state::{init_frame_inspector, is_capturing, is_enabled};

pub(crate) use boundary::{
    BoundaryInjector, PendingBoundaryGuard, begin_boundary_injection, discard_boundary_groups,
    has_watched_textures,
};
#[allow(unused_imports)]
pub(crate) use config::{
    FrameInspectConfig, MAX_BUFFER_READ_BYTES, MAX_BUFFER_SAMPLES, MAX_INDIRECT_ARG_CAPTURES,
    MAX_INDIRECT_TUPLES_PER_CAPTURE, MAX_WATCH_DESC_SLOTS, MAX_WATCH_PSOS, MAX_WATCH_TEX_IDS,
    parse_frame_inspect_config, parse_watch_desc_slots, parse_watch_psos, parse_watch_tex_ids,
};
pub(crate) use descriptors::{HeapLookup, collect_bound_table_buffers, collect_bound_uav_views};
#[allow(unused_imports)]
pub(crate) use finalize::decode_buffer_words;
pub(crate) use graph::{
    MAX_SKIP_BOUND_ROOT_BUFFERS, MAX_SKIP_MUTATING_ROOT_PARAMS, MAX_SKIP_UNCLAMPED_ROOT_PARAMS,
    SkipBoundRootBuffer, SkipUnclampedRootParam,
};
pub(crate) use harvest::{LocalSkipEvent, harvest_submitted_command_list_with_boundary};
#[allow(unused_imports)]
pub(crate) use indirect::{
    IndirectArgCaptureReport, IndirectCaptureSource, IndirectDrawKind, IndirectTuplePlan,
    LocalIndirectCapture, decode_indirect_tuples, plan_indirect_tuples,
};
pub(crate) use registry::{
    PsoInspectMeta, alias_graphics_pso_variant_if_enabled, lookup_compute_pso_ordinal,
    lookup_graphics_pso_ordinal, record_compute_pso_digest_if_enabled, register_buffer_if_enabled,
    register_compute_pso_if_enabled, register_graphics_pso_if_enabled,
    register_shader_view_if_enabled, register_texture_if_enabled, register_texture_view_if_enabled,
};
#[allow(unused_imports)]
pub(crate) use state::{compute_skip_counter_deltas, consume_trigger_file};
pub(crate) use state::{notify_frame_presented, should_record_indirect_capture};
#[cfg(test)]
pub(crate) use state::{with_capturing_phase_for_test, with_non_capturing_phase_for_test};

// Internal re-exports consumed by `boundary.rs` and `tests.rs` via `super::`.
use harvest::ActiveCapture;
use registry::{TextureViewMeta, host_key, registries};
use state::{ACTIVE_CAPTURE, inspect_config};

#[cfg(test)]
use config::{MAX_COMPUTE_BINDING_IDS, MAX_METADATA_REGISTRY_ENTRIES};
#[cfg(test)]
use finalize::finalize_capture;
#[cfg(test)]
use graph::MAX_SKIP_BOUND_UAVS;
#[cfg(test)]
use harvest::{
    harvest_into_capture, harvest_into_capture_impl, harvest_into_capture_with_indirect,
};
#[cfg(test)]
use registry::{TextureViewKind, insert_texture_entry, insert_texture_entry_with_cap};
#[cfg(test)]
use state::{InspectStateMachine, MachineAction};
