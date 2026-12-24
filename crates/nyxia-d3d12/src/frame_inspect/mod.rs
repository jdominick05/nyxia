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
mod decode;
mod graph;
mod png;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use gantry_host_api::command::{BufferCopy, BufferRange, CommandListKind, Offset3, SubmitDesc};
use gantry_host_api::descriptor::{Descriptor, DescriptorRange};
use gantry_host_api::resource::{BufferDesc, BufferUsage, Format, MemoryClass, ResourceState};
use gantry_host_api::{
    BufferId, ComputePipelineId, DescriptorHeapId, GraphicsPipelineId, HostGpu, TextureId,
    TextureViewId,
};

use crate::cmdlist::ReplayOp;
use crate::dxgi::{FrameSink, StagingReadback, compute_readback_layout};
use crate::heap::{CpuDescriptorSlot, HeapEntry};
use crate::resource::{ResourceHandle, ResourceInner};
use crate::trace::{GpuExecutionMilestonesSnapshot, opaque_texture_id};
use crate::types::{D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL};

use decode::{
    DecodedStats, FormatClass, IntegerStats, convert_raw_to_export_rgba8, decode_region_stats,
    format_token, inspect_format_spec, merge_depth_stats, merge_integer_stats,
    sample_patch_regions,
};
use graph::{
    BufferSampleReport, CapturedSkipEvent, DescriptorSlotSampleReport, FrameInspectReport,
    MAX_PASS_PSO_DRAWS, MAX_SKIP_BOUND_UAVS, PassPsoDrawSummary, PassRecord, PatchSampleReport,
    ScissorSummary, SkipCounterDeltas, TargetRef, TargetReport, ViewportSummary,
    build_producer_consumer_graph, serialize_report_json,
};

pub(crate) use boundary::{
    BoundaryInjector, PendingBoundaryGuard, begin_boundary_injection, has_watched_textures,
};
use boundary::{BoundaryState, finalize_boundary_samples};
use png::{encode_rgba_png, estimate_rgba_png_bytes};

/// Default hard memory ceiling across staging buffers and encoded PNG bytes (64 MiB).
pub const DEFAULT_MAX_BYTES: u64 = 64 * 1024 * 1024;

/// Default maximum selective full-resolution PNG exports per captured frame.
pub const DEFAULT_PNG_TARGETS: usize = 8;

/// Maximum number of timeline pass/action records captured before setting `truncated = true`.
const MAX_CAPTURED_PASSES: usize = 4096;

/// Maximum number of inspector-local skip events captured before setting `truncated = true`.
const MAX_CAPTURED_SKIP_EVENTS: usize = 4096;

/// Maximum distinct texture IDs accepted by `NYXIA_FRAME_INSPECT_WATCH_TEX_IDS`.
pub(crate) const MAX_WATCH_TEX_IDS: usize = 16;

/// Maximum distinct `param:slot` pairs accepted by `NYXIA_FRAME_INSPECT_WATCH_DESC_SLOTS`.
pub(crate) const MAX_WATCH_DESC_SLOTS: usize = 16;

/// Maximum distinct PSO ordinals accepted by `NYXIA_FRAME_INSPECT_WATCH_PSOS`.
pub(crate) const MAX_WATCH_PSOS: usize = 32;

/// Maximum descriptor-slot snapshot records retained per captured frame.
const MAX_DESCRIPTOR_SLOT_SAMPLES: usize = 4096;

/// Maximum unique watched `BufferView` readbacks performed per captured frame.
pub(crate) const MAX_BUFFER_SAMPLES: usize = 64;

/// Maximum bytes copied from any single watched buffer view (rounded down to 4 bytes).
pub(crate) const MAX_BUFFER_READ_BYTES: u64 = 64;

/// Maximum 32-bit words decoded per buffer readback sample (`MAX_BUFFER_READ_BYTES / 4`).
const MAX_BUFFER_READ_WORDS: usize = 16;

/// Maximum number of distinct textures strongly retained during one captured frame.
const MAX_RETAINED_TEXTURES: usize = 512;

/// Maximum distinct texture IDs recorded in each of `reads` / `writes` for one compute pass.
const MAX_COMPUTE_BINDING_IDS: usize = 64;

/// Maximum descriptor slots inspected in any single descriptor-table range.
const MAX_SCANNED_SLOTS_PER_RANGE: usize = 4096;

/// Maximum descriptor slots inspected for one compute binding resolution (all tables combined).
const MAX_SCANNED_SLOTS_PER_RESOLUTION: usize = 16_384;

/// Maximum entries retained in each weak metadata registry while `Armed` or `Capturing`.
const MAX_METADATA_REGISTRY_ENTRIES: usize = 131_072;

const PHASE_OFF: u8 = 0;
const PHASE_ARMED: u8 = 1;
const PHASE_CAPTURING: u8 = 2;
const PHASE_DONE: u8 = 3;
const PHASE_UNINIT: u8 = 4;

static PHASE: AtomicU8 = AtomicU8::new(PHASE_UNINIT);
static CONFIG: OnceLock<Option<FrameInspectConfig>> = OnceLock::new();
static INSPECT_OP_LOCK: Mutex<()> = Mutex::new(());
static STATE: Mutex<InspectStateMachine> = Mutex::new(InspectStateMachine::new());
static ACTIVE_CAPTURE: Mutex<Option<ActiveCapture>> = Mutex::new(None);
static REGISTRIES: OnceLock<MetadataRegistries> = OnceLock::new();

/// Parsed environment configuration controlling opt-in native frame inspection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FrameInspectConfig {
    pub(crate) out_dir: String,
    pub(crate) trigger_file: Option<String>,
    pub(crate) trigger_frame: Option<u64>,
    pub(crate) max_bytes: u64,
    pub(crate) png_targets: usize,
    pub(crate) exit_after_capture: bool,
    /// Opaque texture IDs (as emitted in `targets[].tex_id`) whose render-target patches are
    /// sampled immediately before and after every graphics pass that writes them. Empty
    /// (the default) disables pass-boundary sampling entirely.
    pub(crate) watch_tex_ids: Vec<u64>,
    /// `(root_param, table_slot)` pairs snapshotted at consumption time on watched passes/PSOs.
    pub(crate) watch_desc_slots: Vec<(u32, u32)>,
    /// PSO ordinals whose draws/dispatches trigger watched descriptor-slot snapshotting.
    pub(crate) watch_psos: Vec<u64>,
}

/// Parse `NYXIA_FRAME_INSPECT_WATCH_TEX_IDS`: a comma-separated list of opaque texture IDs.
///
/// Whitespace around tokens is ignored; empty and non-numeric tokens are skipped; duplicates are
/// removed (first occurrence wins) and the list is capped at [`MAX_WATCH_TEX_IDS`].
#[must_use]
pub(crate) fn parse_watch_tex_ids(raw: &str) -> Vec<u64> {
    let mut ids: Vec<u64> = Vec::new();
    for token in raw.split(',') {
        let Ok(id) = token.trim().parse::<u64>() else {
            continue;
        };
        if ids.contains(&id) {
            continue;
        }
        if ids.len() >= MAX_WATCH_TEX_IDS {
            break;
        }
        ids.push(id);
    }
    ids
}

/// Parse `NYXIA_FRAME_INSPECT_WATCH_DESC_SLOTS`: a comma-separated list of `param:slot` pairs.
///
/// Whitespace around tokens and around `:` is ignored; malformed tokens are skipped; duplicates
/// are removed (first occurrence wins) and the list is capped at [`MAX_WATCH_DESC_SLOTS`].
#[must_use]
pub(crate) fn parse_watch_desc_slots(raw: &str) -> Vec<(u32, u32)> {
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for token in raw.split(',') {
        let Some((p_raw, s_raw)) = token.trim().split_once(':') else {
            continue;
        };
        let (Ok(param), Ok(slot)) = (p_raw.trim().parse::<u32>(), s_raw.trim().parse::<u32>())
        else {
            continue;
        };
        let pair = (param, slot);
        if pairs.contains(&pair) {
            continue;
        }
        if pairs.len() >= MAX_WATCH_DESC_SLOTS {
            break;
        }
        pairs.push(pair);
    }
    pairs
}

/// Parse `NYXIA_FRAME_INSPECT_WATCH_PSOS`: a comma-separated list of `u32`/`u64` PSO ordinals.
///
/// Whitespace around tokens is ignored; empty and non-numeric tokens are skipped; duplicates are
/// removed (first occurrence wins) and the list is capped at [`MAX_WATCH_PSOS`].
#[must_use]
pub(crate) fn parse_watch_psos(raw: &str) -> Vec<u64> {
    let mut ordinals: Vec<u64> = Vec::new();
    for token in raw.split(',') {
        let Ok(ord) = token.trim().parse::<u64>() else {
            continue;
        };
        if ordinals.contains(&ord) {
            continue;
        }
        if ordinals.len() >= MAX_WATCH_PSOS {
            break;
        }
        ordinals.push(ord);
    }
    ordinals
}

/// Parse frame-inspector configuration from an environment lookup closure.
///
/// Requires `NYXIA_FRAME_INSPECT_OUT` and at least one trigger
/// (`NYXIA_FRAME_INSPECT_TRIGGER_FILE` or `NYXIA_FRAME_INSPECT_FRAME`).
pub(crate) fn parse_frame_inspect_config(
    get_env: impl Fn(&str) -> Option<String>,
) -> Option<FrameInspectConfig> {
    let out_dir = get_env("NYXIA_FRAME_INSPECT_OUT")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty() && !v.contains('\0'))?;
    let trigger_file = get_env("NYXIA_FRAME_INSPECT_TRIGGER_FILE")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty() && !v.contains('\0'));
    let trigger_frame =
        get_env("NYXIA_FRAME_INSPECT_FRAME").and_then(|v| v.trim().parse::<u64>().ok());

    if trigger_file.is_none() && trigger_frame.is_none() {
        return None;
    }

    let max_bytes = get_env("NYXIA_FRAME_INSPECT_MAX_BYTES")
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_MAX_BYTES);
    let png_targets = get_env("NYXIA_FRAME_INSPECT_PNG_TARGETS")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_PNG_TARGETS);
    let exit_after_capture = get_env("NYXIA_FRAME_INSPECT_EXIT_AFTER_CAPTURE").is_some_and(|v| {
        let trimmed = v.trim();
        trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
    });
    let watch_tex_ids = get_env("NYXIA_FRAME_INSPECT_WATCH_TEX_IDS")
        .map(|v| parse_watch_tex_ids(&v))
        .unwrap_or_default();
    let watch_desc_slots = get_env("NYXIA_FRAME_INSPECT_WATCH_DESC_SLOTS")
        .map(|v| parse_watch_desc_slots(&v))
        .unwrap_or_default();
    let watch_psos = get_env("NYXIA_FRAME_INSPECT_WATCH_PSOS")
        .map(|v| parse_watch_psos(&v))
        .unwrap_or_default();

    Some(FrameInspectConfig {
        out_dir,
        trigger_file,
        trigger_frame,
        max_bytes,
        png_targets,
        exit_after_capture,
        watch_tex_ids,
        watch_desc_slots,
        watch_psos,
    })
}

/// Pure single-frame inspector state machine (`Armed -> Capturing -> Done`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MachinePhase {
    Armed,
    Capturing { start_frame: u64 },
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MachineAction {
    None,
    Start { frame_index: u64 },
    Finish { start_frame: u64, end_frame: u64 },
}

#[derive(Clone, Copy, Debug)]
struct InspectStateMachine {
    phase: MachinePhase,
}

impl InspectStateMachine {
    const fn new() -> Self {
        Self {
            phase: MachinePhase::Armed,
        }
    }

    fn step(
        &mut self,
        frame_index: u64,
        config: &FrameInspectConfig,
        poll_trigger_file: impl FnOnce() -> bool,
    ) -> MachineAction {
        match self.phase {
            MachinePhase::Armed => {
                let frame_ready = config
                    .trigger_frame
                    .is_some_and(|target| frame_index >= target);
                let file_ready =
                    !frame_ready && config.trigger_file.is_some() && poll_trigger_file();
                if frame_ready || file_ready {
                    let start_frame = frame_index.saturating_add(1);
                    self.phase = MachinePhase::Capturing { start_frame };
                    MachineAction::Start { frame_index }
                } else {
                    MachineAction::None
                }
            }
            MachinePhase::Capturing { start_frame } => {
                self.phase = MachinePhase::Done;
                MachineAction::Finish {
                    start_frame,
                    end_frame: frame_index,
                }
            }
            MachinePhase::Done => MachineAction::None,
        }
    }
}

/// Poll a sentinel trigger file safely: require a regular non-symlink file via
/// `symlink_metadata`, and gate activation strictly on `remove_file` succeeding.
pub(crate) fn consume_trigger_file(path: &str) -> bool {
    let p = Path::new(path);
    let Ok(meta) = std::fs::symlink_metadata(p) else {
        return false;
    };
    if !meta.file_type().is_file() {
        return false;
    }
    std::fs::remove_file(p).is_ok()
}

fn inspect_config() -> Option<&'static FrameInspectConfig> {
    CONFIG
        .get_or_init(|| {
            let cfg = parse_frame_inspect_config(|key| std::env::var(key).ok());
            let initial_phase = if cfg.is_some() {
                PHASE_ARMED
            } else {
                PHASE_OFF
            };
            PHASE.store(initial_phase, Ordering::Release);
            if let Some(ref c) = cfg {
                emit_inspect_line(&format!(
                    "[nyxia-d3d12] frame_inspect action=init trigger_frame={:?} trigger_file={} max_bytes={} png_targets={} exit_after_capture={} watch_tex_ids={} watch_desc_slots={} watch_psos={}",
                    c.trigger_frame,
                    c.trigger_file.is_some(),
                    c.max_bytes,
                    c.png_targets,
                    c.exit_after_capture,
                    c.watch_tex_ids.len(),
                    c.watch_desc_slots.len(),
                    c.watch_psos.len()
                ));
            }
            cfg
        })
        .as_ref()
}

/// Return `true` if frame inspection is currently `Armed` or `Capturing`.
///
/// Hot-path cost once initialized to `Off` or `Done` is a single relaxed atomic load.
#[inline]
#[must_use]
pub fn is_enabled() -> bool {
    let p = PHASE.load(Ordering::Relaxed);
    if p == PHASE_UNINIT {
        return inspect_config().is_some();
    }
    p == PHASE_ARMED || p == PHASE_CAPTURING
}

/// Return `true` strictly while the single-frame capture window (`Present N-1` -> `Present N`)
/// is active. Always a single relaxed atomic load with zero locking or env parsing.
#[inline]
#[must_use]
pub fn is_capturing() -> bool {
    PHASE.load(Ordering::Relaxed) == PHASE_CAPTURING
}

/// Test helper temporarily entering `PHASE_CAPTURING` under a process-wide mutex and restoring
/// the previous phase on drop (including across panics).
#[cfg(test)]
pub(crate) fn with_capturing_phase_for_test<R>(f: impl FnOnce() -> R) -> R {
    static TEST_LOCK: Mutex<()> = Mutex::new(());
    struct RestorePhase(u8);
    impl Drop for RestorePhase {
        fn drop(&mut self) {
            PHASE.store(self.0, Ordering::Release);
        }
    }
    let _lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let prev = PHASE.swap(PHASE_CAPTURING, Ordering::AcqRel);
    let _restore = RestorePhase(prev);
    f()
}

/// Eagerly initialize frame-inspector env configuration (optional; lazy init runs automatically).
pub fn init_frame_inspector() {
    let _ = inspect_config();
}

/// Return the 6 global skip counter deltas (`end - start`, saturating).
#[must_use]
pub(crate) const fn compute_skip_counter_deltas(
    start: GpuExecutionMilestonesSnapshot,
    end: GpuExecutionMilestonesSnapshot,
) -> SkipCounterDeltas {
    let diff = end.saturating_sub(start);
    SkipCounterDeltas {
        unavailable_pso_draws: diff.unavailable_pso_draws_skipped,
        unavailable_pso_dispatches: diff.unavailable_pso_dispatches_skipped,
        inline_va_draws: diff.inline_va_draws_skipped,
        inline_va_dispatches: diff.inline_va_dispatches_skipped,
        unbounded_psb_bitcast_draws: diff.unbounded_psb_bitcast_draws_skipped,
        unbounded_psb_bitcast_dispatches: diff.unbounded_psb_bitcast_dispatches_skipped,
    }
}

/// Kind of descriptor a registered `TextureViewId` was created for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextureViewKind {
    Rtv,
    Dsv,
    Srv,
    Uav,
}

/// Metadata tracked for one `TextureViewId` while `Armed` or `Capturing`.
#[derive(Clone, Copy, Debug)]
struct TextureViewMeta {
    kind: TextureViewKind,
    tex_id: TextureId,
    width: u32,
    height: u32,
    format: Format,
    base_mip: u32,
    base_layer: u32,
    is_depth: bool,
}

/// Metadata tracked for one compiled graphics or compute pipeline while `Armed` or `Capturing`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PsoInspectMeta {
    pub(crate) ordinal: Option<u64>,
    pub(crate) stage: &'static str,
    pub(crate) depth_test: Option<bool>,
    pub(crate) depth_write: Option<bool>,
    pub(crate) blend0_enabled: Option<bool>,
    pub(crate) write_mask0: Option<u8>,
}

#[derive(Default)]
struct MetadataRegistries {
    textures: RwLock<HashMap<(usize, TextureId), Weak<ResourceInner>>>,
    buffers: RwLock<HashMap<(usize, BufferId), (u64, u64)>>,
    views: RwLock<HashMap<(usize, TextureViewId), TextureViewMeta>>,
    gfx_psos: RwLock<HashMap<(usize, GraphicsPipelineId), PsoInspectMeta>>,
    compute_psos: RwLock<HashMap<(usize, ComputePipelineId), PsoInspectMeta>>,
}

impl MetadataRegistries {
    #[cfg(not(test))]
    fn clear(&self) {
        self.textures
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.buffers
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.views
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.gfx_psos
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.compute_psos
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
    }

    #[cfg(test)]
    fn clear_host(&self, hkey: usize) {
        self.textures
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|&(hk, _), _| hk != hkey);
        self.buffers
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|&(hk, _), _| hk != hkey);
        self.views
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|&(hk, _), _| hk != hkey);
        self.gfx_psos
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|&(hk, _), _| hk != hkey);
        self.compute_psos
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|&(hk, _), _| hk != hkey);
    }
}

fn registries() -> &'static MetadataRegistries {
    REGISTRIES.get_or_init(MetadataRegistries::default)
}

#[inline]
fn host_key(host: &Arc<dyn HostGpu>) -> usize {
    Arc::as_ptr(host) as *const () as usize
}

fn insert_texture_entry_with_cap(
    map: &mut HashMap<(usize, TextureId), Weak<ResourceInner>>,
    key: (usize, TextureId),
    inner: &Arc<ResourceInner>,
    cap: usize,
    priority: bool,
) {
    if map.len() >= cap {
        map.retain(|_, w| w.strong_count() > 0);
    }
    if priority || map.len() < cap || map.contains_key(&key) {
        map.insert(key, Arc::downgrade(inner));
    }
}

fn insert_texture_entry(
    host: &Arc<dyn HostGpu>,
    tex_id: TextureId,
    inner: &Arc<ResourceInner>,
    priority: bool,
) {
    let mut map = registries()
        .textures
        .write()
        .unwrap_or_else(|p| p.into_inner());
    insert_texture_entry_with_cap(
        &mut map,
        (host_key(host), tex_id),
        inner,
        MAX_METADATA_REGISTRY_ENTRIES,
        priority,
    );
}

/// Register a live texture `Weak<ResourceInner>` while the inspector is `Armed` or `Capturing`.
pub(crate) fn register_texture_if_enabled(
    host: &Arc<dyn HostGpu>,
    tex_id: TextureId,
    inner: &Arc<ResourceInner>,
) {
    if !is_enabled() {
        return;
    }
    insert_texture_entry(host, tex_id, inner, false);
}

/// Register a live host buffer's **host-BDA** `(base_bda, size)` while `Armed` or `Capturing`.
///
/// Queries `HostGpu::buffer_address` and `HostGpu::buffer_desc` strictly in the host-BDA domain
/// (never guest virtual addresses). Buffers without a non-zero host device address or non-zero
/// size are ignored.
pub(crate) fn register_buffer_if_enabled(host: &Arc<dyn HostGpu>, buf_id: BufferId) {
    if !is_enabled() {
        return;
    }
    let Ok(base_bda) = host.buffer_address(buf_id) else {
        return;
    };
    if base_bda == 0 {
        return;
    }
    let Ok(desc) = host.buffer_desc(buf_id) else {
        return;
    };
    if desc.size == 0 {
        return;
    }
    let hkey = host_key(host);
    let mut map = registries()
        .buffers
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() >= MAX_METADATA_REGISTRY_ENTRIES && !map.contains_key(&(hkey, buf_id)) {
        // Reclaim destroyed entries belonging to this host before giving up on new insertions.
        map.retain(|&(hk, bid), _| hk != hkey || host.buffer_desc(bid).is_ok());
        if map.len() >= MAX_METADATA_REGISTRY_ENTRIES {
            return;
        }
    }
    map.insert((hkey, buf_id), (base_bda, desc.size));
}

/// Register a live RTV or DSV view's backing texture metadata while `Armed` or `Capturing`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn register_texture_view_if_enabled(
    host: &Arc<dyn HostGpu>,
    view_id: TextureViewId,
    tex_id: TextureId,
    inner: &Arc<ResourceInner>,
    format: Format,
    base_mip: u32,
    base_layer: u32,
    is_depth: bool,
) {
    if !is_enabled() {
        return;
    }
    // Always retain RTV/DSV backing textures even if the non-priority cap is reached.
    insert_texture_entry(host, tex_id, inner, true);
    let width = u32::try_from(inner.desc.width).unwrap_or(u32::MAX).max(1);
    let height = inner.desc.height.max(1);
    let mut map = registries()
        .views
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() >= MAX_METADATA_REGISTRY_ENTRIES {
        map.clear();
    }
    map.insert(
        (host_key(host), view_id),
        TextureViewMeta {
            kind: if is_depth {
                TextureViewKind::Dsv
            } else {
                TextureViewKind::Rtv
            },
            tex_id,
            width,
            height,
            format,
            base_mip,
            base_layer,
            is_depth,
        },
    );
}

/// Register a live SRV or UAV texture view while `Armed` or `Capturing`.
///
/// Unlike RTV/DSV registration this stores view metadata only (the backing texture is already
/// registered at resource creation, when available) and never evicts RTV/DSV entries: when the
/// registry is full, only SRV/UAV entries are pruned.
#[allow(clippy::too_many_arguments)]
pub(crate) fn register_shader_view_if_enabled(
    host: &Arc<dyn HostGpu>,
    view_id: TextureViewId,
    tex_id: TextureId,
    width: u64,
    height: u32,
    format: Format,
    base_mip: u32,
    base_layer: u32,
    is_uav: bool,
) {
    if !is_enabled() {
        return;
    }
    let mut map = registries()
        .views
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() >= MAX_METADATA_REGISTRY_ENTRIES {
        map.retain(|_, m| matches!(m.kind, TextureViewKind::Rtv | TextureViewKind::Dsv));
        if map.len() >= MAX_METADATA_REGISTRY_ENTRIES {
            return;
        }
    }
    map.insert(
        (host_key(host), view_id),
        TextureViewMeta {
            kind: if is_uav {
                TextureViewKind::Uav
            } else {
                TextureViewKind::Srv
            },
            tex_id,
            width: u32::try_from(width).unwrap_or(u32::MAX).max(1),
            height: height.max(1),
            format,
            base_mip,
            base_layer,
            is_depth: format.is_depth(),
        },
    );
}

/// Register a newly created graphics pipeline's ordinal and OM/depth summary while enabled.
pub(crate) fn register_graphics_pso_if_enabled(
    host: &Arc<dyn HostGpu>,
    pipe_id: GraphicsPipelineId,
    meta: PsoInspectMeta,
) {
    if !is_enabled() {
        return;
    }
    let mut map = registries()
        .gfx_psos
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() >= MAX_METADATA_REGISTRY_ENTRIES {
        map.clear();
    }
    map.insert((host_key(host), pipe_id), meta);
}

/// Alias a lazy per-topology graphics pipeline variant to an existing variant's metadata.
pub(crate) fn alias_graphics_pso_variant_if_enabled(
    host: &Arc<dyn HostGpu>,
    existing_id: GraphicsPipelineId,
    new_id: GraphicsPipelineId,
) {
    if !is_enabled() {
        return;
    }
    let mut map = registries()
        .gfx_psos
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(meta) = map.get(&(host_key(host), existing_id)).copied() {
        map.insert((host_key(host), new_id), meta);
    }
}

/// Register a newly created compute pipeline's ordinal while enabled.
pub(crate) fn register_compute_pso_if_enabled(
    host: &Arc<dyn HostGpu>,
    pipe_id: ComputePipelineId,
    ordinal: Option<u64>,
) {
    if !is_enabled() {
        return;
    }
    let mut map = registries()
        .compute_psos
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() >= MAX_METADATA_REGISTRY_ENTRIES {
        map.clear();
    }
    map.insert(
        (host_key(host), pipe_id),
        PsoInspectMeta {
            ordinal,
            stage: "compute",
            depth_test: None,
            depth_write: None,
            blend0_enabled: None,
            write_mask0: None,
        },
    );
}

/// Look up the PSO ordinal for a bound compute pipeline (used for skip attribution).
#[must_use]
pub(crate) fn lookup_compute_pso_ordinal(
    host: &Arc<dyn HostGpu>,
    pipe_id: ComputePipelineId,
) -> Option<u64> {
    if !is_capturing() {
        return None;
    }
    registries()
        .compute_psos
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .get(&(host_key(host), pipe_id))
        .and_then(|m| m.ordinal)
}

/// Look up the PSO ordinal for a bound graphics pipeline variant (used for skip attribution).
#[must_use]
pub(crate) fn lookup_graphics_pso_ordinal(
    host: &Arc<dyn HostGpu>,
    pipe_id: GraphicsPipelineId,
) -> Option<u64> {
    if !is_capturing() {
        return None;
    }
    registries()
        .gfx_psos
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .get(&(host_key(host), pipe_id))
        .and_then(|m| m.ordinal)
}

/// Skip event recorded locally on a `Recording` while `is_capturing()` is true.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LocalSkipEvent {
    pub(crate) class: &'static str,
    pub(crate) pso_ordinal: Option<u64>,
    pub(crate) reason: &'static str,
    /// 0-based `BeginRenderPass` index within the command list at the time of skip, if in a pass.
    pub(crate) local_pass_index: Option<u32>,
    /// Number of replay ops already recorded on the command list when the skip occurred, i.e.
    /// the index of the next op. Orders the skip against emitted passes at harvest time.
    pub(crate) replay_op_index: u32,
    /// UAV texture views bound through compute descriptor tables when a compute dispatch was
    /// skipped. Captured at record time because skip guards run before the compute root state
    /// is flushed into replay ops. Empty for non-compute skips or when nothing is bound.
    pub(crate) bound_uav_views: Vec<TextureViewId>,
}

/// Heap entries referenced by a submitted command list, keyed by host descriptor heap ID.
pub(crate) type HeapLookup = HashMap<DescriptorHeapId, Arc<HeapEntry>>;

/// Visit `Shader` descriptors in one descriptor-table range under the heap's slot read lock.
///
/// Inspects at most [`MAX_SCANNED_SLOTS_PER_RANGE`] slots and at most `*budget` slots, which is
/// decremented by the slots inspected. `visit` returns `false` to stop early. Returns `false`
/// when scanning should stop for the remaining ranges as well.
fn scan_descriptor_range(
    heap: &HeapEntry,
    range: &DescriptorRange,
    budget: &mut usize,
    visit: &mut dyn FnMut(&Descriptor) -> bool,
) -> bool {
    if *budget == 0 {
        return false;
    }
    let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
    let start = range.first as usize;
    let want = (range.count as usize)
        .min(MAX_SCANNED_SLOTS_PER_RANGE)
        .min(*budget);
    let end = start.saturating_add(want).min(slots.len());
    if start >= end {
        return true;
    }
    *budget -= end - start;
    for slot in &slots[start..end] {
        if let CpuDescriptorSlot::Shader(desc) = slot
            && !visit(desc)
        {
            return false;
        }
    }
    *budget > 0
}

/// Collect UAV texture views reachable through the given bound descriptor tables, capped at
/// [`MAX_SKIP_BOUND_UAVS`] and bounded in slots inspected. Called only while capturing.
pub(crate) fn collect_bound_uav_views<'a>(
    tables: impl IntoIterator<Item = (&'a HeapEntry, &'a [DescriptorRange])>,
) -> Vec<TextureViewId> {
    let mut out: Vec<TextureViewId> = Vec::new();
    let mut budget = MAX_SCANNED_SLOTS_PER_RESOLUTION;
    'tables: for (heap, ranges) in tables {
        for range in ranges {
            let keep_going = scan_descriptor_range(heap, range, &mut budget, &mut |desc| {
                if let Descriptor::StorageTexture(view) = desc
                    && !out.contains(view)
                {
                    out.push(*view);
                }
                out.len() < MAX_SKIP_BOUND_UAVS
            });
            if !keep_going {
                break 'tables;
            }
        }
    }
    out
}

/// Texture IDs resolved from the currently bound compute descriptor tables.
struct ComputeBindingIds {
    reads: Vec<TextureId>,
    writes: Vec<TextureId>,
}

fn push_unique_capped<T: PartialEq + Copy>(vec: &mut Vec<T>, val: T) {
    if vec.len() < MAX_COMPUTE_BINDING_IDS && !vec.contains(&val) {
        vec.push(val);
    }
}

/// Resolve one watched `(param, slot)` entry through `tables` and `heaps` at consumption time.
#[allow(clippy::too_many_arguments)]
fn snapshot_one_watched_slot(
    cap: &mut ActiveCapture,
    hkey: usize,
    views: &HashMap<(usize, TextureViewId), TextureViewMeta>,
    heaps: &HeapLookup,
    tables: &BTreeMap<u32, &[DescriptorRange]>,
    pass_ordinal: Option<u32>,
    submission_index: u32,
    pso_ordinal: Option<u64>,
    param: u32,
    slot: u32,
) -> Option<usize> {
    if cap.descriptor_slot_samples.len() >= MAX_DESCRIPTOR_SLOT_SAMPLES {
        cap.truncated = true;
        return None;
    }
    let mut found_slot: Option<CpuDescriptorSlot> = None;
    if let Some(ranges) = tables.get(&param) {
        let mut cursor = 0u32;
        for range in *ranges {
            let end = cursor.saturating_add(range.count);
            if slot >= cursor && slot < end {
                let rel = slot - cursor;
                if let Some(heap_idx) = range.first.checked_add(rel)
                    && let Some(heap) = heaps.get(&range.heap)
                {
                    let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
                    found_slot = slots.get(heap_idx as usize).copied();
                }
                break;
            }
            cursor = end;
        }
    }

    let mut report = DescriptorSlotSampleReport {
        pass_ordinal,
        submission_index,
        pso_ordinal,
        param,
        slot,
        kind: "unbound",
        address: None,
        size: None,
        stride: None,
        format: None,
        buffer_sample_index: None,
        tex_id: None,
    };

    match found_slot {
        None => report.kind = "unbound",
        Some(CpuDescriptorSlot::Empty) => report.kind = "empty",
        Some(CpuDescriptorSlot::Shader(desc)) => match desc {
            Descriptor::Buffer(bv) => {
                report.kind = "buffer";
                report.address = Some(bv.address);
                report.size = Some(bv.size);
                report.stride = Some(bv.stride);
                report.format = bv.format.map(format_token);
                cap.record_watched_buffer_view(bv.address, bv.size);
            }
            Descriptor::Texture(view_id) => {
                report.kind = "texture";
                report.tex_id = views
                    .get(&(hkey, view_id))
                    .map(|vm| opaque_texture_id(vm.tex_id));
            }
            Descriptor::StorageTexture(view_id) => {
                report.kind = "storage_texture";
                report.tex_id = views
                    .get(&(hkey, view_id))
                    .map(|vm| opaque_texture_id(vm.tex_id));
            }
            Descriptor::Sampler(_) | Descriptor::SamplerEx(_) => {
                report.kind = "sampler";
            }
            _ => report.kind = "unbound",
        },
        Some(_) => report.kind = "unbound",
    }

    let idx = cap.descriptor_slot_samples.len();
    cap.descriptor_slot_samples.push(report);
    Some(idx)
}

#[allow(clippy::too_many_arguments)]
fn snapshot_watched_slots(
    cap: &mut ActiveCapture,
    hkey: usize,
    views: &HashMap<(usize, TextureViewId), TextureViewMeta>,
    heaps: &HeapLookup,
    tables: &BTreeMap<u32, &[DescriptorRange]>,
    pass_ordinal: Option<u32>,
    submission_index: u32,
    pso_ordinal: Option<u64>,
    pending_local: Option<(usize, &mut Vec<(usize, usize)>)>,
) {
    let pairs = cap.watch_desc_slots.clone();
    let mut pending_out = pending_local;
    for (param, slot) in pairs {
        let Some(sample_idx) = snapshot_one_watched_slot(
            cap,
            hkey,
            views,
            heaps,
            tables,
            pass_ordinal,
            submission_index,
            pso_ordinal,
            param,
            slot,
        ) else {
            break;
        };
        if let Some((li, ref mut vec)) = pending_out {
            vec.push((li, sample_idx));
        }
    }
}

fn is_watched_consumption(cap: &ActiveCapture, writes: &[u64], pso_ordinal: Option<u64>) -> bool {
    if cap.watch_desc_slots.is_empty() {
        return false;
    }
    let writes_watched =
        !cap.watch_tex_ids.is_empty() && writes.iter().any(|w| cap.watch_tex_ids.contains(w));
    let pso_watched =
        !cap.watch_psos.is_empty() && pso_ordinal.is_some_and(|o| cap.watch_psos.contains(&o));
    writes_watched || pso_watched
}

/// Resolve bound compute descriptor tables to SRV (`reads`) and UAV (`writes`) texture IDs.
fn resolve_compute_bindings(
    hkey: usize,
    views: &HashMap<(usize, TextureViewId), TextureViewMeta>,
    heaps: &HeapLookup,
    tables: &BTreeMap<u32, &[DescriptorRange]>,
) -> ComputeBindingIds {
    let mut ids = ComputeBindingIds {
        reads: Vec::new(),
        writes: Vec::new(),
    };
    let mut budget = MAX_SCANNED_SLOTS_PER_RESOLUTION;
    'tables: for ranges in tables.values() {
        for range in *ranges {
            let Some(heap) = heaps.get(&range.heap) else {
                continue;
            };
            let keep_going = scan_descriptor_range(heap, range, &mut budget, &mut |desc| {
                match desc {
                    Descriptor::Texture(view) => {
                        if let Some(vm) = views.get(&(hkey, *view))
                            && vm.kind == TextureViewKind::Srv
                        {
                            push_unique_capped(&mut ids.reads, vm.tex_id);
                        }
                    }
                    Descriptor::StorageTexture(view) => {
                        if let Some(vm) = views.get(&(hkey, *view))
                            && vm.kind == TextureViewKind::Uav
                        {
                            push_unique_capped(&mut ids.writes, vm.tex_id);
                        }
                    }
                    _ => {}
                }
                ids.reads.len() < MAX_COMPUTE_BINDING_IDS
                    || ids.writes.len() < MAX_COMPUTE_BINDING_IDS
            });
            if !keep_going {
                break 'tables;
            }
        }
    }
    ids
}

/// Snapshot of one texture retained strongly from capture time until end-of-frame readback.
#[derive(Clone)]
struct CapturedTexture {
    host_key: usize,
    inner: Arc<ResourceInner>,
    tex_id: TextureId,
    format: Format,
    width: u32,
    height: u32,
    sample_count: u32,
    tracked_state: ResourceState,
    is_presented: bool,
    is_depth: bool,
}

struct ActiveCapture {
    start_frame: u64,
    baseline_milestones: GpuExecutionMilestonesSnapshot,
    next_submission_index: u32,
    next_pass_ordinal: u32,
    passes: Vec<PassRecord>,
    skip_events: Vec<CapturedSkipEvent>,
    retained_textures: HashMap<(usize, TextureId), CapturedTexture>,
    truncated: bool,
    /// Pass-boundary pre/post sample bookkeeping (`NYXIA_FRAME_INSPECT_WATCH_TEX_IDS`).
    boundary: BoundaryState,
    /// Active watch configuration snapshot for this capture window.
    watch_tex_ids: Vec<u64>,
    watch_desc_slots: Vec<(u32, u32)>,
    watch_psos: Vec<u64>,
    /// Consumption-time watched descriptor-slot snapshots.
    descriptor_slot_samples: Vec<DescriptorSlotSampleReport>,
    /// Unique `(address, size)` buffer views referenced by watched `"buffer"` slots (FIFO, capped
    /// at [`MAX_BUFFER_SAMPLES`]).
    watched_buffer_views: Vec<(u64, u64)>,
}

impl ActiveCapture {
    fn new(start_frame: u64, baseline_milestones: GpuExecutionMilestonesSnapshot) -> Self {
        Self {
            start_frame,
            baseline_milestones,
            next_submission_index: 0,
            next_pass_ordinal: 0,
            passes: Vec::new(),
            skip_events: Vec::new(),
            retained_textures: HashMap::new(),
            truncated: false,
            boundary: BoundaryState::default(),
            watch_tex_ids: Vec::new(),
            watch_desc_slots: Vec::new(),
            watch_psos: Vec::new(),
            descriptor_slot_samples: Vec::new(),
            watched_buffer_views: Vec::new(),
        }
    }

    fn set_watches(&mut self, config: &FrameInspectConfig) {
        self.watch_tex_ids.clone_from(&config.watch_tex_ids);
        self.watch_desc_slots.clone_from(&config.watch_desc_slots);
        self.watch_psos.clone_from(&config.watch_psos);
    }

    fn record_watched_buffer_view(&mut self, address: u64, size: u64) {
        let key = (address, size);
        if self.watched_buffer_views.contains(&key) {
            return;
        }
        if self.watched_buffer_views.len() >= MAX_BUFFER_SAMPLES {
            self.truncated = true;
            return;
        }
        self.watched_buffer_views.push(key);
    }

    fn retain_texture_inner(
        &mut self,
        hkey: usize,
        tex_id: TextureId,
        inner: &Arc<ResourceInner>,
        is_presented: bool,
        is_depth_hint: bool,
    ) -> Option<TargetRef> {
        let ResourceHandle::Texture { format, .. } = inner.handle else {
            return None;
        };
        let width = u32::try_from(inner.desc.width).unwrap_or(u32::MAX).max(1);
        let height = inner.desc.height.max(1);
        let sample_count = inner.desc.sample_desc.count.max(1);
        let tracked_state = inner.current_texture_state();
        let is_depth = is_depth_hint
            || (inner.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
            || format.is_depth();

        let key = (hkey, tex_id);
        if let Some(existing) = self.retained_textures.get_mut(&key) {
            existing.is_presented |= is_presented;
            existing.is_depth |= is_depth;
            existing.tracked_state = tracked_state;
        } else if self.retained_textures.len() < MAX_RETAINED_TEXTURES {
            self.retained_textures.insert(
                key,
                CapturedTexture {
                    host_key: hkey,
                    inner: Arc::clone(inner),
                    tex_id,
                    format,
                    width,
                    height,
                    sample_count,
                    tracked_state,
                    is_presented,
                    is_depth,
                },
            );
        } else {
            self.truncated = true;
        }

        Some(TargetRef {
            tex_id: opaque_texture_id(tex_id),
            width,
            height,
            format,
            state: tracked_state,
            mip_level: 0,
            array_layer: 0,
        })
    }

    fn retain_texture_by_id(
        &mut self,
        host: &Arc<dyn HostGpu>,
        tex_id: TextureId,
        is_presented: bool,
        is_depth_hint: bool,
    ) -> Option<TargetRef> {
        let hkey = host_key(host);
        let key = (hkey, tex_id);
        if let Some(existing) = self.retained_textures.get_mut(&key) {
            existing.is_presented |= is_presented;
            existing.is_depth |= is_depth_hint;
            let state = existing.inner.current_texture_state();
            existing.tracked_state = state;
            return Some(TargetRef {
                tex_id: opaque_texture_id(tex_id),
                width: existing.width,
                height: existing.height,
                format: existing.format,
                state,
                mip_level: 0,
                array_layer: 0,
            });
        }
        let weak = registries()
            .textures
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key)
            .cloned()?;
        let inner = weak.upgrade()?;
        self.retain_texture_inner(hkey, tex_id, &inner, is_presented, is_depth_hint)
    }

    fn push_pass(&mut self, mut pass: PassRecord) -> Option<u32> {
        if self.passes.len() >= MAX_CAPTURED_PASSES {
            self.truncated = true;
            return None;
        }
        let ord = self.next_pass_ordinal;
        self.next_pass_ordinal = self.next_pass_ordinal.saturating_add(1);
        pass.pass_ordinal = ord;
        self.passes.push(pass);
        Some(ord)
    }

    fn push_skip_event(&mut self, ev: CapturedSkipEvent) {
        if self.skip_events.len() >= MAX_CAPTURED_SKIP_EVENTS {
            self.truncated = true;
            return;
        }
        self.skip_events.push(ev);
    }
}

fn push_unique_u64(vec: &mut Vec<u64>, val: u64) {
    if !vec.contains(&val) {
        vec.push(val);
    }
}

/// Harvest replay operations and local skip events from one submitted command list while
/// `is_capturing()` is true.
/// Harvest replay operations and local skip events from one submitted command list while
/// `is_capturing()` is true, binding the pass-boundary samples registered by `boundary_group`
/// (see [`BoundaryInjector::finish`]) to the passes harvested from this command list.
pub(crate) fn harvest_submitted_command_list_with_boundary(
    host: &Arc<dyn HostGpu>,
    ops: &[ReplayOp],
    local_skips: &[LocalSkipEvent],
    heaps: &HeapLookup,
    boundary_group: Option<u64>,
) {
    if !is_capturing() {
        return;
    }
    let mut cap_guard = ACTIVE_CAPTURE.lock().unwrap_or_else(|p| p.into_inner());
    let Some(cap) = cap_guard.as_mut() else {
        return;
    };
    harvest_into_capture_impl(cap, host, ops, local_skips, heaps, boundary_group);
}

/// Emit deduplicated `(reads, writes)` opaque texture IDs for one compute pass, retaining
/// written (UAV) textures so compute-only outputs can be sampled or exported. Read (SRV)
/// textures are recorded without retention to preserve the `MAX_RETAINED_TEXTURES` budget.
fn compute_pass_binding_lists(
    cap: &mut ActiveCapture,
    host: &Arc<dyn HostGpu>,
    ids: &ComputeBindingIds,
) -> (Vec<u64>, Vec<u64>) {
    let reads: Vec<u64> = ids.reads.iter().map(|&t| opaque_texture_id(t)).collect();
    let writes: Vec<u64> = ids
        .writes
        .iter()
        .map(|&t| {
            let _ = cap.retain_texture_by_id(host, t, false, false);
            opaque_texture_id(t)
        })
        .collect();
    (reads, writes)
}

/// Resolve the PSO summary tuple (all `None` for an unregistered pipeline) used to key per-pass
/// draw attribution.
fn pso_draw_key(meta: Option<PsoInspectMeta>) -> PassPsoDrawSummary {
    PassPsoDrawSummary {
        pso_ordinal: meta.and_then(|p| p.ordinal),
        pso_stage: meta.map(|p| p.stage),
        draw_count: 0,
        indirect_count: 0,
        depth_test: meta.and_then(|p| p.depth_test),
        depth_write: meta.and_then(|p| p.depth_write),
        blend0_enabled: meta.and_then(|p| p.blend0_enabled),
        write_mask0: meta.and_then(|p| p.write_mask0),
    }
}

/// Index of the `pass.pso_draws` entry for `meta`, creating it when absent. Returns `None` and
/// sets `pso_draws_truncated` once [`MAX_PASS_PSO_DRAWS`] distinct summaries exist.
fn resolve_pso_draw_entry(pass: &mut PassRecord, meta: Option<PsoInspectMeta>) -> Option<usize> {
    let key = pso_draw_key(meta);
    if let Some(idx) = pass.pso_draws.iter().position(|e| e.same_key(&key)) {
        return Some(idx);
    }
    if pass.pso_draws.len() >= MAX_PASS_PSO_DRAWS {
        pass.pso_draws_truncated = true;
        return None;
    }
    pass.pso_draws.push(key);
    Some(pass.pso_draws.len() - 1)
}

/// Tracks which `pso_draws` entry in-pass draws are attributed to.
#[derive(Clone, Copy, Debug, Default)]
struct PsoDrawCursor {
    entry: Option<usize>,
    /// `false` until the first in-pass bind or draw; the first draw then lazily resolves the PSO
    /// seeded at `BeginRenderPass`.
    resolved: bool,
}

impl PsoDrawCursor {
    fn on_bind(&mut self, pass: &mut PassRecord, meta: Option<PsoInspectMeta>) {
        self.entry = resolve_pso_draw_entry(pass, meta);
        self.resolved = true;
    }

    fn on_draw(&mut self, pass: &mut PassRecord, current: Option<PsoInspectMeta>, indirect: bool) {
        if !self.resolved {
            self.on_bind(pass, current);
        }
        if let Some(entry) = self.entry.and_then(|i| pass.pso_draws.get_mut(i)) {
            let counter = if indirect {
                &mut entry.indirect_count
            } else {
                &mut entry.draw_count
            };
            *counter = counter.saturating_add(1);
        }
    }
}

#[cfg(test)]
fn harvest_into_capture(
    cap: &mut ActiveCapture,
    host: &Arc<dyn HostGpu>,
    ops: &[ReplayOp],
    local_skips: &[LocalSkipEvent],
    heaps: &HeapLookup,
) {
    harvest_into_capture_impl(cap, host, ops, local_skips, heaps, None);
}

fn harvest_into_capture_impl(
    cap: &mut ActiveCapture,
    host: &Arc<dyn HostGpu>,
    ops: &[ReplayOp],
    local_skips: &[LocalSkipEvent],
    heaps: &HeapLookup,
    boundary_group: Option<u64>,
) {
    let submission_index = cap.next_submission_index;
    cap.next_submission_index = cap.next_submission_index.saturating_add(1);

    let views_guard = registries().views.read().unwrap_or_else(|p| p.into_inner());
    let gfx_psos_guard = registries()
        .gfx_psos
        .read()
        .unwrap_or_else(|p| p.into_inner());
    let compute_psos_guard = registries()
        .compute_psos
        .read()
        .unwrap_or_else(|p| p.into_inner());
    let hkey = host_key(host);

    let mut cur_gfx_pso: Option<PsoInspectMeta> = None;
    let mut cur_compute_pso: Option<PsoInspectMeta> = None;
    let mut cur_viewport: Option<ViewportSummary> = None;
    let mut cur_scissor: Option<ScissorSummary> = None;
    let mut active_pass: Option<PassRecord> = None;
    let mut pso_cursor = PsoDrawCursor::default();
    let mut local_pass_to_global: Vec<Option<u32>> = Vec::new();
    let mut cur_local_pass_idx: Option<usize> = None;
    let mut active_compute_idx: Option<usize> = None;
    // Compute descriptor-table bindings by root parameter. `SetPipelineState` does not clear root
    // bindings in D3D12, so they persist across `BindComputePipeline` and are only replaced when a
    // parameter is rebound with different ranges. Graphics tables are flushed only inside an open
    // render pass, so `SetDescriptorTable` outside a pass belongs to the compute phase.
    let mut compute_tables: BTreeMap<u32, &[DescriptorRange]> = BTreeMap::new();
    let mut gfx_tables: BTreeMap<u32, &[DescriptorRange]> = BTreeMap::new();
    let mut compute_ids: Option<ComputeBindingIds> = None;
    let mut gfx_slot_snapshotted = false;
    let mut compute_slot_snapshotted = false;
    let mut pending_gfx_slot_samples: Vec<(usize, usize)> = Vec::new();
    let mut skip_preceding: Vec<Option<u32>> = vec![None; local_skips.len()];
    let mut skip_cursor = 0usize;

    let flush_active_pass = |cap: &mut ActiveCapture,
                             active_pass: &mut Option<PassRecord>,
                             map: &mut Vec<Option<u32>>,
                             cur_local_idx: &mut Option<usize>,
                             pending_slots: &mut Vec<(usize, usize)>| {
        if let Some(pass) = active_pass.take() {
            let global_ord = cap.push_pass(pass);
            if let Some(li) = cur_local_idx.take() {
                if let Some(slot) = map.get_mut(li) {
                    *slot = global_ord;
                }
                pending_slots.retain(|&(sample_li, sample_idx)| {
                    if sample_li == li {
                        if let Some(sample) = cap.descriptor_slot_samples.get_mut(sample_idx) {
                            sample.pass_ordinal = global_ord;
                        }
                        false
                    } else {
                        true
                    }
                });
            }
        }
    };

    for (op_idx, op) in ops.iter().enumerate() {
        while skip_cursor < local_skips.len()
            && (local_skips[skip_cursor].replay_op_index as usize) <= op_idx
        {
            skip_preceding[skip_cursor] = cap.passes.last().map(|p| p.pass_ordinal);
            skip_cursor += 1;
        }
        match op {
            ReplayOp::SetDescriptorTable { parameter, ranges } => {
                if active_pass.is_none() {
                    let changed = compute_tables
                        .get(parameter)
                        .is_none_or(|old| *old != ranges.as_slice());
                    if changed {
                        compute_tables.insert(*parameter, ranges.as_slice());
                        compute_ids = None;
                        active_compute_idx = None;
                        compute_slot_snapshotted = false;
                    }
                } else {
                    let changed = gfx_tables
                        .get(parameter)
                        .is_none_or(|old| *old != ranges.as_slice());
                    if changed {
                        gfx_tables.insert(*parameter, ranges.as_slice());
                        gfx_slot_snapshotted = false;
                    }
                }
            }
            ReplayOp::BindGraphicsPipeline(id) => {
                cur_gfx_pso = gfx_psos_guard.get(&(hkey, *id)).copied();
                gfx_slot_snapshotted = false;
                if let Some(pass) = active_pass.as_mut() {
                    pso_cursor.on_bind(pass, cur_gfx_pso);
                    if let Some(pso) = cur_gfx_pso {
                        pass.pso_ordinal = pso.ordinal;
                        pass.pso_stage = Some(pso.stage);
                        pass.depth_test = pso.depth_test;
                        pass.depth_write = pso.depth_write;
                        pass.blend0_enabled = pso.blend0_enabled;
                        pass.write_mask0 = pso.write_mask0;
                    }
                }
            }
            ReplayOp::BindComputePipeline(id) => {
                cur_compute_pso = compute_psos_guard.get(&(hkey, *id)).copied();
                active_compute_idx = None;
                compute_slot_snapshotted = false;
            }
            ReplayOp::SetViewports(vps) => {
                cur_viewport = vps.first().map(|v| ViewportSummary {
                    x: v.x,
                    y: v.y,
                    width: v.width,
                    height: v.height,
                    min_depth: v.min_depth,
                    max_depth: v.max_depth,
                });
                if let Some(pass) = active_pass.as_mut() {
                    pass.viewport = cur_viewport;
                }
            }
            ReplayOp::SetScissors(scs) => {
                cur_scissor = scs.first().map(|s| ScissorSummary {
                    x: s.x,
                    y: s.y,
                    width: s.width,
                    height: s.height,
                });
                if let Some(pass) = active_pass.as_mut() {
                    pass.scissor = cur_scissor;
                }
            }
            ReplayOp::BeginRenderPass { colors, depth, .. } => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                active_compute_idx = None;
                gfx_slot_snapshotted = false;
                let mut rtvs = Vec::with_capacity(colors.len());
                let mut writes = Vec::with_capacity(colors.len() + usize::from(depth.is_some()));
                for c in colors {
                    if let Some(vm) = views_guard.get(&(hkey, c.view)) {
                        if let Some(mut tref) =
                            cap.retain_texture_by_id(host, vm.tex_id, false, vm.is_depth)
                        {
                            tref.mip_level = vm.base_mip;
                            tref.array_layer = vm.base_layer;
                            push_unique_u64(&mut writes, tref.tex_id);
                            rtvs.push(tref);
                        } else {
                            let oid = opaque_texture_id(vm.tex_id);
                            push_unique_u64(&mut writes, oid);
                            rtvs.push(TargetRef {
                                tex_id: oid,
                                width: vm.width,
                                height: vm.height,
                                format: vm.format,
                                state: ResourceState::RenderTarget,
                                mip_level: vm.base_mip,
                                array_layer: vm.base_layer,
                            });
                        }
                    }
                }
                let dsv = depth.and_then(|d| {
                    let vm = views_guard.get(&(hkey, d.view))?;
                    if let Some(mut tref) = cap.retain_texture_by_id(host, vm.tex_id, false, true) {
                        tref.mip_level = vm.base_mip;
                        tref.array_layer = vm.base_layer;
                        push_unique_u64(&mut writes, tref.tex_id);
                        Some(tref)
                    } else {
                        let oid = opaque_texture_id(vm.tex_id);
                        push_unique_u64(&mut writes, oid);
                        Some(TargetRef {
                            tex_id: oid,
                            width: vm.width,
                            height: vm.height,
                            format: vm.format,
                            state: ResourceState::DepthStencilWrite,
                            mip_level: vm.base_mip,
                            array_layer: vm.base_layer,
                        })
                    }
                });
                let li = local_pass_to_global.len();
                local_pass_to_global.push(None);
                cur_local_pass_idx = Some(li);
                pso_cursor = PsoDrawCursor::default();
                active_pass = Some(PassRecord {
                    pass_ordinal: 0,
                    kind: "graphics_pass",
                    submission_index,
                    rtvs,
                    dsv,
                    writes,
                    reads: Vec::new(),
                    viewport: cur_viewport,
                    scissor: cur_scissor,
                    depth_test: cur_gfx_pso.and_then(|p| p.depth_test),
                    depth_write: cur_gfx_pso.and_then(|p| p.depth_write),
                    blend0_enabled: cur_gfx_pso.and_then(|p| p.blend0_enabled),
                    write_mask0: cur_gfx_pso.and_then(|p| p.write_mask0),
                    pso_ordinal: cur_gfx_pso.and_then(|p| p.ordinal),
                    pso_stage: cur_gfx_pso.map(|p| p.stage),
                    draw_count: 0,
                    indirect_count: 0,
                    dispatch_count: 0,
                    pso_draws: Vec::new(),
                    pso_draws_truncated: false,
                });
            }
            ReplayOp::EndRenderPass => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
            }
            ReplayOp::Draw(_) | ReplayOp::DrawIndexed(_) | ReplayOp::DrawMeshTasks(_) => {
                if let Some(pass) = active_pass.as_mut() {
                    pass.draw_count = pass.draw_count.saturating_add(1);
                    pso_cursor.on_draw(pass, cur_gfx_pso, false);
                    let pso_ord = cur_gfx_pso.and_then(|p| p.ordinal);
                    if !gfx_slot_snapshotted {
                        gfx_slot_snapshotted = true;
                        if is_watched_consumption(cap, &pass.writes, pso_ord) {
                            let pending =
                                cur_local_pass_idx.map(|li| (li, &mut pending_gfx_slot_samples));
                            snapshot_watched_slots(
                                cap,
                                hkey,
                                &views_guard,
                                heaps,
                                &gfx_tables,
                                None,
                                submission_index,
                                pso_ord,
                                pending,
                            );
                        }
                    }
                }
            }
            ReplayOp::DrawIndirect(_)
            | ReplayOp::DrawIndexedIndirect(_)
            | ReplayOp::DrawMeshTasksIndirect(_) => {
                if let Some(pass) = active_pass.as_mut() {
                    pass.indirect_count = pass.indirect_count.saturating_add(1);
                    pso_cursor.on_draw(pass, cur_gfx_pso, true);
                    let pso_ord = cur_gfx_pso.and_then(|p| p.ordinal);
                    if !gfx_slot_snapshotted {
                        gfx_slot_snapshotted = true;
                        if is_watched_consumption(cap, &pass.writes, pso_ord) {
                            let pending =
                                cur_local_pass_idx.map(|li| (li, &mut pending_gfx_slot_samples));
                            snapshot_watched_slots(
                                cap,
                                hkey,
                                &views_guard,
                                heaps,
                                &gfx_tables,
                                None,
                                submission_index,
                                pso_ord,
                                pending,
                            );
                        }
                    }
                }
            }
            ReplayOp::Dispatch(_) => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                let pso_ord = cur_compute_pso.and_then(|p| p.ordinal);
                if let Some(idx) = active_compute_idx
                    && let Some(pass) = cap.passes.get_mut(idx)
                {
                    pass.dispatch_count = pass.dispatch_count.saturating_add(1);
                    let pass_ord = pass.pass_ordinal;
                    let writes_copy = if !compute_slot_snapshotted {
                        Some(pass.writes.clone())
                    } else {
                        None
                    };
                    if let Some(writes_copy) = writes_copy {
                        compute_slot_snapshotted = true;
                        if is_watched_consumption(cap, &writes_copy, pso_ord) {
                            snapshot_watched_slots(
                                cap,
                                hkey,
                                &views_guard,
                                heaps,
                                &compute_tables,
                                Some(pass_ord),
                                submission_index,
                                pso_ord,
                                None,
                            );
                        }
                    }
                } else {
                    let (reads, writes) = compute_pass_binding_lists(
                        cap,
                        host,
                        compute_ids.get_or_insert_with(|| {
                            resolve_compute_bindings(hkey, &views_guard, heaps, &compute_tables)
                        }),
                    );
                    let watched =
                        !compute_slot_snapshotted && is_watched_consumption(cap, &writes, pso_ord);
                    let ord = cap.push_pass(PassRecord {
                        pass_ordinal: 0,
                        kind: "compute",
                        submission_index,
                        rtvs: Vec::new(),
                        dsv: None,
                        writes,
                        reads,
                        viewport: None,
                        scissor: None,
                        depth_test: None,
                        depth_write: None,
                        blend0_enabled: None,
                        write_mask0: None,
                        pso_ordinal: pso_ord,
                        pso_stage: cur_compute_pso.map(|p| p.stage).or(Some("compute")),
                        draw_count: 0,
                        indirect_count: 0,
                        dispatch_count: 1,
                        pso_draws: Vec::new(),
                        pso_draws_truncated: false,
                    });
                    if !compute_slot_snapshotted {
                        compute_slot_snapshotted = true;
                        if watched {
                            snapshot_watched_slots(
                                cap,
                                hkey,
                                &views_guard,
                                heaps,
                                &compute_tables,
                                ord,
                                submission_index,
                                pso_ord,
                                None,
                            );
                        }
                    }
                    active_compute_idx = ord.map(|_| cap.passes.len() - 1);
                }
            }
            ReplayOp::DispatchIndirect(_) | ReplayOp::DispatchIndirectEx(_) => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                let pso_ord = cur_compute_pso.and_then(|p| p.ordinal);
                let (reads, writes) = compute_pass_binding_lists(
                    cap,
                    host,
                    compute_ids.get_or_insert_with(|| {
                        resolve_compute_bindings(hkey, &views_guard, heaps, &compute_tables)
                    }),
                );
                let watched =
                    !compute_slot_snapshotted && is_watched_consumption(cap, &writes, pso_ord);
                let ord = cap.push_pass(PassRecord {
                    pass_ordinal: 0,
                    kind: "compute",
                    submission_index,
                    rtvs: Vec::new(),
                    dsv: None,
                    writes,
                    reads,
                    viewport: None,
                    scissor: None,
                    depth_test: None,
                    depth_write: None,
                    blend0_enabled: None,
                    write_mask0: None,
                    pso_ordinal: pso_ord,
                    pso_stage: cur_compute_pso.map(|p| p.stage).or(Some("compute")),
                    draw_count: 0,
                    indirect_count: 1,
                    dispatch_count: 0,
                    pso_draws: Vec::new(),
                    pso_draws_truncated: false,
                });
                if !compute_slot_snapshotted {
                    compute_slot_snapshotted = true;
                    if watched {
                        snapshot_watched_slots(
                            cap,
                            hkey,
                            &views_guard,
                            heaps,
                            &compute_tables,
                            ord,
                            submission_index,
                            pso_ord,
                            None,
                        );
                    }
                }
                active_compute_idx = None;
            }
            ReplayOp::ClearColorTexture { texture, .. } => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                active_compute_idx = None;
                let mut writes = Vec::new();
                if let Some(tref) = cap.retain_texture_by_id(host, *texture, false, false) {
                    writes.push(tref.tex_id);
                } else {
                    writes.push(opaque_texture_id(*texture));
                }
                let _ = cap.push_pass(PassRecord {
                    pass_ordinal: 0,
                    kind: "clear",
                    submission_index,
                    rtvs: Vec::new(),
                    dsv: None,
                    writes,
                    reads: Vec::new(),
                    viewport: None,
                    scissor: None,
                    depth_test: None,
                    depth_write: None,
                    blend0_enabled: None,
                    write_mask0: None,
                    pso_ordinal: None,
                    pso_stage: None,
                    draw_count: 0,
                    indirect_count: 0,
                    dispatch_count: 0,
                    pso_draws: Vec::new(),
                    pso_draws_truncated: false,
                });
            }
            ReplayOp::ClearRenderTarget { view, .. } => {
                active_compute_idx = None;
                if let Some(vm) = views_guard.get(&(hkey, *view)) {
                    let tref = cap.retain_texture_by_id(host, vm.tex_id, false, false);
                    let oid = tref
                        .as_ref()
                        .map_or_else(|| opaque_texture_id(vm.tex_id), |t| t.tex_id);
                    if let Some(pass) = active_pass.as_mut() {
                        push_unique_u64(&mut pass.writes, oid);
                    } else {
                        let _ = cap.push_pass(PassRecord {
                            pass_ordinal: 0,
                            kind: "clear",
                            submission_index,
                            rtvs: tref.into_iter().collect(),
                            dsv: None,
                            writes: vec![oid],
                            reads: Vec::new(),
                            viewport: None,
                            scissor: None,
                            depth_test: None,
                            depth_write: None,
                            blend0_enabled: None,
                            write_mask0: None,
                            pso_ordinal: None,
                            pso_stage: None,
                            draw_count: 0,
                            indirect_count: 0,
                            dispatch_count: 0,
                            pso_draws: Vec::new(),
                            pso_draws_truncated: false,
                        });
                    }
                }
            }
            ReplayOp::ClearDepthStencil { view, .. }
            | ReplayOp::ClearDepthStencilPlanes { view, .. } => {
                active_compute_idx = None;
                if let Some(vm) = views_guard.get(&(hkey, *view)) {
                    let tref = cap.retain_texture_by_id(host, vm.tex_id, false, true);
                    let oid = tref
                        .as_ref()
                        .map_or_else(|| opaque_texture_id(vm.tex_id), |t| t.tex_id);
                    if let Some(pass) = active_pass.as_mut() {
                        push_unique_u64(&mut pass.writes, oid);
                    } else {
                        let _ = cap.push_pass(PassRecord {
                            pass_ordinal: 0,
                            kind: "clear",
                            submission_index,
                            rtvs: Vec::new(),
                            dsv: tref,
                            writes: vec![oid],
                            reads: Vec::new(),
                            viewport: None,
                            scissor: None,
                            depth_test: None,
                            depth_write: None,
                            blend0_enabled: None,
                            write_mask0: None,
                            pso_ordinal: None,
                            pso_stage: None,
                            draw_count: 0,
                            indirect_count: 0,
                            dispatch_count: 0,
                            pso_draws: Vec::new(),
                            pso_draws_truncated: false,
                        });
                    }
                }
            }
            ReplayOp::CopyTexture(copy) => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                active_compute_idx = None;
                let src_oid = cap
                    .retain_texture_by_id(host, copy.src.texture, false, false)
                    .map_or_else(|| opaque_texture_id(copy.src.texture), |t| t.tex_id);
                let dst_oid = cap
                    .retain_texture_by_id(host, copy.dst.texture, false, false)
                    .map_or_else(|| opaque_texture_id(copy.dst.texture), |t| t.tex_id);
                let _ = cap.push_pass(PassRecord {
                    pass_ordinal: 0,
                    kind: "copy",
                    submission_index,
                    rtvs: Vec::new(),
                    dsv: None,
                    writes: vec![dst_oid],
                    reads: vec![src_oid],
                    viewport: None,
                    scissor: None,
                    depth_test: None,
                    depth_write: None,
                    blend0_enabled: None,
                    write_mask0: None,
                    pso_ordinal: None,
                    pso_stage: None,
                    draw_count: 0,
                    indirect_count: 0,
                    dispatch_count: 0,
                    pso_draws: Vec::new(),
                    pso_draws_truncated: false,
                });
            }
            ReplayOp::ResolveTexture(resolve) => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                active_compute_idx = None;
                let src_oid = cap
                    .retain_texture_by_id(host, resolve.src.texture, false, false)
                    .map_or_else(|| opaque_texture_id(resolve.src.texture), |t| t.tex_id);
                let dst_oid = cap
                    .retain_texture_by_id(host, resolve.dst.texture, false, false)
                    .map_or_else(|| opaque_texture_id(resolve.dst.texture), |t| t.tex_id);
                let _ = cap.push_pass(PassRecord {
                    pass_ordinal: 0,
                    kind: "copy",
                    submission_index,
                    rtvs: Vec::new(),
                    dsv: None,
                    writes: vec![dst_oid],
                    reads: vec![src_oid],
                    viewport: None,
                    scissor: None,
                    depth_test: None,
                    depth_write: None,
                    blend0_enabled: None,
                    write_mask0: None,
                    pso_ordinal: None,
                    pso_stage: None,
                    draw_count: 0,
                    indirect_count: 0,
                    dispatch_count: 0,
                    pso_draws: Vec::new(),
                    pso_draws_truncated: false,
                });
            }
            ReplayOp::CopyBufferToTexture(copy) => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                active_compute_idx = None;
                let dst_oid = cap
                    .retain_texture_by_id(host, copy.texture.texture, false, false)
                    .map_or_else(|| opaque_texture_id(copy.texture.texture), |t| t.tex_id);
                let _ = cap.push_pass(PassRecord {
                    pass_ordinal: 0,
                    kind: "copy",
                    submission_index,
                    rtvs: Vec::new(),
                    dsv: None,
                    writes: vec![dst_oid],
                    reads: Vec::new(),
                    viewport: None,
                    scissor: None,
                    depth_test: None,
                    depth_write: None,
                    blend0_enabled: None,
                    write_mask0: None,
                    pso_ordinal: None,
                    pso_stage: None,
                    draw_count: 0,
                    indirect_count: 0,
                    dispatch_count: 0,
                    pso_draws: Vec::new(),
                    pso_draws_truncated: false,
                });
            }
            ReplayOp::CopyTextureToBuffer(copy) => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                active_compute_idx = None;
                let src_oid = cap
                    .retain_texture_by_id(host, copy.texture.texture, false, false)
                    .map_or_else(|| opaque_texture_id(copy.texture.texture), |t| t.tex_id);
                let _ = cap.push_pass(PassRecord {
                    pass_ordinal: 0,
                    kind: "copy",
                    submission_index,
                    rtvs: Vec::new(),
                    dsv: None,
                    writes: Vec::new(),
                    reads: vec![src_oid],
                    viewport: None,
                    scissor: None,
                    depth_test: None,
                    depth_write: None,
                    blend0_enabled: None,
                    write_mask0: None,
                    pso_ordinal: None,
                    pso_stage: None,
                    draw_count: 0,
                    indirect_count: 0,
                    dispatch_count: 0,
                    pso_draws: Vec::new(),
                    pso_draws_truncated: false,
                });
            }
            _ => {}
        }
    }
    while skip_cursor < local_skips.len() {
        skip_preceding[skip_cursor] = cap.passes.last().map(|p| p.pass_ordinal);
        skip_cursor += 1;
    }
    flush_active_pass(
        cap,
        &mut active_pass,
        &mut local_pass_to_global,
        &mut cur_local_pass_idx,
        &mut pending_gfx_slot_samples,
    );

    if let Some(group) = boundary_group {
        cap.bind_boundary_group(group, submission_index, &local_pass_to_global);
    }

    for (skip, preceding_pass_ordinal) in local_skips.iter().zip(skip_preceding) {
        let enclosing_pass_ordinal = skip
            .local_pass_index
            .and_then(|li| local_pass_to_global.get(li as usize).copied().flatten());
        let mut bound_uavs: Vec<u64> = Vec::new();
        for view in &skip.bound_uav_views {
            if bound_uavs.len() >= MAX_SKIP_BOUND_UAVS {
                break;
            }
            if let Some(vm) = views_guard.get(&(hkey, *view)) {
                push_unique_u64(&mut bound_uavs, opaque_texture_id(vm.tex_id));
            }
        }
        cap.push_skip_event(CapturedSkipEvent {
            class: skip.class,
            pso_ordinal: skip.pso_ordinal,
            reason: skip.reason,
            enclosing_pass_ordinal,
            submission_index,
            preceding_pass_ordinal,
            bound_uavs,
        });
    }
}

fn target_role(t: &CapturedTexture) -> &'static str {
    if t.is_presented {
        "presented"
    } else if t.is_depth {
        "depth"
    } else {
        match inspect_format_spec(t.format).map(|s| s.class) {
            Some(FormatClass::HdrFloat) => "hdr_color",
            Some(FormatClass::Integer) => "integer",
            _ => "color",
        }
    }
}

fn png_priority_key(t: &CapturedTexture) -> (u8, std::cmp::Reverse<u64>, u64) {
    let tier = if t.is_presented {
        0
    } else if t.is_depth {
        1
    } else if matches!(
        inspect_format_spec(t.format).map(|s| s.class),
        Some(FormatClass::HdrFloat | FormatClass::Integer)
    ) {
        // Packed lighting/radiance UAVs (integer or HDR float) share the HDR tier so they are
        // never starved by the `png_targets` cap behind LDR color targets.
        2
    } else {
        3
    };
    let area = u64::from(t.width).saturating_mul(u64::from(t.height));
    (tier, std::cmp::Reverse(area), opaque_texture_id(t.tex_id))
}

fn classify_copy_error(err: &gantry_host_api::GpuError) -> &'static str {
    match err {
        gantry_host_api::GpuError::InvalidArgument(msg) if msg.contains("not a copy source") => {
            "not_copy_source"
        }
        gantry_host_api::GpuError::InvalidArgument(msg) if msg.contains("one sample") => "msaa",
        gantry_host_api::GpuError::InvalidArgument(msg) if msg.contains("aspect") => {
            "unsupported_depth_aspect"
        }
        gantry_host_api::GpuError::Unsupported(msg) => msg,
        gantry_host_api::GpuError::OutOfMemory => "out_of_memory",
        gantry_host_api::GpuError::DeviceLost => "device_lost",
        _ => "copy_failed",
    }
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<(), &'static str> {
    let tmp_name = path
        .file_name()
        .map(|n| format!("{}.tmp", n.to_string_lossy()))
        .ok_or("invalid_filename")?;
    let tmp_path = path.with_file_name(tmp_name);
    std::fs::write(&tmp_path, bytes).map_err(|_| "write_tmp_failed")?;
    if std::fs::rename(&tmp_path, path).is_err() {
        // Windows rename may fail when destination already exists; fall back to replace.
        let _ = std::fs::remove_file(path);
        if std::fs::rename(&tmp_path, path).is_err() {
            let _ = std::fs::remove_file(&tmp_path);
            return Err("rename_failed");
        }
    }
    Ok(())
}

/// Decode up to [`MAX_BUFFER_READ_WORDS`] little-endian 32-bit words from `raw` into parallel
/// `u32`/`f32` vectors plus `nan_mask`/`inf_mask` bitmasks.
#[must_use]
pub(super) fn decode_buffer_words(raw: &[u8]) -> (Vec<u32>, Vec<f32>, u32, u32) {
    let word_count = (raw.len() / 4).min(MAX_BUFFER_READ_WORDS);
    let mut words_u32 = Vec::with_capacity(word_count);
    let mut words_f32 = Vec::with_capacity(word_count);
    let mut nan_mask = 0u32;
    let mut inf_mask = 0u32;
    for i in 0..word_count {
        let base = i * 4;
        let w = u32::from_le_bytes([raw[base], raw[base + 1], raw[base + 2], raw[base + 3]]);
        let f = f32::from_bits(w);
        if f.is_nan() {
            nan_mask |= 1u32 << i;
        } else if f.is_infinite() {
            inf_mask |= 1u32 << i;
        }
        words_u32.push(w);
        words_f32.push(f);
    }
    (words_u32, words_f32, nan_mask, inf_mask)
}

/// Resolve every unique watched `BufferView` in the **host-BDA** domain, copy up to 64 bytes
/// (4-byte aligned, bounded by `max_bytes`) via a one-shot `CommandListKind::Copy` command list,
/// decode words, and backfill `buffer_sample_index` on `slot_samples`.
fn finalize_buffer_samples(
    host: &Arc<dyn HostGpu>,
    hkey: usize,
    watched_views: &[(u64, u64)],
    slot_samples: &mut [DescriptorSlotSampleReport],
    max_bytes: u64,
    bytes_used: u64,
) -> (Vec<BufferSampleReport>, u64) {
    if watched_views.is_empty() {
        return (Vec::new(), 0);
    }
    let reg_buffers: Vec<(BufferId, u64, u64)> = registries()
        .buffers
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .filter(|&(&(hk, _), _)| hk == hkey)
        .map(|(&(_, bid), &(base_bda, size))| (bid, base_bda, size))
        .collect();

    struct PlannedRead {
        sample_idx: usize,
        buf_id: BufferId,
        src_offset: u64,
        byte_len: u64,
        dst_offset: u64,
    }

    let mut samples: Vec<BufferSampleReport> = Vec::with_capacity(watched_views.len());
    let mut index_by_view: HashMap<(u64, u64), usize> = HashMap::with_capacity(watched_views.len());
    let mut planned: Vec<PlannedRead> = Vec::new();
    let mut total_staging: u64 = 0;

    for &(address, bv_size) in watched_views.iter().take(MAX_BUFFER_SAMPLES) {
        let sample_idx = samples.len();
        index_by_view.insert((address, bv_size), sample_idx);

        // Find a registered live buffer whose host BDA range covers `address`, then re-verify
        // against `HostGpu::buffer_address` / `buffer_desc` strictly in the host-BDA domain.
        let mut resolved: Option<(BufferId, u64, u64, bool)> = None;
        for &(buf_id, reg_base, reg_size) in &reg_buffers {
            if address < reg_base || address >= reg_base.saturating_add(reg_size) {
                continue;
            }
            let Ok(live_base) = host.buffer_address(buf_id) else {
                continue;
            };
            if live_base == 0 {
                continue;
            }
            let Ok(live_desc) = host.buffer_desc(buf_id) else {
                continue;
            };
            let Some(offset) = address.checked_sub(live_base) else {
                continue;
            };
            if offset >= live_desc.size {
                continue;
            }
            let remaining = live_desc.size.saturating_sub(offset);
            resolved = Some((buf_id, offset, remaining, live_desc.usage.copy_source));
            break;
        }

        let Some((buf_id, src_offset, remaining, copy_source)) = resolved else {
            samples.push(BufferSampleReport {
                address,
                offset: 0,
                byte_len: 0,
                words_u32: Vec::new(),
                words_f32: Vec::new(),
                nan_mask: 0,
                inf_mask: 0,
                skip_reason: Some("buffer_unresolved"),
            });
            continue;
        };
        if !copy_source {
            samples.push(BufferSampleReport {
                address,
                offset: src_offset,
                byte_len: 0,
                words_u32: Vec::new(),
                words_f32: Vec::new(),
                nan_mask: 0,
                inf_mask: 0,
                skip_reason: Some("not_copy_source"),
            });
            continue;
        }
        let byte_len = MAX_BUFFER_READ_BYTES.min(remaining).min(bv_size) & !3;
        if byte_len == 0 {
            samples.push(BufferSampleReport {
                address,
                offset: src_offset,
                byte_len: 0,
                words_u32: Vec::new(),
                words_f32: Vec::new(),
                nan_mask: 0,
                inf_mask: 0,
                skip_reason: Some("zero_length"),
            });
            continue;
        }
        if bytes_used
            .saturating_add(total_staging)
            .saturating_add(byte_len)
            > max_bytes
        {
            samples.push(BufferSampleReport {
                address,
                offset: src_offset,
                byte_len: 0,
                words_u32: Vec::new(),
                words_f32: Vec::new(),
                nan_mask: 0,
                inf_mask: 0,
                skip_reason: Some("budget_exceeded"),
            });
            continue;
        }
        let dst_offset = total_staging;
        total_staging = total_staging.saturating_add(byte_len);
        samples.push(BufferSampleReport {
            address,
            offset: src_offset,
            byte_len,
            words_u32: Vec::new(),
            words_f32: Vec::new(),
            nan_mask: 0,
            inf_mask: 0,
            skip_reason: None,
        });
        planned.push(PlannedRead {
            sample_idx,
            buf_id,
            src_offset,
            byte_len,
            dst_offset,
        });
    }

    let mut charged: u64 = 0;
    if !planned.is_empty() {
        let _ = host.wait_idle();
        let staging_desc = BufferDesc::new(
            total_staging,
            BufferUsage {
                copy_dest: true,
                ..Default::default()
            },
        )
        .in_memory(MemoryClass::Readback);
        let fail_all = |samples: &mut [BufferSampleReport], reason: &'static str| {
            for p in &planned {
                samples[p.sample_idx].byte_len = 0;
                samples[p.sample_idx].skip_reason = Some(reason);
            }
        };
        let init = (|| {
            let staging = host.create_buffer(&staging_desc)?;
            let cmd = match host.create_command_list(CommandListKind::Copy) {
                Ok(c) => c,
                Err(e) => {
                    host.destroy_buffer(staging);
                    return Err(e);
                }
            };
            let fence = match host.create_fence(0) {
                Ok(f) => f,
                Err(e) => {
                    host.destroy_command_list(cmd);
                    host.destroy_buffer(staging);
                    return Err(e);
                }
            };
            Ok((staging, cmd, fence))
        })();

        match init {
            Err(_) => fail_all(&mut samples, "readback_init_failed"),
            Ok((staging, cmd, fence)) => {
                let mut recorded_ok: Vec<&PlannedRead> = Vec::with_capacity(planned.len());
                let begin_res = host.begin_command_list(cmd);
                if begin_res.is_ok() {
                    for p in &planned {
                        let copy = BufferCopy {
                            src: BufferRange::new(p.buf_id, p.src_offset, p.byte_len),
                            dst_buffer: staging,
                            dst_offset: p.dst_offset,
                        };
                        match host.copy_buffer(cmd, &copy) {
                            Ok(()) => recorded_ok.push(p),
                            Err(_) => {
                                samples[p.sample_idx].byte_len = 0;
                                samples[p.sample_idx].skip_reason = Some("copy_failed");
                            }
                        }
                    }
                    let end_res = host.end_command_list(cmd);
                    if end_res.is_ok() && !recorded_ok.is_empty() {
                        let cmds = [cmd];
                        let submit = SubmitDesc::new(&cmds).signalling(fence, 1);
                        if host.submit(&submit).is_ok() && host.wait_fence(fence, 1, None).is_ok() {
                            if let Ok(mut mapped) = host.map_buffer(staging, 0, total_staging) {
                                let mut buf = [0u8; MAX_BUFFER_READ_BYTES as usize];
                                for p in &recorded_ok {
                                    let len = p.byte_len as usize;
                                    if mapped.read(p.dst_offset, &mut buf[..len]).is_ok() {
                                        let (words_u32, words_f32, nan_mask, inf_mask) =
                                            decode_buffer_words(&buf[..len]);
                                        let s = &mut samples[p.sample_idx];
                                        s.words_u32 = words_u32;
                                        s.words_f32 = words_f32;
                                        s.nan_mask = nan_mask;
                                        s.inf_mask = inf_mask;
                                        charged = charged.saturating_add(p.byte_len);
                                    } else {
                                        samples[p.sample_idx].byte_len = 0;
                                        samples[p.sample_idx].skip_reason = Some("readback_failed");
                                    }
                                }
                                host.unmap_buffer(mapped);
                            } else {
                                for p in &recorded_ok {
                                    samples[p.sample_idx].byte_len = 0;
                                    samples[p.sample_idx].skip_reason = Some("readback_failed");
                                }
                            }
                        } else {
                            let _ = host.wait_idle();
                            for p in &recorded_ok {
                                samples[p.sample_idx].byte_len = 0;
                                samples[p.sample_idx].skip_reason = Some("readback_failed");
                            }
                        }
                    } else if end_res.is_err() {
                        for p in &recorded_ok {
                            samples[p.sample_idx].byte_len = 0;
                            samples[p.sample_idx].skip_reason = Some("readback_failed");
                        }
                    }
                } else {
                    fail_all(&mut samples, "readback_failed");
                }
                host.destroy_fence(fence);
                host.destroy_command_list(cmd);
                host.destroy_buffer(staging);
            }
        }
    }

    // Backfill `buffer_sample_index` on watched buffer descriptor-slot snapshots.
    for slot in slot_samples.iter_mut() {
        if slot.kind == "buffer"
            && let (Some(addr), Some(size)) = (slot.address, slot.size)
        {
            slot.buffer_sample_index = index_by_view.get(&(addr, size)).copied();
        }
    }

    (samples, charged)
}

/// Core end-of-frame capture finalization running strictly outside any active render pass.
fn finalize_capture(
    host: &Arc<dyn HostGpu>,
    config: &FrameInspectConfig,
    mut cap: ActiveCapture,
    end_frame: u64,
    presented_tex: Option<&Arc<ResourceInner>>,
) -> FrameInspectReport {
    let end_milestones = crate::trace::snapshot_gpu_execution_milestones();
    let skip_deltas = compute_skip_counter_deltas(cap.baseline_milestones, end_milestones);

    let hkey = host_key(host);
    if let Some(inner) = presented_tex
        && let ResourceHandle::Texture { id, .. } = inner.handle
    {
        let submission_index = cap.next_submission_index;
        let tref = cap.retain_texture_inner(hkey, id, inner, true, false);
        let oid = tref
            .as_ref()
            .map_or_else(|| opaque_texture_id(id), |t| t.tex_id);
        let _ = cap.push_pass(PassRecord {
            pass_ordinal: 0,
            kind: "present",
            submission_index,
            rtvs: Vec::new(),
            dsv: None,
            writes: Vec::new(),
            reads: vec![oid],
            viewport: None,
            scissor: None,
            depth_test: None,
            depth_write: None,
            blend0_enabled: None,
            write_mask0: None,
            pso_ordinal: None,
            pso_stage: None,
            draw_count: 0,
            indirect_count: 0,
            dispatch_count: 0,
            pso_draws: Vec::new(),
            pso_draws_truncated: false,
        });
    }

    let graph = build_producer_consumer_graph(&cap.passes);

    // Decode pass-boundary pre/post patches first: this waits for the frame's GPU work, then
    // releases every staging buffer. Their staging bytes were charged at registration.
    let (pass_boundary_samples, boundary_bytes, boundary_truncated) =
        finalize_boundary_samples(host, &mut cap.boundary);
    cap.truncated |= boundary_truncated;

    // Perform bounded host-BDA GPU buffer readbacks after boundary finalization's idle wait.
    let mut descriptor_slot_samples = cap.descriptor_slot_samples;
    let (buffer_samples, buffer_bytes) = finalize_buffer_samples(
        host,
        hkey,
        &cap.watched_buffer_views,
        &mut descriptor_slot_samples,
        config.max_bytes,
        boundary_bytes,
    );

    // Order targets belonging to the finalizing host deterministically:
    // presented -> depth -> largest HDR -> largest color.
    let mut ordered: Vec<CapturedTexture> = cap
        .retained_textures
        .into_values()
        .filter(|t| t.host_key == hkey)
        .collect();
    ordered.sort_by_key(png_priority_key);

    let out_dir = Path::new(&config.out_dir);
    let dir_ok = std::fs::create_dir_all(out_dir).is_ok();
    let mut readback = StagingReadback::new(Arc::clone(host)).ok();
    let mut bytes_used: u64 = boundary_bytes.saturating_add(buffer_bytes);
    let mut png_written: usize = 0;
    let mut png_attempted_ids: HashSet<(usize, TextureId)> = HashSet::new();
    let mut reports: Vec<TargetReport> = Vec::with_capacity(ordered.len());

    // Tier 1: sample 16x16 clamped diagnostic patches for every target texture.
    for target in &ordered {
        let oid = opaque_texture_id(target.tex_id);
        let role = target_role(target);
        let cur_state = target.inner.current_texture_state();

        if target.inner.desc.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
            reports.push(TargetReport {
                tex_id: oid,
                role,
                width: target.width,
                height: target.height,
                sample_count: target.sample_count,
                format: target.format,
                tracked_state: cur_state,
                skip_reason: Some("not_2d_texture"),
                patches: Vec::new(),
                depth_summary: None,
                integer_summary: None,
                png_file: None,
                png_skip_reason: Some("not_2d_texture"),
            });
            continue;
        }
        if target.sample_count > 1 {
            reports.push(TargetReport {
                tex_id: oid,
                role,
                width: target.width,
                height: target.height,
                sample_count: target.sample_count,
                format: target.format,
                tracked_state: cur_state,
                skip_reason: Some("msaa"),
                patches: Vec::new(),
                depth_summary: None,
                integer_summary: None,
                png_file: None,
                png_skip_reason: Some("msaa"),
            });
            continue;
        }
        let Some(spec) = inspect_format_spec(target.format) else {
            reports.push(TargetReport {
                tex_id: oid,
                role,
                width: target.width,
                height: target.height,
                sample_count: target.sample_count,
                format: target.format,
                tracked_state: cur_state,
                skip_reason: Some("unsupported_format"),
                patches: Vec::new(),
                depth_summary: None,
                integer_summary: None,
                png_file: None,
                png_skip_reason: Some("unsupported_format"),
            });
            continue;
        };

        let mut patches = Vec::with_capacity(4);
        let mut depth_patches = Vec::new();
        let mut integer_patches = Vec::new();
        let mut target_skip_reason: Option<&'static str> = None;

        for region in sample_patch_regions(target.width, target.height) {
            let Ok((_, _, slice_pitch)) = compute_readback_layout(
                region.extent.width,
                region.extent.height,
                spec.bytes_per_texel,
            ) else {
                patches.push(PatchSampleReport {
                    name: region.name,
                    offset: [region.offset.x, region.offset.y],
                    extent: [region.extent.width, region.extent.height],
                    stats: None,
                    skip_reason: Some("layout_overflow"),
                });
                continue;
            };
            if bytes_used.saturating_add(slice_pitch) > config.max_bytes {
                patches.push(PatchSampleReport {
                    name: region.name,
                    offset: [region.offset.x, region.offset.y],
                    extent: [region.extent.width, region.extent.height],
                    stats: None,
                    skip_reason: Some("budget_exceeded"),
                });
                continue;
            }
            let Some(rb) = readback.as_mut() else {
                target_skip_reason = Some("readback_init_failed");
                patches.push(PatchSampleReport {
                    name: region.name,
                    offset: [region.offset.x, region.offset.y],
                    extent: [region.extent.width, region.extent.height],
                    stats: None,
                    skip_reason: Some("readback_init_failed"),
                });
                continue;
            };

            let state_now = target.inner.current_texture_state();
            match rb.readback_subrect_raw(
                target.tex_id,
                region.offset,
                region.extent,
                target.format,
                spec.bytes_per_texel,
                spec.aspect,
                state_now,
            ) {
                Ok((raw, row_pitch)) => {
                    bytes_used = bytes_used.saturating_add(slice_pitch);
                    if state_now == ResourceState::Undefined {
                        target
                            .inner
                            .set_tracked_texture_state(ResourceState::Common);
                    }
                    match decode_region_stats(
                        &raw,
                        region.extent.width,
                        region.extent.height,
                        row_pitch as usize,
                        target.format,
                    ) {
                        Ok(stats) => {
                            match stats {
                                DecodedStats::Depth(ref ds) => depth_patches.push(ds.clone()),
                                DecodedStats::Integer(ref is) => integer_patches.push(is.clone()),
                                DecodedStats::Color(_) => {}
                            }
                            patches.push(PatchSampleReport {
                                name: region.name,
                                offset: [region.offset.x, region.offset.y],
                                extent: [region.extent.width, region.extent.height],
                                stats: Some(stats),
                                skip_reason: None,
                            });
                        }
                        Err(reason) => {
                            patches.push(PatchSampleReport {
                                name: region.name,
                                offset: [region.offset.x, region.offset.y],
                                extent: [region.extent.width, region.extent.height],
                                stats: None,
                                skip_reason: Some(reason),
                            });
                        }
                    }
                }
                Err(err) => {
                    let reason = classify_copy_error(&err);
                    target_skip_reason = Some(reason);
                    patches.push(PatchSampleReport {
                        name: region.name,
                        offset: [region.offset.x, region.offset.y],
                        extent: [region.extent.width, region.extent.height],
                        stats: None,
                        skip_reason: Some(reason),
                    });
                    // Stop probing additional patches on a texture rejected for usage/MSAA/aspect.
                    break;
                }
            }
        }

        let depth_refs: Vec<_> = depth_patches.iter().collect();
        let depth_summary = merge_depth_stats(&depth_refs);
        let integer_refs: Vec<_> = integer_patches.iter().collect();
        let integer_summary = merge_integer_stats(&integer_refs);

        reports.push(TargetReport {
            tex_id: oid,
            role,
            width: target.width,
            height: target.height,
            sample_count: target.sample_count,
            format: target.format,
            tracked_state: target.inner.current_texture_state(),
            skip_reason: target_skip_reason,
            patches,
            depth_summary,
            integer_summary,
            png_file: None,
            png_skip_reason: None,
        });
    }

    // Tier 2: selective full-resolution PNG exports strictly bounded by `max_bytes` and `png_targets`.
    for (idx, target) in ordered.iter().enumerate() {
        let rep = &mut reports[idx];
        if rep.skip_reason.is_some() {
            if rep.png_skip_reason.is_none() {
                rep.png_skip_reason = rep.skip_reason;
            }
            continue;
        }
        if !dir_ok {
            rep.png_skip_reason = Some("out_dir_unavailable");
            continue;
        }
        if png_written >= config.png_targets {
            rep.png_skip_reason = Some("png_target_limit");
            continue;
        }
        if !png_attempted_ids.insert((target.host_key, target.tex_id)) {
            continue;
        }
        let Some(spec) = inspect_format_spec(target.format) else {
            rep.png_skip_reason = Some("unsupported_format");
            continue;
        };
        let Ok((_, _, full_slice_pitch)) =
            compute_readback_layout(target.width, target.height, spec.bytes_per_texel)
        else {
            rep.png_skip_reason = Some("layout_overflow");
            continue;
        };
        let Some(est_png_bytes) =
            estimate_rgba_png_bytes(target.width as usize, target.height as usize)
        else {
            rep.png_skip_reason = Some("png_size_overflow");
            continue;
        };
        let total_needed = full_slice_pitch.saturating_add(est_png_bytes);
        if bytes_used.saturating_add(total_needed) > config.max_bytes {
            rep.png_skip_reason = Some("budget_exceeded");
            continue;
        }
        let Some(rb) = readback.as_mut() else {
            rep.png_skip_reason = Some("readback_init_failed");
            continue;
        };
        let state_now = target.inner.current_texture_state();
        let extent = gantry_host_api::command::Extent3::new(target.width, target.height, 1);
        match rb.readback_subrect_raw(
            target.tex_id,
            Offset3::ZERO,
            extent,
            target.format,
            spec.bytes_per_texel,
            spec.aspect,
            state_now,
        ) {
            Ok((raw, row_pitch)) => {
                bytes_used = bytes_used.saturating_add(full_slice_pitch);
                if state_now == ResourceState::Undefined {
                    target
                        .inner
                        .set_tracked_texture_state(ResourceState::Common);
                    rep.tracked_state = ResourceState::Common;
                }
                let mut integer_max_abs: Option<[u64; 4]> = None;
                let depth_range = if spec.class == FormatClass::Depth {
                    if let Ok(DecodedStats::Depth(full_depth)) = decode_region_stats(
                        &raw,
                        target.width,
                        target.height,
                        row_pitch as usize,
                        target.format,
                    ) {
                        let range = (full_depth.min_depth, full_depth.max_depth);
                        rep.depth_summary = Some(full_depth);
                        Some(range)
                    } else {
                        rep.depth_summary
                            .as_ref()
                            .map(|d| (d.min_depth, d.max_depth))
                    }
                } else {
                    None
                };
                if spec.class == FormatClass::Integer {
                    // Full-frame exact stats give the observed per-channel range for the log
                    // scale (mirrors the depth path) and replace the patch-merged summary.
                    integer_max_abs = if let Ok(DecodedStats::Integer(full)) = decode_region_stats(
                        &raw,
                        target.width,
                        target.height,
                        row_pitch as usize,
                        target.format,
                    ) {
                        let range = full.max_abs();
                        rep.integer_summary = Some(full);
                        Some(range)
                    } else {
                        rep.integer_summary.as_ref().map(IntegerStats::max_abs)
                    };
                }

                let rgba = match convert_raw_to_export_rgba8(
                    &raw,
                    target.width,
                    target.height,
                    row_pitch as usize,
                    target.format,
                    depth_range,
                    integer_max_abs,
                ) {
                    Ok(buf) => buf,
                    Err(reason) => {
                        rep.png_skip_reason = Some(reason);
                        continue;
                    }
                };
                let png_bytes =
                    match encode_rgba_png(target.width as usize, target.height as usize, &rgba) {
                        Ok(buf) => buf,
                        Err(reason) => {
                            rep.png_skip_reason = Some(reason);
                            continue;
                        }
                    };
                let png_len = png_bytes.len() as u64;
                if bytes_used.saturating_add(png_len) > config.max_bytes {
                    rep.png_skip_reason = Some("budget_exceeded");
                    continue;
                }
                let filename = format!(
                    "target_{:02}_{}_tex{}_{}.png",
                    png_written,
                    rep.role,
                    rep.tex_id,
                    format_token(target.format)
                );
                let out_path = out_dir.join(&filename);
                match write_file_atomic(&out_path, &png_bytes) {
                    Ok(()) => {
                        bytes_used = bytes_used.saturating_add(png_len);
                        png_written += 1;
                        rep.png_file = Some(filename);
                    }
                    Err(reason) => {
                        rep.png_skip_reason = Some(reason);
                    }
                }
            }
            Err(err) => {
                rep.png_skip_reason = Some(classify_copy_error(&err));
            }
        }
    }

    drop(readback);

    let report = FrameInspectReport {
        start_frame: cap.start_frame,
        end_frame,
        truncated: cap.truncated,
        bytes_used,
        max_bytes: config.max_bytes,
        png_targets_limit: config.png_targets,
        png_exports_written: png_written,
        skip_deltas,
        skip_events: cap.skip_events,
        passes: cap.passes,
        graph,
        targets: reports,
        pass_boundary_samples,
        descriptor_slot_samples,
        buffer_samples,
    };

    if dir_ok {
        let json = serialize_report_json(&report);
        let _ = write_file_atomic(&out_dir.join("frame_inspect.json"), json.as_bytes());
    }

    if let Some(regs) = REGISTRIES.get() {
        #[cfg(not(test))]
        regs.clear();
        #[cfg(test)]
        regs.clear_host(hkey);
    }
    report
}

fn emit_inspect_line(line: &str) {
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

/// Shared present-boundary hook invoked alongside `renderdoc::notify_frame_presented` in both
/// `CommandQueueState::present_resource` and DXGI `swap_chain_present`.
///
/// Fast path when `Off` or `Done` is a single relaxed atomic load.
#[inline]
pub(crate) fn notify_frame_presented(
    host: &Arc<dyn HostGpu>,
    frame_index: u64,
    presented_tex: Option<&Arc<ResourceInner>>,
    sink: Option<&FrameSink>,
) {
    let p = PHASE.load(Ordering::Relaxed);
    if p == PHASE_OFF || p == PHASE_DONE {
        return;
    }
    let Some(config) = inspect_config() else {
        return;
    };
    on_frame_presented(host, config, frame_index, presented_tex, sink);
}

fn on_frame_presented(
    host: &Arc<dyn HostGpu>,
    config: &FrameInspectConfig,
    frame_index: u64,
    presented_tex: Option<&Arc<ResourceInner>>,
    sink: Option<&FrameSink>,
) {
    let op_guard = INSPECT_OP_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let action = {
        let mut st = STATE.lock().unwrap_or_else(|p| p.into_inner());
        st.step(frame_index, config, || {
            config
                .trigger_file
                .as_deref()
                .is_some_and(consume_trigger_file)
        })
    };
    match action {
        MachineAction::None => {
            if let Some(inner) = presented_tex
                && let ResourceHandle::Texture { id, .. } = inner.handle
            {
                insert_texture_entry(host, id, inner, true);
            }
        }
        MachineAction::Start { frame_index } => {
            if let Some(inner) = presented_tex
                && let ResourceHandle::Texture { id, .. } = inner.handle
            {
                insert_texture_entry(host, id, inner, true);
            }
            let baseline = crate::trace::snapshot_gpu_execution_milestones();
            let mut active = ActiveCapture::new(frame_index.saturating_add(1), baseline);
            active.set_watches(config);
            *ACTIVE_CAPTURE.lock().unwrap_or_else(|p| p.into_inner()) = Some(active);
            PHASE.store(PHASE_CAPTURING, Ordering::Release);
            drop(op_guard);
            emit_inspect_line(&format!(
                "[nyxia-d3d12] frame_inspect action=start frame_index={frame_index}"
            ));
        }
        MachineAction::Finish {
            start_frame: _,
            end_frame,
        } => {
            PHASE.store(PHASE_DONE, Ordering::Release);
            let cap = ACTIVE_CAPTURE
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .take();
            // Release INSPECT_OP_LOCK before GPU readback wait_fence and PNG/JSON file I/O
            // so concurrent present threads never stall behind capture finalization.
            drop(op_guard);
            if let Some(cap) = cap {
                let report = finalize_capture(host, config, cap, end_frame, presented_tex);
                emit_inspect_line(&format!(
                    "[nyxia-d3d12] frame_inspect action=done start_frame={} end_frame={} passes={} targets={} pngs={} bytes_used={} max_bytes={} truncated={}",
                    report.start_frame,
                    report.end_frame,
                    report.passes.len(),
                    report.targets.len(),
                    report.png_exports_written,
                    report.bytes_used,
                    report.max_bytes,
                    report.truncated,
                ));
            }
            if config.exit_after_capture
                && let Some(s) = sink
            {
                s.request_stop();
            }
        }
    }
}
