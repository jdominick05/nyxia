//! Environment configuration parsing and capture caps for frame inspection.

/// Default hard memory ceiling across staging buffers and encoded PNG bytes (64 MiB).
pub const DEFAULT_MAX_BYTES: u64 = 64 * 1024 * 1024;

/// Default maximum selective full-resolution PNG exports per captured frame.
pub const DEFAULT_PNG_TARGETS: usize = 8;

/// Maximum number of timeline pass/action records captured before setting `truncated = true`.
pub(super) const MAX_CAPTURED_PASSES: usize = 4096;

/// Maximum number of inspector-local skip events captured before setting `truncated = true`.
pub(super) const MAX_CAPTURED_SKIP_EVENTS: usize = 4096;

/// Maximum distinct texture IDs accepted by `NYXIA_FRAME_INSPECT_WATCH_TEX_IDS`.
pub(crate) const MAX_WATCH_TEX_IDS: usize = 16;

/// Maximum distinct `param:slot` pairs accepted by `NYXIA_FRAME_INSPECT_WATCH_DESC_SLOTS`.
pub(crate) const MAX_WATCH_DESC_SLOTS: usize = 16;

/// Maximum distinct PSO ordinals accepted by `NYXIA_FRAME_INSPECT_WATCH_PSOS`.
pub(crate) const MAX_WATCH_PSOS: usize = 32;

/// Maximum descriptor-slot snapshot records retained per captured frame.
pub(super) const MAX_DESCRIPTOR_SLOT_SAMPLES: usize = 4096;

/// Maximum unique watched `BufferView` readbacks performed per captured frame.
pub(crate) const MAX_BUFFER_SAMPLES: usize = 64;

/// Maximum indirect draw argument captures retained per captured frame (`#929`).
pub(crate) const MAX_INDIRECT_ARG_CAPTURES: usize = 64;

/// Maximum indirect argument tuples decoded per individual capture before truncating (`#929`).
pub(crate) const MAX_INDIRECT_TUPLES_PER_CAPTURE: u32 = 64;

/// Maximum bytes copied from any single watched buffer view (rounded down to 4 bytes).
pub(crate) const MAX_BUFFER_READ_BYTES: u64 = 64;

/// Maximum 32-bit words decoded per buffer readback sample (`MAX_BUFFER_READ_BYTES / 4`).
pub(super) const MAX_BUFFER_READ_WORDS: usize = 16;

/// Maximum number of distinct textures strongly retained during one captured frame.
pub(super) const MAX_RETAINED_TEXTURES: usize = 512;

/// Maximum distinct texture IDs recorded in each of `reads` / `writes` for one compute pass.
pub(super) const MAX_COMPUTE_BINDING_IDS: usize = 64;

/// Maximum descriptor slots inspected in any single descriptor-table range.
pub(super) const MAX_SCANNED_SLOTS_PER_RANGE: usize = 4096;

/// Maximum descriptor slots inspected for one compute binding resolution (all tables combined).
pub(super) const MAX_SCANNED_SLOTS_PER_RESOLUTION: usize = 16_384;

/// Maximum entries retained in each weak metadata registry while `Armed` or `Capturing`.
pub(super) const MAX_METADATA_REGISTRY_ENTRIES: usize = 131_072;

/// Parsed environment configuration controlling opt-in native frame inspection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FrameInspectConfig {
    pub(crate) out_dir: String,
    pub(crate) trigger_file: Option<String>,
    pub(crate) trigger_frame: Option<u64>,
    /// Optional rendering-milestone trigger: arm capture `N` presented frames after first 3D
    /// rendering (draws, mesh draws, compute dispatches, or recorded indirect draws/dispatches)
    /// is observed (`0` triggers immediately on the first present once 3D is observed).
    pub(crate) trigger_after_3d_frames: Option<u64>,
    /// Optional RT-milestone trigger: arm capture `N` presented frames after first RT activity
    /// (RT builder/traversal timestamps, `diag_psb_uma_admitted`, `diag_shadow_admitted`, or
    /// `bvh_validation.subranges_checked`) is observed (`0` triggers immediately on that present).
    pub(crate) trigger_after_rt_frames: Option<u64>,
    /// Optional RT traversal-milestone trigger: arm capture `N` presented frames after the first
    /// admitted `rt_bvh_traversal` dispatch (`observed_rt_bvh_traversal_dispatches() > 0 ||
    /// rt_timestamps.traversal_dispatches > 0`) is observed, ignoring builder-only (`rt_va_builder`)
    /// activity (`0` triggers immediately on that present).
    pub(crate) trigger_after_rt_traversal_frames: Option<u64>,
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
/// (`NYXIA_FRAME_INSPECT_TRIGGER_FILE`, `NYXIA_FRAME_INSPECT_FRAME`,
/// `NYXIA_FRAME_INSPECT_TRIGGER_AFTER_3D_FRAMES`,
/// `NYXIA_FRAME_INSPECT_TRIGGER_AFTER_RT_FRAMES`, or
/// `NYXIA_FRAME_INSPECT_TRIGGER_AFTER_RT_TRAVERSAL_FRAMES`).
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
    let trigger_after_3d_frames = get_env("NYXIA_FRAME_INSPECT_TRIGGER_AFTER_3D_FRAMES")
        .and_then(|v| v.trim().parse::<u64>().ok());
    let trigger_after_rt_frames = get_env("NYXIA_FRAME_INSPECT_TRIGGER_AFTER_RT_FRAMES")
        .and_then(|v| v.trim().parse::<u64>().ok());
    let trigger_after_rt_traversal_frames =
        get_env("NYXIA_FRAME_INSPECT_TRIGGER_AFTER_RT_TRAVERSAL_FRAMES")
            .and_then(|v| v.trim().parse::<u64>().ok());

    if trigger_file.is_none()
        && trigger_frame.is_none()
        && trigger_after_3d_frames.is_none()
        && trigger_after_rt_frames.is_none()
        && trigger_after_rt_traversal_frames.is_none()
    {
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
        trigger_after_3d_frames,
        trigger_after_rt_frames,
        trigger_after_rt_traversal_frames,
        max_bytes,
        png_targets,
        exit_after_capture,
        watch_tex_ids,
        watch_desc_slots,
        watch_psos,
    })
}
