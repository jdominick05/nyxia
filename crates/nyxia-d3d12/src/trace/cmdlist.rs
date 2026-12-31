//! Command-list draw, dispatch, barrier, copy, binding, and UMA diagnostic traces.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use gantry_host_api::resource::ResourceState;

use super::depth_uav::resource_state_name;
use super::{
    d3d12_trace_enabled, opaque_texture_id, should_trace_sampled_ordinal,
    take_sampled_trace_ordinal, take_saturating_trace_budget,
};

/// Per-category cap for command-list diagnostic trace lines.
pub(super) const CMDLIST_TRACE_CAP: u32 = 16;

/// Pure formatter for a rejected draw call trace line.
#[must_use]
pub fn format_cmdlist_draw_rejected_trace(kind: &'static str, reason: &'static str) -> String {
    format!("[nyxia-d3d12] cmdlist_draw_rejected kind={kind} reason={reason}")
}

/// Emit one rejected draw call trace line (capped at 16 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_draw_rejected(kind: &'static str, reason: &'static str) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= CMDLIST_TRACE_CAP {
        return;
    }
    eprintln!("{}", format_cmdlist_draw_rejected_trace(kind, reason));
}

/// Pure formatter for a rejected compute dispatch trace line.
#[must_use]
pub fn format_cmdlist_dispatch_rejected_trace(reason: &'static str) -> String {
    format!("[nyxia-d3d12] cmdlist_dispatch_rejected reason={reason}")
}

/// Emit one rejected compute dispatch trace line (capped at 16 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_dispatch_rejected(reason: &'static str) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= CMDLIST_TRACE_CAP {
        return;
    }
    eprintln!("{}", format_cmdlist_dispatch_rejected_trace(reason));
}

/// Process-wide cap for `inline_va_dispatch_skipped` trace lines.
pub const INLINE_VA_DISPATCH_SKIPPED_TRACE_CAP: u32 = 32;

/// Pure single-line, address-free formatter for a compute dispatch skipped by the
/// inline-upload raw-VA compute guard.
///
/// Emits only scalar counts and group dimensions; never formats guest addresses,
/// pointers, or host paths.
#[must_use]
pub fn format_inline_va_dispatch_skipped_trace(
    groups_x: u32,
    groups_y: u32,
    groups_z: u32,
    inline_blocks: u32,
    root_descriptors: u8,
    root_constants: u8,
) -> String {
    format!(
        "[nyxia-d3d12] inline_va_dispatch_skipped groups={groups_x}x{groups_y}x{groups_z} inline_blocks={inline_blocks} root_descs={root_descriptors} root_consts={root_constants}"
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_inline_va_dispatch_skipped_with(
    budget: &AtomicU32,
    cap: u32,
    groups_x: u32,
    groups_y: u32,
    groups_z: u32,
    inline_blocks: u32,
    root_descriptors: u8,
    root_constants: u8,
    emit: impl FnOnce(String),
) -> bool {
    if !take_saturating_trace_budget(budget, cap) {
        return false;
    }
    emit(format_inline_va_dispatch_skipped_trace(
        groups_x,
        groups_y,
        groups_z,
        inline_blocks,
        root_descriptors,
        root_constants,
    ));
    true
}

/// Emit one capped, address-free `inline_va_dispatch_skipped` trace line when
/// `NYXIA_TRACE_D3D12` is enabled (first [`INLINE_VA_DISPATCH_SKIPPED_TRACE_CAP`]
/// occurrences per process).
///
/// The disabled path returns immediately before formatting, touching atomics, or allocating.
pub fn trace_inline_va_dispatch_skipped(
    groups_x: u32,
    groups_y: u32,
    groups_z: u32,
    inline_blocks: u32,
    root_descriptors: u8,
    root_constants: u8,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    let _ = emit_inline_va_dispatch_skipped_with(
        &EMITTED,
        INLINE_VA_DISPATCH_SKIPPED_TRACE_CAP,
        groups_x,
        groups_y,
        groups_z,
        inline_blocks,
        root_descriptors,
        root_constants,
        |line| eprintln!("{line}"),
    );
}

/// Process-wide cap for `rt_stage_gated_dispatch_skipped` trace lines.
pub const RT_STAGE_GATED_DISPATCH_SKIPPED_TRACE_CAP: u32 = 32;

/// Emit one capped, address-free `rt_stage_gated_dispatch_skipped` trace line when
/// `NYXIA_TRACE_D3D12` is enabled.
pub fn trace_rt_stage_gated_dispatch_skipped(
    op: &'static str,
    rt_kind: &'static str,
    reason: &'static str,
    pso_hash: &str,
    groups_x: u32,
    groups_y: u32,
    groups_z: u32,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, RT_STAGE_GATED_DISPATCH_SKIPPED_TRACE_CAP) {
        return;
    }
    eprintln!(
        "[nyxia-d3d12] rt_stage_gated_dispatch_skipped op={op} rt_kind={rt_kind} reason={reason} pso_hash={pso_hash} groups={groups_x}x{groups_y}x{groups_z}"
    );
}

/// Process-wide cap for `inline_va_draw_skipped` trace lines.
pub const INLINE_VA_DRAW_SKIPPED_TRACE_CAP: u32 = 32;

/// Pure single-line, address-free formatter for a graphics draw skipped by the
/// Xbox unrooted-BDA graphics guard.
///
/// Emits only static op labels and scalar counts; never formats guest addresses,
/// pointers, or host paths.
#[must_use]
pub fn format_inline_va_draw_skipped_trace(
    op: &'static str,
    count: u32,
    instances: u32,
    inline_blocks: u32,
    root_descriptors: u8,
    root_constants: u8,
) -> String {
    format!(
        "[nyxia-d3d12] inline_va_draw_skipped op={op} count={count} instances={instances} inline_blocks={inline_blocks} root_descs={root_descriptors} root_consts={root_constants}"
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_inline_va_draw_skipped_with(
    budget: &AtomicU32,
    cap: u32,
    op: &'static str,
    count: u32,
    instances: u32,
    inline_blocks: u32,
    root_descriptors: u8,
    root_constants: u8,
    emit: impl FnOnce(String),
) -> bool {
    if !take_saturating_trace_budget(budget, cap) {
        return false;
    }
    emit(format_inline_va_draw_skipped_trace(
        op,
        count,
        instances,
        inline_blocks,
        root_descriptors,
        root_constants,
    ));
    true
}

/// Emit one capped, address-free `inline_va_draw_skipped` trace line when
/// `NYXIA_TRACE_D3D12` is enabled (first [`INLINE_VA_DRAW_SKIPPED_TRACE_CAP`]
/// occurrences per process).
///
/// The disabled path returns immediately before formatting, touching atomics, or allocating.
pub fn trace_inline_va_draw_skipped(
    op: &'static str,
    count: u32,
    instances: u32,
    inline_blocks: u32,
    root_descriptors: u8,
    root_constants: u8,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    let _ = emit_inline_va_draw_skipped_with(
        &EMITTED,
        INLINE_VA_DRAW_SKIPPED_TRACE_CAP,
        op,
        count,
        instances,
        inline_blocks,
        root_descriptors,
        root_constants,
        |line| eprintln!("{line}"),
    );
}

/// Process-wide cap for `unbounded_psb_bitcast_dispatch_skipped` trace lines.
pub const UNBOUNDED_PSB_BITCAST_DISPATCH_SKIPPED_TRACE_CAP: u32 = 32;

/// Pure single-line, address-free formatter for a compute dispatch skipped by the
/// Xbox unbounded `OpBitcast -> PhysicalStorageBuffer` guard.
///
/// Emits only scalar counts and group dimensions; never formats guest addresses,
/// pointers, or host paths.
#[must_use]
pub fn format_unbounded_psb_bitcast_dispatch_skipped_trace(
    groups_x: u32,
    groups_y: u32,
    groups_z: u32,
    root_descriptors: u8,
    root_constants: u8,
) -> String {
    format!(
        "[nyxia-d3d12] unbounded_psb_bitcast_dispatch_skipped groups={groups_x}x{groups_y}x{groups_z} root_descs={root_descriptors} root_consts={root_constants}"
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_unbounded_psb_bitcast_dispatch_skipped_with(
    budget: &AtomicU32,
    cap: u32,
    groups_x: u32,
    groups_y: u32,
    groups_z: u32,
    root_descriptors: u8,
    root_constants: u8,
    emit: impl FnOnce(String),
) -> bool {
    if !take_saturating_trace_budget(budget, cap) {
        return false;
    }
    emit(format_unbounded_psb_bitcast_dispatch_skipped_trace(
        groups_x,
        groups_y,
        groups_z,
        root_descriptors,
        root_constants,
    ));
    true
}

/// Emit one capped, address-free `unbounded_psb_bitcast_dispatch_skipped` trace line when
/// `NYXIA_TRACE_D3D12` is enabled (first [`UNBOUNDED_PSB_BITCAST_DISPATCH_SKIPPED_TRACE_CAP`]
/// occurrences per process).
///
/// The disabled path returns immediately before formatting, touching atomics, or allocating.
pub fn trace_unbounded_psb_bitcast_dispatch_skipped(
    groups_x: u32,
    groups_y: u32,
    groups_z: u32,
    root_descriptors: u8,
    root_constants: u8,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    let _ = emit_unbounded_psb_bitcast_dispatch_skipped_with(
        &EMITTED,
        UNBOUNDED_PSB_BITCAST_DISPATCH_SKIPPED_TRACE_CAP,
        groups_x,
        groups_y,
        groups_z,
        root_descriptors,
        root_constants,
        |line| eprintln!("{line}"),
    );
}

/// Process-wide cap for `unbounded_psb_bitcast_draw_skipped` trace lines.
pub const UNBOUNDED_PSB_BITCAST_DRAW_SKIPPED_TRACE_CAP: u32 = 32;

/// Pure single-line, address-free formatter for a graphics draw skipped by the
/// Xbox unbounded `OpBitcast -> PhysicalStorageBuffer` guard.
///
/// Emits only static op labels and scalar counts; never formats guest addresses,
/// pointers, or host paths.
#[must_use]
pub fn format_unbounded_psb_bitcast_draw_skipped_trace(
    op: &'static str,
    count: u32,
    instances: u32,
    root_descriptors: u8,
    root_constants: u8,
) -> String {
    format!(
        "[nyxia-d3d12] unbounded_psb_bitcast_draw_skipped op={op} count={count} instances={instances} root_descs={root_descriptors} root_consts={root_constants}"
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_unbounded_psb_bitcast_draw_skipped_with(
    budget: &AtomicU32,
    cap: u32,
    op: &'static str,
    count: u32,
    instances: u32,
    root_descriptors: u8,
    root_constants: u8,
    emit: impl FnOnce(String),
) -> bool {
    if !take_saturating_trace_budget(budget, cap) {
        return false;
    }
    emit(format_unbounded_psb_bitcast_draw_skipped_trace(
        op,
        count,
        instances,
        root_descriptors,
        root_constants,
    ));
    true
}

/// Emit one capped, address-free `unbounded_psb_bitcast_draw_skipped` trace line when
/// `NYXIA_TRACE_D3D12` is enabled (first [`UNBOUNDED_PSB_BITCAST_DRAW_SKIPPED_TRACE_CAP`]
/// occurrences per process).
///
/// The disabled path returns immediately before formatting, touching atomics, or allocating.
pub fn trace_unbounded_psb_bitcast_draw_skipped(
    op: &'static str,
    count: u32,
    instances: u32,
    root_descriptors: u8,
    root_constants: u8,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    let _ = emit_unbounded_psb_bitcast_draw_skipped_with(
        &EMITTED,
        UNBOUNDED_PSB_BITCAST_DRAW_SKIPPED_TRACE_CAP,
        op,
        count,
        instances,
        root_descriptors,
        root_constants,
        |line| eprintln!("{line}"),
    );
}

/// Pure formatter for an `ExecuteIndirect` call trace line.
#[must_use]
pub fn format_cmdlist_execute_indirect_trace(
    max_command_count: u32,
    has_count_buffer: bool,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_execute_indirect max_command_count={max_command_count} has_count_buffer={has_count_buffer}"
    )
}

/// Emit one `ExecuteIndirect` call trace line (capped at 16 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_execute_indirect(max_command_count: u32, has_count_buffer: bool) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= CMDLIST_TRACE_CAP {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_execute_indirect_trace(max_command_count, has_count_buffer)
    );
}

static CMDLIST_LIFECYCLE_ERROR_EMITTED: AtomicU32 = AtomicU32::new(0);

/// Pure formatter for a command-list lifecycle (`Close`/`Reset`) error trace line.
#[must_use]
pub fn format_cmdlist_lifecycle_error_trace(op: &'static str, reason: &'static str) -> String {
    format!("[nyxia-d3d12] cmdlist_lifecycle_error op={op} reason={reason}")
}

/// Pure formatter for a command-list lifecycle (`Close`/`Reset`) error trace line with an
/// optional originating command-list operation label (`first_op`).
///
/// Accepts only static tokens; never formats pointers, guest addresses, or paths.
#[must_use]
pub fn format_cmdlist_lifecycle_error_with_first_op_trace(
    op: &'static str,
    reason: &'static str,
    first_op: Option<&'static str>,
) -> String {
    match first_op {
        Some(src_op) => {
            format!(
                "[nyxia-d3d12] cmdlist_lifecycle_error op={op} reason={reason} first_op={src_op}"
            )
        }
        None => format_cmdlist_lifecycle_error_trace(op, reason),
    }
}

/// Say that a command list could not be closed, and which call broke it. The title drops such a
/// list, so everything it drew is missing: this is said without tracing too, for the first
/// [`CMDLIST_TRACE_CAP`] lists and then for every thousandth.
pub fn report_failed_close(error: &gantry_host_api::GpuError, first_op: Option<&'static str>) {
    static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nth = FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if nth <= u64::from(CMDLIST_TRACE_CAP) || nth.is_multiple_of(1000) {
        eprintln!(
            "[nyxia-d3d12] command list {nth} could not be closed: {} failed with {error:?}",
            first_op.unwrap_or("a call")
        );
    }
}

/// Emit one command-list lifecycle error trace line (capped at 16 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_lifecycle_error(op: &'static str, reason: &'static str) {
    trace_cmdlist_lifecycle_error_with_first_op(op, reason, None);
}

/// Emit one command-list lifecycle error trace line with optional `first_op` attribution
/// (sharing the 16-line process-wide cap with [`trace_cmdlist_lifecycle_error`]).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_lifecycle_error_with_first_op(
    op: &'static str,
    reason: &'static str,
    first_op: Option<&'static str>,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    if !take_saturating_trace_budget(&CMDLIST_LIFECYCLE_ERROR_EMITTED, CMDLIST_TRACE_CAP) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_lifecycle_error_with_first_op_trace(op, reason, first_op)
    );
}

/// Pure formatter for a render-target lifecycle event trace line.
#[must_use]
pub fn format_cmdlist_rt_event_trace(
    op: &'static str,
    count: u32,
    has_dsv: bool,
    rtv0_tex: Option<gantry_host_api::TextureId>,
) -> String {
    match rtv0_tex {
        Some(id) => format!(
            "[nyxia-d3d12] cmdlist_rt_event op={op} count={count} has_dsv={has_dsv} rtv0_tex={}",
            opaque_texture_id(id)
        ),
        None => format!(
            "[nyxia-d3d12] cmdlist_rt_event op={op} count={count} has_dsv={has_dsv} rtv0_tex=none"
        ),
    }
}

/// Steady-state sample windows for `cmdlist_rt_event` and `cmdlist_clear_rt_color`.
pub(super) const CMDLIST_RT_SAMPLE_WINDOWS: &[(u64, u64)] = &[(500, 508), (2000, 2008)];

/// Inclusive end of the final steady-state window in [`CMDLIST_RT_SAMPLE_WINDOWS`].
pub(super) const CMDLIST_RT_MAX_SAMPLE_ORDINAL: u64 = 2008;

/// Steady-state sample windows for `cmdlist_draw`.
pub(crate) const CMDLIST_DRAW_DIAG_SAMPLE_WINDOWS: &[(u64, u64)] =
    &[(1000, 1016), (5000, 5016), (15000, 15016)];

/// Total `cmdlist_draw` budget across the initial window (64) and steady-state windows (3 * 17).
pub(super) const MAX_CMDLIST_DRAW_DIAG_TOTAL_LINES: u32 =
    MAX_CMDLIST_DRAW_DIAG_LINES as u32 + 17 * 3;

/// Process-wide cap on accepted compute dispatch diagnostic trace lines in the initial window.
pub(crate) const MAX_CMDLIST_DISPATCH_DIAG_LINES: usize = 16;

/// Steady-state sample windows for `cmdlist_dispatch`.
pub(crate) const CMDLIST_DISPATCH_DIAG_SAMPLE_WINDOWS: &[(u64, u64)] = &[(500, 508), (1500, 1508)];

/// Total `cmdlist_dispatch` budget across the initial window (16) and steady-state windows (2 * 9).
pub(super) const MAX_CMDLIST_DISPATCH_DIAG_TOTAL_LINES: u32 =
    MAX_CMDLIST_DISPATCH_DIAG_LINES as u32 + 9 * 2;

/// Process-wide cap on `uma_overlap_fallback` trace lines.
pub(crate) const MAX_UMA_OVERLAP_FALLBACK_TRACE_LINES: u32 = 32;

/// Emit one render-target lifecycle event trace line for the initial window (`0..16`) and bounded
/// steady-state sample windows (`500..=508`, `2000..=2008`).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_rt_event(
    op: &'static str,
    count: u32,
    has_dsv: bool,
    rtv0_tex: Option<gantry_host_api::TextureId>,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static ORDINAL: AtomicU64 = AtomicU64::new(0);
    if !take_sampled_trace_ordinal(
        &ORDINAL,
        u64::from(CMDLIST_TRACE_CAP),
        CMDLIST_RT_SAMPLE_WINDOWS,
        CMDLIST_RT_MAX_SAMPLE_ORDINAL,
    ) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_rt_event_trace(op, count, has_dsv, rtv0_tex)
    );
}

/// Initial window cap for sampled `cmdlist_copy` and `cmdlist_barrier_tex` traces.
const CMDLIST_COPY_BARRIER_TRACE_CAP: u64 = 16;

/// Steady-state sample windows for `cmdlist_copy` and `cmdlist_barrier_tex`.
const CMDLIST_COPY_BARRIER_SAMPLE_WINDOWS: &[(u64, u64)] = &[(500, 508)];

/// Inclusive end of [`CMDLIST_COPY_BARRIER_SAMPLE_WINDOWS`].
const CMDLIST_COPY_BARRIER_MAX_SAMPLE_ORDINAL: u64 = 508;

/// Process-wide cap on `cmdlist_set_pso_null` trace lines.
pub(crate) const MAX_CMDLIST_SET_PSO_NULL_TRACE_LINES: u32 = 16;

/// Process-wide cap on per-stub command-list trace lines (`ExecuteBundle`, `SetPredication`).
pub(crate) const MAX_CMDLIST_STUB_TRACE_LINES: u32 = 8;

/// Pure formatter for a privacy-safe `cmdlist_copy` trace line.
#[must_use]
pub(crate) fn format_cmdlist_copy_trace(
    op: &'static str,
    kind: &'static str,
    src_id: u64,
    dst_id: u64,
    width: u64,
    height: u32,
    depth: u32,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_copy op={op} kind={kind} src_id={src_id} dst_id={dst_id} dims={width}x{height}x{depth}"
    )
}

pub(super) fn emit_cmdlist_copy_trace_with(
    ordinal: &AtomicU64,
    op: &'static str,
    kind: &'static str,
    src_id: u64,
    dst_id: u64,
    width: u64,
    height: u32,
    depth: u32,
    emit: impl FnOnce(String),
) {
    if !take_sampled_trace_ordinal(
        ordinal,
        CMDLIST_COPY_BARRIER_TRACE_CAP,
        CMDLIST_COPY_BARRIER_SAMPLE_WINDOWS,
        CMDLIST_COPY_BARRIER_MAX_SAMPLE_ORDINAL,
    ) {
        return;
    }
    emit(format_cmdlist_copy_trace(
        op, kind, src_id, dst_id, width, height, depth,
    ));
}

/// Emit one sampled `cmdlist_copy` trace line for `0..16` and `500..=508`.
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_copy(
    op: &'static str,
    kind: &'static str,
    src_id: u64,
    dst_id: u64,
    width: u64,
    height: u32,
    depth: u32,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static ORDINAL: AtomicU64 = AtomicU64::new(0);
    emit_cmdlist_copy_trace_with(
        &ORDINAL,
        op,
        kind,
        src_id,
        dst_id,
        width,
        height,
        depth,
        |l| {
            eprintln!("{l}");
        },
    );
}

/// Pure formatter for a privacy-safe `cmdlist_set_pso_null` trace line.
#[must_use]
pub(crate) fn format_cmdlist_set_pso_null_trace(is_null: bool) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_set_pso_null reason={}",
        if is_null { "null" } else { "non_live" }
    )
}

pub(super) fn emit_cmdlist_set_pso_null_with(
    counter: &AtomicU32,
    is_null: bool,
    emit: impl FnOnce(String),
) {
    if !take_saturating_trace_budget(counter, MAX_CMDLIST_SET_PSO_NULL_TRACE_LINES) {
        return;
    }
    emit(format_cmdlist_set_pso_null_trace(is_null));
}

/// Emit one `cmdlist_set_pso_null` trace line (capped at 16 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_set_pso_null(is_null: bool) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    emit_cmdlist_set_pso_null_with(&EMITTED, is_null, |l| eprintln!("{l}"));
}

/// Pure formatter for a privacy-safe `cmdlist_stub` trace line.
#[must_use]
pub(crate) fn format_cmdlist_stub_trace(op: &'static str) -> String {
    format!("[nyxia-d3d12] cmdlist_stub op={op}")
}

pub(super) fn emit_cmdlist_stub_with(
    counter: &AtomicU32,
    op: &'static str,
    emit: impl FnOnce(String),
) {
    if !take_saturating_trace_budget(counter, MAX_CMDLIST_STUB_TRACE_LINES) {
        return;
    }
    emit(format_cmdlist_stub_trace(op));
}

/// Emit one `cmdlist_stub` trace line for `ExecuteBundle` (capped at 8 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_stub_execute_bundle() {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    emit_cmdlist_stub_with(&EMITTED, "ExecuteBundle", |l| eprintln!("{l}"));
}

/// Emit one `cmdlist_stub` trace line for `SetPredication` (capped at 8 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_stub_set_predication() {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    emit_cmdlist_stub_with(&EMITTED, "SetPredication", |l| eprintln!("{l}"));
}

/// Pure formatter for a privacy-safe one-shot `diag_rtv_readback` trace line.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(crate) fn format_diag_rtv_readback_trace(
    frame: u64,
    tex_id: gantry_host_api::TextureId,
    width: u32,
    height: u32,
    format: gantry_host_api::resource::Format,
    state: ResourceState,
    max_rgb: u8,
    max_alpha: u8,
    nonzero_px: u64,
) -> String {
    format!(
        "[nyxia-d3d12] diag_rtv_readback frame={frame} tex_id={} dims={width}x{height} fmt={format:?} state={} max_rgb={max_rgb} max_alpha={max_alpha} nonzero_px={nonzero_px}",
        opaque_texture_id(tex_id),
        resource_state_name(state)
    )
}

/// Pure formatter for a privacy-safe `cmdlist_barrier_tex` trace line.
#[must_use]
pub(crate) fn format_cmdlist_barrier_tex_trace(
    op: &'static str,
    tex_id: gantry_host_api::TextureId,
    before: ResourceState,
    after: ResourceState,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_barrier_tex op={op} tex_id={} before={} after={}",
        opaque_texture_id(tex_id),
        resource_state_name(before),
        resource_state_name(after)
    )
}

pub(super) fn emit_cmdlist_barrier_tex_with(
    ordinal: &AtomicU64,
    op: &'static str,
    tex_id: gantry_host_api::TextureId,
    before: ResourceState,
    after: ResourceState,
    emit: impl FnOnce(String),
) {
    if !take_sampled_trace_ordinal(
        ordinal,
        CMDLIST_COPY_BARRIER_TRACE_CAP,
        CMDLIST_COPY_BARRIER_SAMPLE_WINDOWS,
        CMDLIST_COPY_BARRIER_MAX_SAMPLE_ORDINAL,
    ) {
        return;
    }
    emit(format_cmdlist_barrier_tex_trace(op, tex_id, before, after));
}

/// Emit one sampled `cmdlist_barrier_tex` trace line for `0..16` and `500..=508`.
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_barrier_tex(
    op: &'static str,
    tex_id: gantry_host_api::TextureId,
    before: ResourceState,
    after: ResourceState,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static ORDINAL: AtomicU64 = AtomicU64::new(0);
    emit_cmdlist_barrier_tex_with(&ORDINAL, op, tex_id, before, after, |l| eprintln!("{l}"));
}

/// Process-wide cap on RTV/DSV view-creation trace lines.
pub(super) const RTV_DSV_CREATE_TRACE_CAP: u32 = 32;

/// Per-operation cap on `cmdlist_rt_rejected` trace lines.
pub(super) const CMDLIST_RT_REJECTED_PER_OP_CAP: u32 = 16;

/// Process-wide total cap on `cmdlist_rt_rejected` trace lines across all operations.
pub(super) const CMDLIST_RT_REJECTED_TOTAL_CAP: u32 = 48;

/// Per-operation cap on `cmdlist_bind` trace lines.
pub(super) const CMDLIST_BIND_TRACE_PER_OP_CAP: u32 = 16;

/// Process-wide total cap on `cmdlist_bind` trace lines across all binding ops.
pub(super) const CMDLIST_BIND_TRACE_TOTAL_CAP: u32 = 64;

/// Process-wide total cap on `cmdlist_root_flush_err` trace lines.
pub(super) const CMDLIST_ROOT_FLUSH_ERR_TRACE_CAP: u32 = 16;

/// Process-wide total cap on `cmdlist_clear_rt_color` trace lines.
pub(super) const CMDLIST_CLEAR_RT_COLOR_TRACE_CAP: u32 = 8;

static CMDLIST_BIND_TOTAL_EMITTED: AtomicU32 = AtomicU32::new(0);

/// Pure per-op and total budget gate for `cmdlist_rt_rejected` traces.
pub(super) fn take_cmdlist_rt_rejected_budget(
    op_counter: &AtomicU32,
    total_counter: &AtomicU32,
) -> bool {
    if !take_saturating_trace_budget(op_counter, CMDLIST_RT_REJECTED_PER_OP_CAP) {
        return false;
    }
    take_saturating_trace_budget(total_counter, CMDLIST_RT_REJECTED_TOTAL_CAP)
}

/// Pure formatter for an RTV/DSV view-creation trace line.
///
/// Accepts only static token strings and scalar integers; never formats pointers or paths.
#[must_use]
pub fn format_rtv_dsv_create_trace(
    kind: &'static str,
    status: &'static str,
    tex_fmt: &'static str,
    view_fmt: &'static str,
    dim: u32,
    mip_slice: u32,
) -> String {
    format!(
        "[nyxia-d3d12] create_view kind={kind} status={status} tex_fmt={tex_fmt} view_fmt={view_fmt} dim={dim} mip={mip_slice}"
    )
}

/// Emit one RTV/DSV view-creation trace line (capped at 32 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_rtv_dsv_create(
    kind: &'static str,
    status: &'static str,
    tex_fmt: &'static str,
    view_fmt: &'static str,
    dim: u32,
    mip_slice: u32,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, RTV_DSV_CREATE_TRACE_CAP) {
        return;
    }
    eprintln!(
        "{}",
        format_rtv_dsv_create_trace(kind, status, tex_fmt, view_fmt, dim, mip_slice)
    );
}

/// Pure formatter for a rejected render-target bind/clear trace line.
///
/// Accepts only static token strings and scalar values; never formats pointers or paths.
#[must_use]
pub fn format_cmdlist_rt_rejected_trace(
    op: &'static str,
    reason: &'static str,
    count: u32,
    single_range: bool,
    has_dsv_ptr: bool,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_rt_rejected op={op} reason={reason} count={count} single_range={single_range} has_dsv_ptr={has_dsv_ptr}"
    )
}

/// Emit one rejected render-target bind/clear trace line (capped at 16 per op / 48 total).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_rt_rejected(
    op: &'static str,
    reason: &'static str,
    count: u32,
    single_range: bool,
    has_dsv_ptr: bool,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static OM_EMITTED: AtomicU32 = AtomicU32::new(0);
    static CLEAR_RTV_EMITTED: AtomicU32 = AtomicU32::new(0);
    static CLEAR_DSV_EMITTED: AtomicU32 = AtomicU32::new(0);
    static OTHER_EMITTED: AtomicU32 = AtomicU32::new(0);
    static TOTAL_EMITTED: AtomicU32 = AtomicU32::new(0);
    let op_counter = match op {
        "OMSetRenderTargets" => &OM_EMITTED,
        "ClearRenderTargetView" => &CLEAR_RTV_EMITTED,
        "ClearDepthStencilView" => &CLEAR_DSV_EMITTED,
        _ => &OTHER_EMITTED,
    };
    if !take_cmdlist_rt_rejected_budget(op_counter, &TOTAL_EMITTED) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_rt_rejected_trace(op, reason, count, single_range, has_dsv_ptr)
    );
}

static CMDLIST_ROOT_FLUSH_ERR_EMITTED: AtomicU32 = AtomicU32::new(0);

/// Privacy-safe scalar diagnostic details for a failed descriptor-table root flush.
///
/// Holds only static kind tokens and scalar range/descriptor counts; never stores pointers,
/// guest addresses, heap IDs, or paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootFlushTableDiag {
    /// Bound descriptor heap kind (`"cbv_srv_uav"`, `"sampler"`, or `"other"`).
    pub heap_kind: &'static str,
    /// Number of host `DescriptorRange` entries passed to `set_descriptor_table`.
    pub bound_ranges: usize,
    /// Sum of descriptor counts across `bound_ranges`.
    pub bound_descs: u64,
    /// Parameter kind declared on the bound pipeline's root signature at this index, if known.
    pub pso_kind: Option<&'static str>,
    /// Coalesced host range count declared on the bound pipeline's root signature, if a table.
    pub pso_ranges: Option<usize>,
    /// Total descriptor count declared on the bound pipeline's root signature, if a table.
    pub pso_descs: Option<u64>,
    /// Bound PSO ordinal when known (opaque creation ordinal, never a pointer/address).
    pub pso_ordinal: Option<u64>,
    /// Number of empty descriptor slots scanned in the failing table range.
    pub empty_slots: u32,
    /// Number of buffer descriptor slots scanned in the failing table range.
    pub buffer_slots: u32,
    /// Number of texture SRV descriptor slots scanned in the failing table range.
    pub tex_slots: u32,
    /// Number of storage-texture UAV descriptor slots scanned in the failing table range.
    pub storage_tex_slots: u32,
    /// Number of sampler descriptor slots scanned in the failing table range.
    pub sampler_slots: u32,
    /// Table-relative index of the first texture or storage-texture slot, if any.
    pub first_tex_slot: Option<u32>,
}

/// Pure formatter for a deferred root-flush error trace line.
///
/// Accepts only static phase/op/reason tokens and a scalar parameter index; never formats
/// pointers, guest addresses, or paths.
#[must_use]
pub fn format_cmdlist_root_flush_err_trace(
    phase: &'static str,
    op: &'static str,
    param: u32,
    reason: &'static str,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_root_flush_err phase={phase} op={op} param={param} reason={reason}"
    )
}

/// Pure formatter for a deferred descriptor-table root-flush error trace line enriched with
/// privacy-safe scalar heap/range/PSO shape details.
#[must_use]
pub fn format_cmdlist_root_flush_table_err_trace(
    phase: &'static str,
    param: u32,
    reason: &'static str,
    diag: &RootFlushTableDiag,
) -> String {
    let mut out = format!(
        "[nyxia-d3d12] cmdlist_root_flush_err phase={phase} op=table param={param} reason={reason} heap_kind={} bound_ranges={} bound_descs={} pso_kind={}",
        diag.heap_kind,
        diag.bound_ranges,
        diag.bound_descs,
        diag.pso_kind.unwrap_or("none"),
    );
    match diag.pso_ranges {
        Some(n) => {
            let _ = write!(&mut out, " pso_ranges={n}");
        }
        None => out.push_str(" pso_ranges=none"),
    }
    match diag.pso_descs {
        Some(n) => {
            let _ = write!(&mut out, " pso_descs={n}");
        }
        None => out.push_str(" pso_descs=none"),
    }
    match diag.pso_ordinal {
        Some(n) => {
            let _ = write!(&mut out, " pso_ord={n}");
        }
        None => out.push_str(" pso_ord=none"),
    }
    let _ = write!(
        &mut out,
        " empty={} buf={} tex={} stex={} samp={}",
        diag.empty_slots,
        diag.buffer_slots,
        diag.tex_slots,
        diag.storage_tex_slots,
        diag.sampler_slots,
    );
    match diag.first_tex_slot {
        Some(n) => {
            let _ = write!(&mut out, " first_tex={n}");
        }
        None => out.push_str(" first_tex=none"),
    }
    out
}

/// Emit one deferred root-flush error trace line (capped at 16 total per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_root_flush_err(
    phase: &'static str,
    op: &'static str,
    param: u32,
    reason: &'static str,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    if !take_saturating_trace_budget(
        &CMDLIST_ROOT_FLUSH_ERR_EMITTED,
        CMDLIST_ROOT_FLUSH_ERR_TRACE_CAP,
    ) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_root_flush_err_trace(phase, op, param, reason)
    );
}

/// Emit one deferred descriptor-table root-flush error trace line with scalar shape details
/// (sharing the 16-line process-wide cap with [`trace_cmdlist_root_flush_err`]).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_root_flush_table_err(
    phase: &'static str,
    param: u32,
    reason: &'static str,
    diag: &RootFlushTableDiag,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    if !take_saturating_trace_budget(
        &CMDLIST_ROOT_FLUSH_ERR_EMITTED,
        CMDLIST_ROOT_FLUSH_ERR_TRACE_CAP,
    ) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_root_flush_table_err_trace(phase, param, reason, diag)
    );
}

/// Pure formatter for a `ClearRenderTargetView` non-zero channel summary trace line.
///
/// Emits only booleans; never formats raw float payloads, pointers, or paths.
#[must_use]
pub fn format_cmdlist_clear_rt_color_trace(rgb_nonzero: bool, alpha_nonzero: bool) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_clear_rt_color rgb_nonzero={rgb_nonzero} alpha_nonzero={alpha_nonzero}"
    )
}

/// Emit one `ClearRenderTargetView` non-zero channel summary trace line for the initial window
/// (`0..8`) and bounded steady-state sample windows (`500..=508`, `2000..=2008`).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_clear_rt_color(rgb_nonzero: bool, alpha_nonzero: bool) {
    if !d3d12_trace_enabled() {
        return;
    }
    static ORDINAL: AtomicU64 = AtomicU64::new(0);
    if !take_sampled_trace_ordinal(
        &ORDINAL,
        u64::from(CMDLIST_CLEAR_RT_COLOR_TRACE_CAP),
        CMDLIST_RT_SAMPLE_WINDOWS,
        CMDLIST_RT_MAX_SAMPLE_ORDINAL,
    ) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_clear_rt_color_trace(rgb_nonzero, alpha_nonzero)
    );
}

/// Cap on `va_translate_miss` diagnostic lines emitted per process.
pub(super) const VA_TRANSLATE_MISS_TRACE_CAP: u32 = 32;
/// Shared process-wide emission counter for `va_translate_miss` lines (with or without span).
static VA_TRANSLATE_MISS_EMITTED: AtomicU32 = AtomicU32::new(0);

/// Pure formatter for a guest-VA-to-host-BDA translation miss trace line.
///
/// Emits only static operation and reason tokens; never formats raw addresses, pointers, or paths.
#[must_use]
pub fn format_va_translate_miss_trace(op: &'static str, reason: &'static str) -> String {
    format!("[nyxia-d3d12] va_translate_miss op={op} reason={reason}")
}

/// Pure formatter for a guest-VA-to-host-BDA translation miss trace line with scalar byte span.
///
/// Emits only static operation/reason tokens and scalar byte length; never formats raw addresses,
/// pointers, or paths.
#[must_use]
pub(crate) fn format_va_translate_miss_trace_with_span(
    op: &'static str,
    reason: &'static str,
    span: u64,
) -> String {
    format!("[nyxia-d3d12] va_translate_miss op={op} reason={reason} span={span}")
}

/// Emit one guest-VA-to-host-BDA translation miss trace line (capped at 32 total per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_va_translate_miss(op: &'static str, reason: &'static str) {
    if !d3d12_trace_enabled() {
        return;
    }
    if !take_saturating_trace_budget(&VA_TRANSLATE_MISS_EMITTED, VA_TRANSLATE_MISS_TRACE_CAP) {
        return;
    }
    eprintln!("{}", format_va_translate_miss_trace(op, reason));
}

/// Emit one guest-VA-to-host-BDA translation miss trace line with scalar byte `span`
/// (sharing the 32-line process-wide cap with [`trace_va_translate_miss`]).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_va_translate_miss_with_span(op: &'static str, reason: &'static str, span: u64) {
    if !d3d12_trace_enabled() {
        return;
    }
    if !take_saturating_trace_budget(&VA_TRANSLATE_MISS_EMITTED, VA_TRANSLATE_MISS_TRACE_CAP) {
        return;
    }
    eprintln!(
        "{}",
        format_va_translate_miss_trace_with_span(op, reason, span)
    );
}

/// Process-wide cap on accepted draw diagnostic trace lines (`cmdlist_draw`).
pub(crate) const MAX_CMDLIST_DRAW_DIAG_LINES: usize = 64;

/// Bounded, address-free diagnostic snapshot for an accepted graphics draw call.
///
/// Holds only static tokens, booleans, scalar counts, a 32-bit VB slot bitmask, and optional
/// RTV0 dimensions; never stores guest pointers, raw buffer addresses, or host paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DrawDiagInfo {
    /// Draw call kind (`"instanced"` or `"indexed"`).
    pub(crate) kind: &'static str,
    /// 1-based accepted draw ordinal from `GPU_MILESTONES.draw_calls`.
    pub(crate) ordinal: u64,
    /// `vertex_count_per_instance` or `index_count_per_instance`.
    pub(crate) count: u32,
    /// Instance count passed to the draw call.
    pub(crate) instance_count: u32,
    /// `start_vertex_location` or `start_index_location`.
    pub(crate) first: u32,
    /// `0` for instanced draws, `base_vertex_location` for indexed draws.
    pub(crate) base_vertex: i32,
    /// Whether a graphics pipeline state object is bound.
    pub(crate) has_pipeline: bool,
    /// Whether a graphics root signature is bound.
    pub(crate) has_root_sig: bool,
    /// Number of currently bound render target views.
    pub(crate) rtv_count: u8,
    /// Whether a depth-stencil view is currently bound.
    pub(crate) has_dsv: bool,
    /// Bitmask of currently bound vertex buffer slots (bits `0..=31`).
    pub(crate) vb_slot_mask: u32,
    /// Whether an index buffer is currently bound.
    pub(crate) has_ib: bool,
    /// Number of currently bound viewports.
    pub(crate) viewport_count: u8,
    /// Number of currently bound scissor rects.
    pub(crate) scissor_count: u8,
    /// Number of populated graphics root constant parameters.
    pub(crate) root_constants_count: u8,
    /// Number of populated graphics root descriptor parameters.
    pub(crate) root_descriptors_count: u8,
    /// Number of populated graphics root descriptor table parameters.
    pub(crate) root_tables_count: u8,
    /// Dimensions `(width, height)` in texels of RTV slot 0, if bound.
    pub(crate) first_rtv_dims: Option<(u32, u32)>,
    /// Rasterizer face cull mode token (`"none"`, `"front"`, or `"back"`).
    pub(crate) cull: &'static str,
    /// Whether the bound PSO uses counter-clockwise front-face winding.
    pub(crate) front_ccw: bool,
    /// Whether the bound PSO enables depth testing.
    pub(crate) depth_test: bool,
    /// Whether the bound PSO enables stencil testing.
    pub(crate) stencil_test: bool,
    /// Dynamic stencil reference value (defaults to `0` when unset).
    pub(crate) stencil_ref: u32,
    /// Whether render target 0 enables blending on the bound PSO.
    pub(crate) blend0: bool,
    /// Render target 0 color write mask bitmask (4-bit RGBA mask).
    pub(crate) wmask0: u8,
    /// Whether any vertex input element in the bound PSO uses an integer (`Uint*`/`Sint*`) format.
    pub(crate) int_vfmt: bool,
    /// Raw guest `D3D_PRIMITIVE_TOPOLOGY` value last set via `IASetPrimitiveTopology`.
    pub(crate) raw_topo: u32,
    /// First bound viewport `(x, y, width, height)`, if any.
    pub(crate) vp0: Option<(i32, i32, u32, u32)>,
    /// First bound scissor rect `(x, y, width, height)`, if any.
    pub(crate) sc0: Option<(i32, i32, u32, u32)>,
    /// Opaque host texture ID of RTV slot 0 (packed generation/index), if bound.
    pub(crate) rtv0_tex_id: Option<u64>,
}

/// Pure formatter for an accepted draw-call diagnostic trace line.
///
/// Emits only static tokens, booleans, scalar counts, bitmasks, viewport/scissor dimensions, and
/// opaque host IDs; never formats guest pointers, buffer addresses, or host paths.
#[must_use]
pub(crate) fn format_cmdlist_draw_diag(info: &DrawDiagInfo) -> String {
    let mut line = format!(
        "[nyxia-d3d12] cmdlist_draw ordinal={} kind={} count={} instances={} first={} base_vertex={} pso={} root_sig={} rtvs={} dsv={} vbs=0x{:x} ib={} vp={} sc={} roots={{const={},desc={},tbl={}}} cull={} front_ccw={} depth_test={} stencil_test={} stencil_ref={} blend0={} wmask0=0x{:x} int_vfmt={} raw_topo={}",
        info.ordinal,
        info.kind,
        info.count,
        info.instance_count,
        info.first,
        info.base_vertex,
        info.has_pipeline,
        info.has_root_sig,
        info.rtv_count,
        info.has_dsv,
        info.vb_slot_mask,
        info.has_ib,
        info.viewport_count,
        info.scissor_count,
        info.root_constants_count,
        info.root_descriptors_count,
        info.root_tables_count,
        info.cull,
        info.front_ccw,
        info.depth_test,
        info.stencil_test,
        info.stencil_ref,
        info.blend0,
        info.wmask0,
        info.int_vfmt,
        info.raw_topo,
    );
    if let Some((w, h)) = info.first_rtv_dims {
        let _ = write!(&mut line, " rtv0={w}x{h}");
    }
    if let Some((x, y, w, h)) = info.vp0 {
        let _ = write!(&mut line, " vp0={x},{y},{w}x{h}");
    }
    if let Some((x, y, w, h)) = info.sc0 {
        let _ = write!(&mut line, " sc0={x},{y},{w}x{h}");
    }
    if let Some(tex_id) = info.rtv0_tex_id {
        let _ = write!(&mut line, " rtv0_tex={tex_id}");
    }
    line
}

pub(super) fn emit_cmdlist_draw_diag_with(
    counter: &AtomicU32,
    info: &DrawDiagInfo,
    emit: impl FnOnce(String),
) {
    if !should_trace_sampled_ordinal(
        info.ordinal,
        (MAX_CMDLIST_DRAW_DIAG_LINES + 1) as u64,
        CMDLIST_DRAW_DIAG_SAMPLE_WINDOWS,
    ) {
        return;
    }
    if !take_saturating_trace_budget(counter, MAX_CMDLIST_DRAW_DIAG_TOTAL_LINES) {
        return;
    }
    emit(format_cmdlist_draw_diag(info));
}

/// Emit one accepted draw-call diagnostic trace line for the initial window (`ordinal <= 64`)
/// and bounded steady-state sample windows (`1000..=1016`, `5000..=5016`, `15000..=15016`).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_draw_diag(info: &DrawDiagInfo) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    emit_cmdlist_draw_diag_with(&EMITTED, info, |line| eprintln!("{line}"));
}

/// Process-wide cap on console topology fallback diagnostic trace lines.
pub(crate) const MAX_CMDLIST_TOPO_FALLBACK_TRACE_LINES: u32 = 32;

/// Pure formatter for a privacy-safe `cmdlist_topo_fallback` trace line.
#[must_use]
pub(crate) fn format_cmdlist_topo_fallback_trace(topo: u32, reason: &'static str) -> String {
    format!("[nyxia-d3d12] cmdlist_topo_fallback topo={topo} reason={reason}")
}

pub(super) fn emit_cmdlist_topo_fallback_with(
    counter: &AtomicU32,
    topo: u32,
    reason: &'static str,
    emit: impl FnOnce(String),
) {
    if !take_saturating_trace_budget(counter, MAX_CMDLIST_TOPO_FALLBACK_TRACE_LINES) {
        return;
    }
    emit(format_cmdlist_topo_fallback_trace(topo, reason));
}

/// Emit one bounded `cmdlist_topo_fallback` trace line (capped at 32 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_topo_fallback(topo: u32, reason: &'static str) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    emit_cmdlist_topo_fallback_with(&EMITTED, topo, reason, |line| eprintln!("{line}"));
}

/// Process-wide cap on Xbox UMA texture dirty-flush trace lines.
pub(crate) const MAX_XBOX_UMA_TEX_FLUSH_TRACE_LINES: u32 = 32;

/// Pure formatter for a privacy-safe `xbox_uma_tex_flush` trace line.
#[must_use]
pub(crate) fn format_xbox_uma_tex_flush_trace(
    tex_id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    bytes: u64,
    inline: bool,
) -> String {
    format!(
        "[nyxia-d3d12] xbox_uma_tex_flush tex_id={tex_id} dims={width}x{height} fmt={dxgi_format} bytes={bytes} inline={inline}"
    )
}

pub(super) fn emit_xbox_uma_tex_flush_with(
    counter: &AtomicU32,
    tex_id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    bytes: u64,
    inline: bool,
    emit: impl FnOnce(String),
) {
    if !take_saturating_trace_budget(counter, MAX_XBOX_UMA_TEX_FLUSH_TRACE_LINES) {
        return;
    }
    emit(format_xbox_uma_tex_flush_trace(
        tex_id,
        width,
        height,
        dxgi_format,
        bytes,
        inline,
    ));
}

/// Emit one bounded `xbox_uma_tex_flush` trace line (capped at 32 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_xbox_uma_tex_flush(
    tex_id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    bytes: u64,
    inline: bool,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    emit_xbox_uma_tex_flush_with(
        &EMITTED,
        tex_id,
        width,
        height,
        dxgi_format,
        bytes,
        inline,
        |line| eprintln!("{line}"),
    );
}

/// Bounded, address-free diagnostic snapshot for an accepted compute dispatch.
///
/// Holds only scalar dispatch counts, booleans, and root parameter counts; never stores guest
/// pointers, raw buffer addresses, or host paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DispatchDiagInfo {
    /// 1-based accepted dispatch ordinal from `GPU_MILESTONES.compute_dispatches`.
    pub(crate) ordinal: u64,
    /// Thread-group count X.
    pub(crate) x: u32,
    /// Thread-group count Y.
    pub(crate) y: u32,
    /// Thread-group count Z.
    pub(crate) z: u32,
    /// Whether a compute pipeline state object is bound.
    pub(crate) has_pipeline: bool,
    /// Whether a compute root signature is bound.
    pub(crate) has_root_sig: bool,
    /// Number of populated compute root constant parameters.
    pub(crate) root_constants_count: u8,
    /// Number of populated compute root descriptor parameters.
    pub(crate) root_descriptors_count: u8,
    /// Number of populated compute root descriptor table parameters.
    pub(crate) root_tables_count: u8,
}

/// Pure formatter for an accepted compute dispatch diagnostic trace line.
#[must_use]
pub(crate) fn format_cmdlist_dispatch_diag(info: &DispatchDiagInfo) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_dispatch ordinal={} x={} y={} z={} pso={} root_sig={} roots={{const={},desc={},tbl={}}}",
        info.ordinal,
        info.x,
        info.y,
        info.z,
        info.has_pipeline,
        info.has_root_sig,
        info.root_constants_count,
        info.root_descriptors_count,
        info.root_tables_count,
    )
}

pub(super) fn emit_cmdlist_dispatch_diag_with(
    counter: &AtomicU32,
    info: &DispatchDiagInfo,
    emit: impl FnOnce(String),
) {
    if !should_trace_sampled_ordinal(
        info.ordinal,
        (MAX_CMDLIST_DISPATCH_DIAG_LINES + 1) as u64,
        CMDLIST_DISPATCH_DIAG_SAMPLE_WINDOWS,
    ) {
        return;
    }
    if !take_saturating_trace_budget(counter, MAX_CMDLIST_DISPATCH_DIAG_TOTAL_LINES) {
        return;
    }
    emit(format_cmdlist_dispatch_diag(info));
}

/// Emit one accepted compute dispatch diagnostic trace line for the initial window
/// (`ordinal <= 16`) and bounded steady-state sample windows (`500..=508`, `1500..=1508`).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_dispatch_diag(info: &DispatchDiagInfo) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    emit_cmdlist_dispatch_diag_with(&EMITTED, info, |line| eprintln!("{line}"));
}

/// Pure formatter for a privacy-safe `uma_overlap_fallback` trace line.
#[must_use]
pub(crate) fn format_uma_overlap_fallback_trace(span: u64) -> String {
    format!("[nyxia-d3d12] uma_overlap_fallback span={span}")
}

/// Emit one privacy-safe `uma_overlap_fallback` trace line (capped at 32 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_uma_overlap_fallback(span: u64) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, MAX_UMA_OVERLAP_FALLBACK_TRACE_LINES) {
        return;
    }
    eprintln!("{}", format_uma_overlap_fallback_trace(span));
}

/// Pure per-op and total budget gate for `cmdlist_bind` traces.
pub(super) fn take_cmdlist_bind_budget(op_counter: &AtomicU32, total_counter: &AtomicU32) -> bool {
    if !take_saturating_trace_budget(op_counter, CMDLIST_BIND_TRACE_PER_OP_CAP) {
        return false;
    }
    take_saturating_trace_budget(total_counter, CMDLIST_BIND_TRACE_TOTAL_CAP)
}

/// Pure formatter for a `SetDescriptorHeaps` binding trace line.
///
/// Accepts only scalar counts; never formats pointers or paths.
#[must_use]
pub fn format_cmdlist_set_descriptor_heaps_trace(count: u32, resolved: u32) -> String {
    format!("[nyxia-d3d12] cmdlist_bind op=SetDescriptorHeaps count={count} resolved={resolved}")
}

/// Emit one `SetDescriptorHeaps` binding trace line (capped at 16 per op / 64 total).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_set_descriptor_heaps(count: u32, resolved: u32) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_cmdlist_bind_budget(&EMITTED, &CMDLIST_BIND_TOTAL_EMITTED) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_set_descriptor_heaps_trace(count, resolved)
    );
}

/// Pure formatter for a `SetGraphicsRootSignature` / `SetComputeRootSignature` trace line.
///
/// Accepts only a static op token and scalar parameter count; never formats pointers or paths.
#[must_use]
pub fn format_cmdlist_set_root_signature_trace(op: &'static str, param_count: u32) -> String {
    format!("[nyxia-d3d12] cmdlist_bind op={op} param_count={param_count}")
}

/// Emit one root-signature binding trace line (capped at 16 per op / 64 total).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_set_root_signature(op: &'static str, param_count: u32) {
    if !d3d12_trace_enabled() {
        return;
    }
    static GFX_EMITTED: AtomicU32 = AtomicU32::new(0);
    static CS_EMITTED: AtomicU32 = AtomicU32::new(0);
    static OTHER_EMITTED: AtomicU32 = AtomicU32::new(0);
    let op_counter = match op {
        "SetGraphicsRootSignature" => &GFX_EMITTED,
        "SetComputeRootSignature" => &CS_EMITTED,
        _ => &OTHER_EMITTED,
    };
    if !take_cmdlist_bind_budget(op_counter, &CMDLIST_BIND_TOTAL_EMITTED) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_set_root_signature_trace(op, param_count)
    );
}

/// Pure formatter for an `IASetVertexBuffers` binding trace line.
///
/// Accepts only scalar counts; never formats pointers or paths.
#[must_use]
pub fn format_cmdlist_ia_set_vertex_buffers_trace(
    start_slot: u32,
    num_views: u32,
    resolved: u32,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_bind op=IASetVertexBuffers start_slot={start_slot} num_views={num_views} resolved={resolved}"
    )
}

/// Emit one `IASetVertexBuffers` binding trace line (capped at 16 per op / 64 total).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_ia_set_vertex_buffers(start_slot: u32, num_views: u32, resolved: u32) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_cmdlist_bind_budget(&EMITTED, &CMDLIST_BIND_TOTAL_EMITTED) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_ia_set_vertex_buffers_trace(start_slot, num_views, resolved)
    );
}

/// Pure formatter for an `IASetIndexBuffer` binding trace line.
///
/// Accepts only booleans and a DXGI format scalar; never formats pointers or paths.
#[must_use]
pub fn format_cmdlist_ia_set_index_buffer_trace(
    present: bool,
    format: u32,
    resolved: bool,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_bind op=IASetIndexBuffer present={present} format={format} resolved={resolved}"
    )
}

/// Emit one `IASetIndexBuffer` binding trace line (capped at 16 per op / 64 total).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_ia_set_index_buffer(present: bool, format: u32, resolved: bool) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_cmdlist_bind_budget(&EMITTED, &CMDLIST_BIND_TOTAL_EMITTED) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_ia_set_index_buffer_trace(present, format, resolved)
    );
}

/// Format one Xbox `CopyDescriptors*` shader-visible source diagnostic line.
#[must_use]
pub fn format_xbox_copy_desc_sv_trace(count: u64) -> String {
    format!("[nyxia-d3d12] xbox_copy_desc_sv count={count}")
}

/// Emit one bounded Xbox `CopyDescriptors*` shader-visible source trace line (capped at 32).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_copy_desc_sv(count: u64) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 32 {
        return;
    }
    eprintln!("{}", format_xbox_copy_desc_sv_trace(count));
}

/// Format one Xbox raw-copied descriptor mirror diagnostic line.
#[must_use]
pub fn format_xbox_desc_mirror_trace(
    heap_id: u32,
    kind: &'static str,
    mirrored: u64,
    cleared: u64,
    source: &'static str,
) -> String {
    format!(
        "[nyxia-d3d12] xbox_desc_mirror heap_id={heap_id} kind={kind} mirrored={mirrored} cleared={cleared} source={source}"
    )
}

/// Emit one bounded Xbox raw-copied descriptor mirror trace line (capped at 32).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_desc_mirror(
    heap_id: u32,
    kind: &'static str,
    mirrored: u64,
    cleared: u64,
    source: &'static str,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 32 {
        return;
    }
    eprintln!(
        "{}",
        format_xbox_desc_mirror_trace(heap_id, kind, mirrored, cleared, source)
    );
}

/// Process-wide cap on `CopyMemoryToMemoryX` record trace lines.
pub(crate) const MAX_XBOX_COPYMEM_TRACE_LINES: u32 = 32;

/// Process-wide cap on `CopyMemoryToMemoryX` execution-skip trace lines.
pub(crate) const MAX_XBOX_COPYMEM_SKIP_TRACE_LINES: u32 = 16;

/// Process-wide cap on `BeginQuery`/`EndQuery`/`ResolveQueryData` trace lines.
pub(crate) const MAX_CMDLIST_QUERY_TRACE_LINES: u32 = 32;

/// Format one bounded, address-free `CopyMemoryToMemoryX` (slot 62) trace line.
#[must_use]
pub fn format_xbox_copymem_trace(
    mode: &'static str,
    size: u64,
    flags: u32,
    hr: crate::com::HRESULT,
) -> String {
    format!(
        "[nyxia-d3d12] ID3D12GraphicsCommandListX.CopyMemoryToMemoryX mode={mode} size={size} flags={flags:#010x} -> hr={}",
        super::format_hr(hr)
    )
}

/// Emit one bounded, address-free `CopyMemoryToMemoryX` trace line (capped at 32 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_copymem(mode: &'static str, size: u64, flags: u32, hr: crate::com::HRESULT) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, MAX_XBOX_COPYMEM_TRACE_LINES) {
        return;
    }
    eprintln!("{}", format_xbox_copymem_trace(mode, size, flags, hr));
}

/// Format one bounded, address-free `CopyMemoryToMemoryX` execution-skip trace line.
#[must_use]
pub fn format_xbox_copymem_skipped_trace(reason: &'static str, size: u64) -> String {
    format!("[nyxia-d3d12] xbox_copymem_skipped reason={reason} size={size}")
}

/// Emit one bounded, address-free `CopyMemoryToMemoryX` execution-skip trace line
/// (capped at 16 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_copymem_skipped(reason: &'static str, size: u64) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, MAX_XBOX_COPYMEM_SKIP_TRACE_LINES) {
        return;
    }
    eprintln!("{}", format_xbox_copymem_skipped_trace(reason, size));
}

/// Format one bounded, address-free command-list query trace line.
#[must_use]
pub fn format_cmdlist_query_trace(
    op: &'static str,
    query_type: u32,
    count: u32,
    status: &'static str,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_query op={op} query_type={query_type} count={count} status={status}"
    )
}

/// Emit one bounded, address-free command-list query trace line (capped at 32 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_query(op: &'static str, query_type: u32, count: u32, status: &'static str) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, MAX_CMDLIST_QUERY_TRACE_LINES) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_query_trace(op, query_type, count, status)
    );
}

/// Process-wide cap on recorded `ExecuteIndirect` detail trace lines.
pub(crate) const MAX_CMDLIST_EXECUTE_INDIRECT_RECORDED_TRACE_LINES: u32 = 16;

/// Process-wide cap on rejected/unsupported `ExecuteIndirect` detail trace lines.
pub(crate) const MAX_CMDLIST_EXECUTE_INDIRECT_REJECTED_TRACE_LINES: u32 = 32;

/// Action-kind classification for `ExecuteIndirect` telemetry counters and traces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecuteIndirectActionKind {
    /// `D3D12_INDIRECT_ARGUMENT_TYPE_DRAW`.
    Draw,
    /// `D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED`.
    DrawIndexed,
    /// `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH`.
    Dispatch,
    /// `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH`.
    DispatchMesh,
    /// `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS`.
    DispatchRays,
    /// Console extended indirect action (for example discriminant `0x69`).
    XboxExt,
    /// Command signature was null, non-live, or malformed before action decoding.
    Unknown,
}

impl ExecuteIndirectActionKind {
    /// Static privacy-safe token naming this indirect action kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Draw => "draw",
            Self::DrawIndexed => "draw_indexed",
            Self::Dispatch => "dispatch",
            Self::DispatchMesh => "dispatch_mesh",
            Self::DispatchRays => "dispatch_rays",
            Self::XboxExt => "xbox_ext",
            Self::Unknown => "unknown",
        }
    }
}

/// Recorded vs rejected/skipped counts for one `ExecuteIndirect` action kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecuteIndirectKindCounts {
    /// Number of `ExecuteIndirect` calls successfully recorded for this kind.
    pub recorded: u64,
    /// Number of `ExecuteIndirect` calls rejected or skipped as unsupported for this kind.
    pub rejected: u64,
}

impl ExecuteIndirectKindCounts {
    /// Compute per-field saturating delta relative to `baseline`.
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        Self {
            recorded: self.recorded.saturating_sub(baseline.recorded),
            rejected: self.rejected.saturating_sub(baseline.rejected),
        }
    }
}

/// Process-wide snapshot of per-action-kind `ExecuteIndirect` recorded and rejected counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecuteIndirectTelemetrySnapshot {
    /// `Draw` indirect counts.
    pub draw: ExecuteIndirectKindCounts,
    /// `DrawIndexed` indirect counts.
    pub draw_indexed: ExecuteIndirectKindCounts,
    /// `Dispatch` indirect counts.
    pub dispatch: ExecuteIndirectKindCounts,
    /// `DispatchMesh` indirect counts.
    pub dispatch_mesh: ExecuteIndirectKindCounts,
    /// `DispatchRays` indirect counts.
    pub dispatch_rays: ExecuteIndirectKindCounts,
    /// Console extended indirect action counts.
    pub xbox_ext: ExecuteIndirectKindCounts,
    /// Calls rejected before an action kind could be decoded.
    pub unknown: ExecuteIndirectKindCounts,
}

impl ExecuteIndirectTelemetrySnapshot {
    /// Compute per-field saturating delta relative to `baseline`.
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        Self {
            draw: self.draw.saturating_sub(baseline.draw),
            draw_indexed: self.draw_indexed.saturating_sub(baseline.draw_indexed),
            dispatch: self.dispatch.saturating_sub(baseline.dispatch),
            dispatch_mesh: self.dispatch_mesh.saturating_sub(baseline.dispatch_mesh),
            dispatch_rays: self.dispatch_rays.saturating_sub(baseline.dispatch_rays),
            xbox_ext: self.xbox_ext.saturating_sub(baseline.xbox_ext),
            unknown: self.unknown.saturating_sub(baseline.unknown),
        }
    }
}

struct AtomicExecuteIndirectKindCounts {
    recorded: AtomicU64,
    rejected: AtomicU64,
}

impl AtomicExecuteIndirectKindCounts {
    const fn new() -> Self {
        Self {
            recorded: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> ExecuteIndirectKindCounts {
        ExecuteIndirectKindCounts {
            recorded: self.recorded.load(Ordering::Acquire),
            rejected: self.rejected.load(Ordering::Acquire),
        }
    }
}

struct ExecuteIndirectTelemetryCounters {
    draw: AtomicExecuteIndirectKindCounts,
    draw_indexed: AtomicExecuteIndirectKindCounts,
    dispatch: AtomicExecuteIndirectKindCounts,
    dispatch_mesh: AtomicExecuteIndirectKindCounts,
    dispatch_rays: AtomicExecuteIndirectKindCounts,
    xbox_ext: AtomicExecuteIndirectKindCounts,
    unknown: AtomicExecuteIndirectKindCounts,
}

impl ExecuteIndirectTelemetryCounters {
    const fn new() -> Self {
        Self {
            draw: AtomicExecuteIndirectKindCounts::new(),
            draw_indexed: AtomicExecuteIndirectKindCounts::new(),
            dispatch: AtomicExecuteIndirectKindCounts::new(),
            dispatch_mesh: AtomicExecuteIndirectKindCounts::new(),
            dispatch_rays: AtomicExecuteIndirectKindCounts::new(),
            xbox_ext: AtomicExecuteIndirectKindCounts::new(),
            unknown: AtomicExecuteIndirectKindCounts::new(),
        }
    }

    fn slot(&self, kind: ExecuteIndirectActionKind) -> &AtomicExecuteIndirectKindCounts {
        match kind {
            ExecuteIndirectActionKind::Draw => &self.draw,
            ExecuteIndirectActionKind::DrawIndexed => &self.draw_indexed,
            ExecuteIndirectActionKind::Dispatch => &self.dispatch,
            ExecuteIndirectActionKind::DispatchMesh => &self.dispatch_mesh,
            ExecuteIndirectActionKind::DispatchRays => &self.dispatch_rays,
            ExecuteIndirectActionKind::XboxExt => &self.xbox_ext,
            ExecuteIndirectActionKind::Unknown => &self.unknown,
        }
    }
}

static EXECUTE_INDIRECT_TELEMETRY: ExecuteIndirectTelemetryCounters =
    ExecuteIndirectTelemetryCounters::new();

/// Increment the recorded counter for `kind`.
pub fn record_execute_indirect_recorded(kind: ExecuteIndirectActionKind) {
    EXECUTE_INDIRECT_TELEMETRY
        .slot(kind)
        .recorded
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment the rejected/unsupported counter for `kind`.
pub fn record_execute_indirect_rejected(kind: ExecuteIndirectActionKind) {
    EXECUTE_INDIRECT_TELEMETRY
        .slot(kind)
        .rejected
        .fetch_add(1, Ordering::Relaxed);
}

/// Snapshot process-wide per-action-kind `ExecuteIndirect` telemetry counters.
#[must_use]
pub fn snapshot_execute_indirect_telemetry() -> ExecuteIndirectTelemetrySnapshot {
    ExecuteIndirectTelemetrySnapshot {
        draw: EXECUTE_INDIRECT_TELEMETRY.draw.snapshot(),
        draw_indexed: EXECUTE_INDIRECT_TELEMETRY.draw_indexed.snapshot(),
        dispatch: EXECUTE_INDIRECT_TELEMETRY.dispatch.snapshot(),
        dispatch_mesh: EXECUTE_INDIRECT_TELEMETRY.dispatch_mesh.snapshot(),
        dispatch_rays: EXECUTE_INDIRECT_TELEMETRY.dispatch_rays.snapshot(),
        xbox_ext: EXECUTE_INDIRECT_TELEMETRY.xbox_ext.snapshot(),
        unknown: EXECUTE_INDIRECT_TELEMETRY.unknown.snapshot(),
    }
}

/// Pure formatter for a privacy-safe `ExecuteIndirect` recorded trace line.
///
/// Emits only static action tokens, scalar counts, and booleans; never formats pointers,
/// guest addresses, or host paths.
#[must_use]
pub fn format_cmdlist_execute_indirect_recorded_trace(
    kind: ExecuteIndirectActionKind,
    max_command_count: u32,
    has_count_buffer: bool,
    multi_arg: bool,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_execute_indirect_recorded kind={} max_command_count={max_command_count} has_count_buffer={has_count_buffer} multi_arg={multi_arg}",
        kind.as_str()
    )
}

/// Emit one bounded `ExecuteIndirect` recorded trace line (capped at 16 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_execute_indirect_recorded(
    kind: ExecuteIndirectActionKind,
    max_command_count: u32,
    has_count_buffer: bool,
    multi_arg: bool,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, MAX_CMDLIST_EXECUTE_INDIRECT_RECORDED_TRACE_LINES) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_execute_indirect_recorded_trace(
            kind,
            max_command_count,
            has_count_buffer,
            multi_arg,
        )
    );
}

/// Pure formatter for a privacy-safe `ExecuteIndirect` rejected/unsupported trace line.
///
/// Emits only static action/reason tokens, scalar counts, and booleans; never formats pointers,
/// guest addresses, or host paths.
#[must_use]
pub fn format_cmdlist_execute_indirect_rejected_trace(
    kind: ExecuteIndirectActionKind,
    reason: &'static str,
    max_command_count: u32,
    has_count_buffer: bool,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_execute_indirect_rejected kind={} reason={reason} max_command_count={max_command_count} has_count_buffer={has_count_buffer}",
        kind.as_str()
    )
}

/// Emit one bounded `ExecuteIndirect` rejected/unsupported trace line (capped at 32 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_execute_indirect_rejected(
    kind: ExecuteIndirectActionKind,
    reason: &'static str,
    max_command_count: u32,
    has_count_buffer: bool,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, MAX_CMDLIST_EXECUTE_INDIRECT_REJECTED_TRACE_LINES) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_execute_indirect_rejected_trace(
            kind,
            reason,
            max_command_count,
            has_count_buffer,
        )
    );
}

/// Pure formatter for an unsupported console extended indirect action (`ty`) trace line.
#[must_use]
pub fn format_cmdlist_execute_indirect_xbox_ext_trace(
    ty: u32,
    max_command_count: u32,
    has_count_buffer: bool,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_execute_indirect_rejected kind=xbox_ext reason=unsupported_xbox_ext_action ty=0x{ty:x} max_command_count={max_command_count} has_count_buffer={has_count_buffer}"
    )
}

/// Emit one bounded trace line for an unsupported console extended indirect action
/// (capped at 32 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_execute_indirect_xbox_ext(
    ty: u32,
    max_command_count: u32,
    has_count_buffer: bool,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, MAX_CMDLIST_EXECUTE_INDIRECT_REJECTED_TRACE_LINES) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_execute_indirect_xbox_ext_trace(ty, max_command_count, has_count_buffer)
    );
}

/// Emit one process-wide trace line when `IASetVertexBuffers` unbinds a bound slot, which keeps
/// its binding.
pub(crate) fn trace_ia_vertex_buffer_unbind_unsupported(start_slot: u32, num_views: u32) {
    if !d3d12_trace_enabled() {
        return;
    }
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        eprintln!(
            "[nyxia-d3d12] cmdlist_unsupported_op op=IASetVertexBuffers reason=unbind_leaves_binding start_slot={start_slot} num_views={num_views}"
        );
    }
}

/// Emit one process-wide trace line when an `OMSetRenderTargets` call with a null slot before a
/// bound one is ignored.
pub(crate) fn trace_sparse_render_target_unsupported(slot_count: usize) {
    if !d3d12_trace_enabled() {
        return;
    }
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        eprintln!(
            "[nyxia-d3d12] cmdlist_unsupported_op op=OMSetRenderTargets reason=null_slot_before_bound_one slot_count={slot_count}"
        );
    }
}

/// Emit one process-wide trace line when `CopyTiles` is called without host tile-copy support.
pub(crate) fn trace_copy_tiles_unsupported(flags: u32) {
    if !d3d12_trace_enabled() {
        return;
    }
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        eprintln!(
            "[nyxia-d3d12] cmdlist_unsupported_op op=CopyTiles reason=no_host_tile_copy flags=0x{flags:x}"
        );
    }
}

/// Emit one process-wide trace line when `DiscardResource` is called without a standalone host
/// discard operation.
pub(crate) fn trace_discard_resource_unsupported(has_region: bool) {
    if !d3d12_trace_enabled() {
        return;
    }
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        eprintln!(
            "[nyxia-d3d12] cmdlist_unsupported_op op=DiscardResource reason=no_host_discard has_region={has_region}"
        );
    }
}
