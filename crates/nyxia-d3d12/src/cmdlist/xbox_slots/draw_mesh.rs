//! Xbox-origin direct `DispatchMesh` (slot 129).
//!
//! The identification rests on observed calls, not on documentation: small group counts in the
//! three argument registers, issued between the rate state slots and the barrier slot. The handler
//! therefore draws only when the call also looks like a mesh draw, and otherwise does nothing.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use gantry_host_api::GpuError;
use gantry_host_api::command::{CommandListKind, DispatchArgs};

use crate::trace::PsoTraceStage;

use super::super::recording::{BoundGraphicsPso, ReplayOpRef, SkippedCall};
use super::super::{ID3D12GraphicsCommandList, default_kind_for_type, is_active_cmdlist};
use super::discovery::{XboxExtSlotTraceKind, trace_xbox_cmdlist_ext_slot_kind};

/// D3D12 limit of one `DispatchMesh` group count.
const MAX_GROUPS_PER_DIMENSION: usize = u16::MAX as usize;
/// D3D12 limit of the product of the three `DispatchMesh` group counts.
const MAX_GROUPS_TOTAL: usize = 1 << 22;

static RECORDED: AtomicU64 = AtomicU64::new(0);
static ZERO_GROUPS: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static REFUSALS_LOGGED: AtomicU32 = AtomicU32::new(0);

/// What became of the slot-129 calls of this process. Every call is counted in exactly one field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirectMeshDrawStats {
    /// Mesh draws recorded on the host.
    pub recorded: u64,
    /// Calls with a zero group count, which draw nothing.
    pub zero_groups: u64,
    /// Mesh draws dropped as other mesh draws are: an unavailable or guarded pipeline, or a
    /// failure to record.
    pub skipped: u64,
    /// Calls that did nothing because they do not look like a mesh draw, or exceed a limit.
    pub refused: u64,
}

/// The counts of [`DirectMeshDrawStats`] so far.
#[must_use]
pub fn snapshot_direct_mesh_draw_stats() -> DirectMeshDrawStats {
    DirectMeshDrawStats {
        recorded: RECORDED.load(Ordering::Relaxed),
        zero_groups: ZERO_GROUPS.load(Ordering::Relaxed),
        skipped: SKIPPED.load(Ordering::Relaxed),
        refused: REFUSED.load(Ordering::Relaxed),
    }
}

#[derive(Clone, Copy)]
enum Refusal {
    NotACommandList,
    Closed,
    NotGroupCounts,
    ListType,
    NoMeshPipeline,
    DeviceGroupLimit,
}

impl Refusal {
    const fn name(self) -> &'static str {
        match self {
            Self::NotACommandList => "not_a_command_list",
            Self::Closed => "closed_cmdlist",
            Self::NotGroupCounts => "arguments_are_not_group_counts",
            Self::ListType => "not_a_direct_list",
            Self::NoMeshPipeline => "no_mesh_pipeline",
            Self::DeviceGroupLimit => "device_group_count_limit",
        }
    }
}

/// Count a refused call and log each reason once.
fn refuse(reason: Refusal, args: [usize; 3]) {
    REFUSED.fetch_add(1, Ordering::Relaxed);
    let bit = 1u32 << reason as u32;
    if REFUSALS_LOGGED.fetch_or(bit, Ordering::Relaxed) & bit != 0 {
        return;
    }
    // A value that does not fit a `UINT` may be an address, which is not logged.
    let shown = if args.iter().all(|&value| u32::try_from(value).is_ok()) {
        format!("{}x{}x{}", args[0], args[1], args[2])
    } else {
        "wider-than-uint".to_owned()
    };
    eprintln!(
        "[nyxia-d3d12] dispatch_mesh_refused slot=129 reason={} groups={shown}",
        reason.name()
    );
}

/// The three registers as group counts, if D3D12 would accept them.
fn group_counts(args: [usize; 3]) -> Option<[u32; 3]> {
    if args.iter().any(|&value| value > MAX_GROUPS_PER_DIMENSION) {
        return None;
    }
    // Three 16-bit values cannot overflow a 64-bit product.
    if args.iter().product::<usize>() > MAX_GROUPS_TOTAL {
        return None;
    }
    Some(args.map(|value| value as u32))
}

/// Count a mesh draw that was dropped on the way to the host.
fn count_skipped() {
    SKIPPED.fetch_add(1, Ordering::Relaxed);
    crate::trace::record_mesh_draw_skipped();
}

fn reject(reason: &'static str) {
    count_skipped();
    crate::trace::trace_cmdlist_draw_rejected("DispatchMesh", reason);
}

/// Record one direct mesh draw, along the path of an indirect one.
fn dispatch_mesh(this: *mut c_void, args: [usize; 3]) {
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Record);
    if !is_active_cmdlist(this) {
        refuse(Refusal::NotACommandList, args);
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        refuse(Refusal::NotACommandList, args);
        return;
    };
    let host = &*obj.state.host;
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        refuse(Refusal::Closed, args);
        return;
    }
    let Some(groups @ [x, y, z]) = group_counts(args) else {
        refuse(Refusal::NotGroupCounts, args);
        return;
    };
    if !obj.state.is_xbox || default_kind_for_type(rec.list_type) != CommandListKind::Graphics {
        refuse(Refusal::ListType, args);
        return;
    }
    let unavailable = rec.unavailable_graphics_pso;
    let mesh_bound = match unavailable {
        Some(info) => info.stage == PsoTraceStage::Mesh,
        None => rec
            .graphics_pso
            .as_ref()
            .is_some_and(BoundGraphicsPso::is_mesh),
    };
    if !mesh_bound {
        refuse(Refusal::NoMeshPipeline, args);
        return;
    }
    if groups.contains(&0) {
        ZERO_GROUPS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if let Some(info) = unavailable {
        count_skipped();
        crate::trace::record_unavailable_pso_draw_skipped();
        crate::trace::trace_unavailable_pso_skipped(
            "dispatch_mesh",
            info.ordinal,
            info.stage,
            info.reason,
        );
        rec.note_skip(
            &obj.state,
            false,
            SkippedCall::DispatchMesh { groups },
            info,
        );
        if crate::frame_inspect::is_capturing() {
            rec.record_frame_inspect_skip("unavailable_pso_draws", info.ordinal, info.reason);
        }
        return;
    }
    if rec.graphics_pso_uses_unrooted_bda {
        count_skipped();
        crate::trace::record_inline_va_draw_skipped();
        crate::trace::trace_inline_va_draw_skipped(
            "dispatch_mesh",
            x,
            y,
            u32::try_from(rec.inline_upload_blocks.len()).unwrap_or(u32::MAX),
            u8::try_from(rec.graphics_root.descriptors.len()).unwrap_or(u8::MAX),
            u8::try_from(rec.graphics_root.constants.len()).unwrap_or(u8::MAX),
        );
        if crate::frame_inspect::is_capturing() {
            let ord = rec.bound_graphics_variant.and_then(|id| {
                crate::frame_inspect::lookup_graphics_pso_ordinal(&obj.state.host, id)
            });
            rec.record_frame_inspect_skip("inline_va_draws", ord, "unrooted_bda");
        }
        return;
    }
    if let Some(reason) =
        rec.eval_graphics_psb_bitcast_skip_reason(obj.state.rt_control.diag_psb_uma_mode())
    {
        count_skipped();
        crate::trace::record_unbounded_psb_bitcast_draw_skipped();
        crate::trace::trace_unbounded_psb_bitcast_draw_skipped(
            "dispatch_mesh",
            x,
            y,
            u8::try_from(rec.graphics_root.descriptors.len()).unwrap_or(u8::MAX),
            u8::try_from(rec.graphics_root.constants.len()).unwrap_or(u8::MAX),
        );
        let pending_extents = if crate::frame_inspect::is_capturing() {
            let ord = rec.bound_graphics_variant.and_then(|id| {
                crate::frame_inspect::lookup_graphics_pso_ordinal(&obj.state.host, id)
            });
            rec.record_frame_inspect_skip("unbounded_psb_bitcast_draws", ord, reason)
        } else {
            None
        };
        drop(rec);
        if let Some((ev_idx, probes)) = pending_extents {
            super::super::recording::resolve_and_patch_psb_skip_extents(obj, ev_idx, &probes);
        }
        return;
    }
    let shadow_mode =
        obj.state.rt_control.diag_psb_uma_mode() == crate::rt_control::DiagPsbUmaMode::ShadowArena;
    let active_shadow = obj.state.shadow_arena().map(Arc::as_ref);
    if let Err(reason) = rec.prepare_graphics_shadow_state(host, active_shadow, shadow_mode) {
        reject(reason);
        return;
    }
    // The VA table upload has to happen outside the render pass.
    let va_shadow_safe = shadow_mode && rec.graphics_pso_mutating_va_translated;
    let prepared_va = match super::super::draws::prepare_va_table_for_mesh_draw(
        &mut rec,
        obj.state.va_table.as_ref(),
        &obj.state.buffer_addrs,
        host,
        va_shadow_safe,
    ) {
        Ok(prepared) => prepared,
        Err(reason) => {
            reject(reason);
            return;
        }
    };
    let Some(cmd) = rec.ensure_pass_open(host) else {
        if let Some(info) = rec.unavailable_graphics_pso {
            count_skipped();
            crate::trace::record_unavailable_pso_draw_skipped();
            crate::trace::trace_unavailable_pso_skipped(
                "dispatch_mesh",
                info.ordinal,
                info.stage,
                info.reason,
            );
            rec.note_skip(
                &obj.state,
                false,
                SkippedCall::DispatchMesh { groups },
                info,
            );
            if crate::frame_inspect::is_capturing() {
                rec.record_frame_inspect_skip("unavailable_pso_draws", info.ordinal, info.reason);
            }
        } else {
            reject("ensure_pass_open_failed");
        }
        return;
    };
    if let Err(reason) =
        rec.flush_graphics_root_with_shadow(&obj.state.host, cmd, active_shadow, shadow_mode)
    {
        reject(reason);
        return;
    }
    if let Err(reason) =
        super::super::draws::bind_prepared_va_table_for_mesh_draw(&mut rec, host, cmd, prepared_va)
    {
        reject(reason);
        return;
    }
    let dispatch = DispatchArgs::new(x, y, z);
    match host.draw_mesh_tasks(cmd, dispatch) {
        Ok(()) => {
            RECORDED.fetch_add(1, Ordering::Relaxed);
            crate::trace::record_mesh_draw_recorded();
            rec.push_replay_op(ReplayOpRef::DrawMeshTasks(dispatch));
            if crate::trace::d3d12_trace_enabled()
                && let Some(tex_id) = rec.bound_rtv0_tex_id
            {
                rec.last_drawn_rtv0 =
                    crate::resource::lookup_trace_rtv_resource(&obj.state.host, tex_id);
            }
        }
        // The device limits can be lower than D3D12's; only the host knows them.
        Err(GpuError::Unsupported("mesh group count")) => {
            crate::trace::record_mesh_draw_skipped();
            refuse(Refusal::DeviceGroupLimit, args);
        }
        Err(e) => {
            reject(crate::trace::classify_host_pipeline_error(&e));
            // As for an indirect draw: an unsupported draw leaves the list usable.
            if !matches!(e, GpuError::Unsupported(_)) {
                rec.record_err_for("DispatchMesh", Err(e));
            }
        }
    }
}

nyxia_guest_fn! {
/// Xbox slot 129: a direct `DispatchMesh(x, y, z)`.
///
/// The public method returns nothing. The slot keeps the signature of the discovery stubs and
/// returns zero, which suits a caller of either kind.
pub(in crate::cmdlist) unsafe extern "win64" fn xbox_cmdlist_ext_slot_129(
    this: *mut c_void,
    x: usize,
    y: usize,
    z: usize,
) -> i32 {
    trace_xbox_cmdlist_ext_slot_kind(129, this, x, y, z, XboxExtSlotTraceKind::DirectMeshDraw);
    dispatch_mesh(this, [x, y, z]);
    0
}
}
