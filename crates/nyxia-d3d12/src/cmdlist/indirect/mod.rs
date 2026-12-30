//! `ID3D12GraphicsCommandList::ExecuteIndirect` bridge to Gantry `HostGpu` indirect execution
//! and bounded CPU-side expansion for host-visible multi-argument command signatures.

mod multi_arg;
mod single_arg;

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use gantry_host_api::resource::GpuAddress;
use gantry_host_api::{BufferId, GpuError, GpuResult, HostGpu};

use crate::command_signature::{
    ID3D12CommandSignature, IndirectArgumentDesc, XBOX_EXT_105_ARGS_BYTES,
    is_live_command_signature,
};
use crate::resource::{
    BufferHandleResolution, ID3D12Resource, ResolvedBufferHandle, ResourceInner, is_active_resource,
};
use crate::trace::{
    ExecuteIndirectActionKind, classify_host_pipeline_error, record_execute_indirect_call,
    record_execute_indirect_recorded, record_execute_indirect_rejected,
    trace_cmdlist_execute_indirect, trace_cmdlist_execute_indirect_recorded,
    trace_cmdlist_execute_indirect_rejected, trace_cmdlist_execute_indirect_xbox_ext,
};
use crate::types::{D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105, D3D12_RESOURCE_DIMENSION_BUFFER};

use super::epoch_pin::EpochForLookup;
use super::{ID3D12GraphicsCommandList, is_active_cmdlist};
use multi_arg::execute_multi_arg_cpu_expanded;
use single_arg::{execute_single_arg_dispatch, execute_single_arg_graphics};

/// Returns `true` only for the supported 12-byte Xbox-origin extended indirect action (`0x69`),
/// which carries a standard `(ThreadGroupCountX, ThreadGroupCountY, ThreadGroupCountZ)` compute
/// indirect dispatch payload. Every other extended discriminant or byte size fails closed.
#[inline]
const fn is_xbox_ext_compute_dispatch(desc: IndirectArgumentDesc) -> bool {
    matches!(
        desc,
        IndirectArgumentDesc::XboxExtAction { ty, byte_size }
            if ty == D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105
                && byte_size == XBOX_EXT_105_ARGS_BYTES
    )
}

/// Most distinct multi-argument layouts logged by one process.
const MAX_LOGGED_MULTI_ARG_LAYOUTS: usize = 64;

/// The log line of a multi-argument command signature: each argument's kind and the layout indices
/// the signature itself declares. No argument values or addresses.
pub(super) fn multi_arg_line(arguments: &[IndirectArgumentDesc]) -> String {
    use IndirectArgumentDesc as Argument;
    let layout: Vec<String> = arguments
        .iter()
        .map(|argument| match *argument {
            Argument::Draw => "draw".to_owned(),
            Argument::DrawIndexed => "draw_indexed".to_owned(),
            Argument::Dispatch => "dispatch".to_owned(),
            Argument::VertexBufferView { slot } => format!("vertex_buffer_view(slot={slot})"),
            Argument::IndexBufferView => "index_buffer_view".to_owned(),
            Argument::Constant {
                root_parameter_index,
                dest_offset_in_32bit_values,
                num_32bit_values_to_set,
            } => format!(
                "constant(param={root_parameter_index},offset={dest_offset_in_32bit_values},\
                 count={num_32bit_values_to_set})"
            ),
            Argument::ConstantBufferView {
                root_parameter_index,
            } => format!("constant_buffer_view(param={root_parameter_index})"),
            Argument::ShaderResourceView {
                root_parameter_index,
            } => format!("shader_resource_view(param={root_parameter_index})"),
            Argument::UnorderedAccessView {
                root_parameter_index,
            } => format!("unordered_access_view(param={root_parameter_index})"),
            Argument::DispatchRays => "dispatch_rays".to_owned(),
            Argument::DispatchMesh => "dispatch_mesh".to_owned(),
            Argument::IncrementingConstant {
                root_parameter_index,
                dest_offset_in_32bit_values,
            } => format!(
                "incrementing_constant(param={root_parameter_index},\
                 offset={dest_offset_in_32bit_values})"
            ),
            Argument::XboxExtAction { ty, byte_size } => {
                format!("xbox_ext(type={ty},bytes={byte_size})")
            }
        })
        .collect();
    format!(
        "[nyxia-d3d12] execute_indirect_multi_arg args={} layout={}",
        layout.len(),
        layout.join(",")
    )
}

/// The layouts already logged, and whether there is room for more.
#[derive(Default)]
pub(super) struct MultiArgLog {
    full: AtomicBool,
    logged: Mutex<HashSet<Vec<IndirectArgumentDesc>>>,
}

impl MultiArgLog {
    /// The line to log for this signature, once per layout. A signature that was logged, or that
    /// no longer fits, costs neither an allocation nor formatting.
    pub(super) fn claim(&self, arguments: &[IndirectArgumentDesc]) -> Option<String> {
        if self.full.load(Ordering::Relaxed) {
            return None;
        }
        let mut logged = self.logged.lock().unwrap_or_else(|p| p.into_inner());
        if logged.len() >= MAX_LOGGED_MULTI_ARG_LAYOUTS || logged.contains(arguments) {
            return None;
        }
        logged.insert(arguments.to_vec());
        if logged.len() == MAX_LOGGED_MULTI_ARG_LAYOUTS {
            self.full.store(true, Ordering::Relaxed);
        }
        Some(multi_arg_line(arguments))
    }
}

static MULTI_ARG_LOG: LazyLock<MultiArgLog> = LazyLock::new(MultiArgLog::default);

#[inline]
fn classify_action_kind(desc: IndirectArgumentDesc) -> ExecuteIndirectActionKind {
    match desc {
        IndirectArgumentDesc::Draw => ExecuteIndirectActionKind::Draw,
        IndirectArgumentDesc::DrawIndexed => ExecuteIndirectActionKind::DrawIndexed,
        IndirectArgumentDesc::Dispatch => ExecuteIndirectActionKind::Dispatch,
        IndirectArgumentDesc::DispatchMesh => ExecuteIndirectActionKind::DispatchMesh,
        IndirectArgumentDesc::DispatchRays => ExecuteIndirectActionKind::DispatchRays,
        IndirectArgumentDesc::XboxExtAction { .. } => ExecuteIndirectActionKind::XboxExt,
        _ => ExecuteIndirectActionKind::Unknown,
    }
}

#[inline]
fn reject_indirect(
    kind: ExecuteIndirectActionKind,
    reason: &'static str,
    max_command_count: u32,
    has_count_buffer: bool,
) {
    record_execute_indirect_rejected(kind);
    trace_cmdlist_execute_indirect_rejected(kind, reason, max_command_count, has_count_buffer);
}

#[inline]
fn record_indirect_ok(
    kind: ExecuteIndirectActionKind,
    max_command_count: u32,
    has_count_buffer: bool,
    multi_arg: bool,
) {
    record_execute_indirect_recorded(kind);
    trace_cmdlist_execute_indirect_recorded(kind, max_command_count, has_count_buffer, multi_arg);
}

fn read_host_visible_range(
    host: &dyn HostGpu,
    buf_id: BufferId,
    offset: u64,
    len: u64,
) -> GpuResult<Vec<u8>> {
    let len_usize = usize::try_from(len).map_err(|_| GpuError::OutOfRange)?;
    if len_usize == 0 {
        return Ok(Vec::new());
    }
    let mut mapped = host.map_buffer(buf_id, offset, len)?;
    let mut out = vec![0u8; len_usize];
    let res = mapped.read(0, &mut out);
    host.unmap_buffer(mapped);
    res?;
    Ok(out)
}

struct ResolvedIndirectBuffer<'a> {
    inner: &'a Arc<ResourceInner>,
    buf_id: BufferId,
    host_offset: u64,
    host_addr: GpuAddress,
    span_bytes: u64,
}

/// What `ExecuteIndirect` found behind its buffers.
struct IndirectBuffers<'a> {
    arg: ResolvedBufferHandle,
    count: Option<ResolvedBufferHandle>,
    arg_host_off: u64,
    /// The direct bridge's buffers; `None` for a multi-argument signature.
    single: Option<(
        ResolvedIndirectBuffer<'a>,
        Option<ResolvedIndirectBuffer<'a>>,
    )>,
}

impl IndirectBuffers<'_> {
    /// Whether the buffers still lie where they were found: a memory call may have given an
    /// import up since.
    fn still_current(&self, arg: &ResourceInner, count: Option<&ResourceInner>) -> bool {
        let same =
            |inner: &ResourceInner, found| inner.current_live_buffer_no_import() == Some(found);
        same(arg, self.arg)
            && count
                .zip(self.count)
                .is_none_or(|(inner, found)| same(inner, found))
    }
}

nyxia_guest_fn! {
/// `ID3D12GraphicsCommandList::ExecuteIndirect` (public slot 59, Xbox slot 61).
pub(super) unsafe extern "win64" fn cmd_execute_indirect(
    this: *mut c_void,
    command_signature: *mut c_void,
    max_command_count: u32,
    argument_buffer: *mut c_void,
    argument_buffer_offset: u64,
    count_buffer: *mut c_void,
    count_buffer_offset: u64,
) {
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Record);
    let has_count_buffer = !count_buffer.is_null();
    record_execute_indirect_call();
    trace_cmdlist_execute_indirect(max_command_count, has_count_buffer);

    // 1. Validate live command list pointer before any dereference.
    if !is_active_cmdlist(this) {
        reject_indirect(
            ExecuteIndirectActionKind::Unknown,
            "invalid_cmdlist",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        reject_indirect(
            ExecuteIndirectActionKind::Unknown,
            "invalid_cmdlist",
            max_command_count,
            has_count_buffer,
        );
        return;
    };

    // 2. Validate live `ID3D12CommandSignature` pointer before any dereference.
    if !is_live_command_signature(command_signature) {
        reject_indirect(
            ExecuteIndirectActionKind::Unknown,
            "invalid_command_signature",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    // SAFETY: `is_live_command_signature` confirmed a live registered `ID3D12CommandSignature`.
    let Some(sig_obj) = (unsafe { ID3D12CommandSignature::from_raw(command_signature) }) else {
        reject_indirect(
            ExecuteIndirectActionKind::Unknown,
            "invalid_command_signature",
            max_command_count,
            has_count_buffer,
        );
        return;
    };

    let sig = &sig_obj.state;
    let Some(&terminal) = sig.arguments.last() else {
        reject_indirect(
            ExecuteIndirectActionKind::Unknown,
            "empty_command_signature",
            max_command_count,
            has_count_buffer,
        );
        return;
    };
    if !terminal.is_action() {
        reject_indirect(
            ExecuteIndirectActionKind::Unknown,
            "missing_terminal_action",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    let action_kind = classify_action_kind(terminal);
    if sig.arguments.len() > 1
        && let Some(line) = MULTI_ARG_LOG.claim(&sig.arguments)
    {
        eprintln!("{line}");
    }

    // Re-verify minimum required stride defensively using checked arithmetic.
    let mut min_required_stride = 0u32;
    for (idx, &arg) in sig.arguments.iter().enumerate() {
        let is_last = idx + 1 == sig.arguments.len();
        if !is_last && arg.is_action() {
            reject_indirect(
                action_kind,
                "non_terminal_action",
                max_command_count,
                has_count_buffer,
            );
            return;
        }
        let Some(sz) = arg.byte_size() else {
            reject_indirect(
                action_kind,
                "invalid_stride",
                max_command_count,
                has_count_buffer,
            );
            return;
        };
        let Some(next) = min_required_stride.checked_add(sz) else {
            reject_indirect(
                action_kind,
                "invalid_stride",
                max_command_count,
                has_count_buffer,
            );
            return;
        };
        min_required_stride = next;
    }
    if sig.byte_stride == 0 || min_required_stride == 0 || sig.byte_stride < min_required_stride {
        reject_indirect(
            action_kind,
            "invalid_stride",
            max_command_count,
            has_count_buffer,
        );
        return;
    }

    // 3. Validate live `argument_buffer` before any dereference.
    if !is_active_resource(argument_buffer) {
        reject_indirect(
            action_kind,
            "invalid_argument_buffer",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    // SAFETY: `is_active_resource` confirmed a live registered `ID3D12Resource`.
    let Some(arg_res) = (unsafe { ID3D12Resource::from_raw(argument_buffer) }) else {
        reject_indirect(
            action_kind,
            "invalid_argument_buffer",
            max_command_count,
            has_count_buffer,
        );
        return;
    };
    let arg_inner = &arg_res.state.inner;
    if arg_inner.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        reject_indirect(
            action_kind,
            "argument_buffer_not_buffer",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    if !arg_inner.is_buffer() {
        reject_indirect(
            action_kind,
            "argument_buffer_not_buffer",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    let arg_buffer_size = arg_inner.desc.width;

    // 4. Validate optional live `count_buffer` before any dereference.
    let count_info = if has_count_buffer {
        if !is_active_resource(count_buffer) {
            reject_indirect(
                action_kind,
                "invalid_count_buffer",
                max_command_count,
                true,
            );
            return;
        }
        // SAFETY: `is_active_resource` confirmed a live registered `ID3D12Resource`.
        let Some(cnt_res) = (unsafe { ID3D12Resource::from_raw(count_buffer) }) else {
            reject_indirect(
                action_kind,
                "invalid_count_buffer",
                max_command_count,
                true,
            );
            return;
        };
        let cnt_inner = &cnt_res.state.inner;
        if cnt_inner.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
            reject_indirect(
                action_kind,
                "count_buffer_not_buffer",
                max_command_count,
                true,
            );
            return;
        }
        if !cnt_inner.is_buffer() {
            reject_indirect(
                action_kind,
                "count_buffer_not_buffer",
                max_command_count,
                true,
            );
            return;
        }
        if !count_buffer_offset.is_multiple_of(4) {
            reject_indirect(
                action_kind,
                "unaligned_count_offset",
                max_command_count,
                true,
            );
            return;
        }
        let Some(cnt_end) = count_buffer_offset.checked_add(4) else {
            reject_indirect(
                action_kind,
                "count_span_overflow",
                max_command_count,
                true,
            );
            return;
        };
        if cnt_end > cnt_inner.desc.width {
            reject_indirect(action_kind, "count_buffer_oob", max_command_count, true);
            return;
        }
        Some(cnt_inner)
    } else {
        None
    };

    // 5. Reject recording onto a closed command list (even when `max_command_count == 0`) and pin
    // the recording epoch before resolving buffer handles so concurrent import eviction defers
    // buffer destruction until this command list finishes.
    let Some(epoch) = EpochForLookup::take_if_open(obj) else {
        reject_indirect(
            action_kind,
            "closed_cmdlist",
            max_command_count,
            has_count_buffer,
        );
        return;
    };

    // 6. Clean no-op after validation when `max_command_count == 0`.
    if max_command_count == 0 {
        if argument_buffer_offset > arg_buffer_size {
            reject_indirect(
                action_kind,
                "argument_buffer_oob",
                max_command_count,
                has_count_buffer,
            );
        }
        return;
    }

    // 7. Full argument span check with checked arithmetic:
    // `argument_buffer_offset + byte_stride * (max_command_count - 1) + min_required_stride <= arg_buffer_size`.
    let Some(required_span) = u64::from(sig.byte_stride)
        .checked_mul(u64::from(max_command_count - 1))
        .and_then(|s| s.checked_add(u64::from(min_required_stride)))
    else {
        reject_indirect(
            action_kind,
            "argument_span_overflow",
            max_command_count,
            has_count_buffer,
        );
        return;
    };
    let Some(arg_end) = argument_buffer_offset.checked_add(required_span) else {
        reject_indirect(
            action_kind,
            "argument_span_overflow",
            max_command_count,
            has_count_buffer,
        );
        return;
    };
    if arg_end > arg_buffer_size {
        reject_indirect(
            action_kind,
            "argument_buffer_oob",
            max_command_count,
            has_count_buffer,
        );
        return;
    }

    // 8. Unsupported terminal actions fail closed with bounded telemetry before any GPU/state touch.
    match terminal {
        IndirectArgumentDesc::XboxExtAction { ty, .. }
            if !is_xbox_ext_compute_dispatch(terminal) =>
        {
            record_execute_indirect_rejected(ExecuteIndirectActionKind::XboxExt);
            trace_cmdlist_execute_indirect_xbox_ext(ty, max_command_count, has_count_buffer);
            return;
        }
        IndirectArgumentDesc::DispatchRays => {
            reject_indirect(
                ExecuteIndirectActionKind::DispatchRays,
                "unsupported_dispatch_rays",
                max_command_count,
                has_count_buffer,
            );
            return;
        }
        _ => {}
    }

    // 9. Everything that refuses a call whatever its pipeline comes before any wait for one.
    // Multi-argument (state-changing) signatures are expanded on the CPU: no count buffer, and a
    // bounded, host-visible argument buffer.
    let multi = sig.arguments.len() > 1;
    if multi {
        if has_count_buffer {
            reject_indirect(
                action_kind,
                "multi_arg_count_buffer_unsupported",
                max_command_count,
                true,
            );
            return;
        }
        if let Some(reason) =
            multi_arg::refusal(terminal, arg_inner, max_command_count, required_span)
        {
            reject_indirect(action_kind, reason, max_command_count, false);
            return;
        }
    }

    // 10. Find the buffers in what is mapped now, with all that can refuse them. Multi-argument
    // signatures need the argument buffer only. A single argument goes straight to Gantry, at
    // `HostGpu::buffer_address(buf_id) + host_buffer_offset() + offset`, aligned to 4 bytes.
    let resolve = || {
        let arg = match arg_inner.resolve_buffer_handle("ExecuteIndirect") {
            BufferHandleResolution::Ready(handle) => handle,
            BufferHandleResolution::Refused(reason) => {
                reject_indirect(
                    action_kind,
                    reason.as_str(),
                    max_command_count,
                    has_count_buffer,
                );
                return None;
            }
            BufferHandleResolution::NotBuffer => {
                reject_indirect(
                    action_kind,
                    "argument_buffer_not_buffer",
                    max_command_count,
                    has_count_buffer,
                );
                return None;
            }
        };
        let arg_buf_id = arg.buf_id;
        let Some(arg_host_off) = arg.host_offset.checked_add(argument_buffer_offset) else {
            reject_indirect(
                action_kind,
                "host_offset_overflow",
                max_command_count,
                has_count_buffer,
            );
            return None;
        };
        let mut count_handle = None;
        let single = if multi {
            None
        } else {
            if !argument_buffer_offset.is_multiple_of(4) {
                reject_indirect(
                    action_kind,
                    "unaligned_argument_offset",
                    max_command_count,
                    has_count_buffer,
                );
                return None;
            }
            if !sig.byte_stride.is_multiple_of(4) {
                reject_indirect(
                    action_kind,
                    "unaligned_stride",
                    max_command_count,
                    has_count_buffer,
                );
                return None;
            }

            let arg_base = match obj.state.host.buffer_address(arg_buf_id) {
                Ok(addr) => addr,
                Err(e) => {
                    reject_indirect(
                        action_kind,
                        classify_host_pipeline_error(&e),
                        max_command_count,
                        has_count_buffer,
                    );
                    obj.state
                        .recording
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .record_err_for("ExecuteIndirect", Err(e));
                    return None;
                }
            };
            let Some(arg_addr) = arg_base.checked_add(arg_host_off) else {
                reject_indirect(
                    action_kind,
                    "host_address_overflow",
                    max_command_count,
                    has_count_buffer,
                );
                return None;
            };
            if !arg_addr.is_multiple_of(4) {
                reject_indirect(
                    action_kind,
                    "unaligned_argument_offset",
                    max_command_count,
                    has_count_buffer,
                );
                return None;
            }
            let resolved_arg = ResolvedIndirectBuffer {
                inner: arg_inner,
                buf_id: arg_buf_id,
                host_offset: arg_host_off,
                host_addr: arg_addr,
                span_bytes: required_span,
            };

            let resolved_count = if let Some(cnt_inner) = count_info {
                let cnt_resolved = match cnt_inner.resolve_buffer_handle("ExecuteIndirect") {
                    BufferHandleResolution::Ready(handle) => handle,
                    BufferHandleResolution::Refused(reason) => {
                        reject_indirect(action_kind, reason.as_str(), max_command_count, true);
                        return None;
                    }
                    BufferHandleResolution::NotBuffer => {
                        reject_indirect(
                            action_kind,
                            "count_buffer_not_buffer",
                            max_command_count,
                            true,
                        );
                        return None;
                    }
                };
                count_handle = Some(cnt_resolved);
                let cnt_buf_id = cnt_resolved.buf_id;
                let Some(cnt_host_off) = cnt_resolved
                    .host_offset
                    .checked_add(count_buffer_offset)
                else {
                    reject_indirect(action_kind, "host_offset_overflow", max_command_count, true);
                    return None;
                };
                let cnt_base = match obj.state.host.buffer_address(cnt_buf_id) {
                    Ok(addr) => addr,
                    Err(e) => {
                        reject_indirect(
                            action_kind,
                            classify_host_pipeline_error(&e),
                            max_command_count,
                            true,
                        );
                        obj.state
                            .recording
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .record_err_for("ExecuteIndirect", Err(e));
                        return None;
                    }
                };
                let Some(cnt_addr) = cnt_base.checked_add(cnt_host_off) else {
                    reject_indirect(
                        action_kind,
                        "host_address_overflow",
                        max_command_count,
                        true,
                    );
                    return None;
                };
                if !cnt_addr.is_multiple_of(4) {
                    reject_indirect(
                        action_kind,
                        "unaligned_count_offset",
                        max_command_count,
                        true,
                    );
                    return None;
                }
                Some(ResolvedIndirectBuffer {
                    inner: cnt_inner,
                    buf_id: cnt_buf_id,
                    host_offset: cnt_host_off,
                    host_addr: cnt_addr,
                    span_bytes: 4,
                })
            } else {
                None
            };
            Some((resolved_arg, resolved_count))
        };
        Some(IndirectBuffers {
            arg,
            count: count_handle,
            arg_host_off,
            single,
        })
    };
    let Some(mut found) = resolve() else {
        return;
    };

    // 11. Wait for a compute pipeline that is still compiling, and leave the call out if what it
    // reads may be stale.
    let indirect_dispatch = if matches!(terminal, IndirectArgumentDesc::Dispatch)
        || is_xbox_ext_compute_dispatch(terminal)
    {
        if sig
            .arguments
            .iter()
            .any(IndirectArgumentDesc::modifies_root_argument)
        {
            super::recording::IndirectDispatch::ChangesRoots
        } else {
            super::recording::IndirectDispatch::Exact
        }
    } else {
        super::recording::IndirectDispatch::None
    };
    // A memory call of the title does not wait for a compile. An epoch that only this call holds is
    // given back for the wait, and what was found above is looked at again after it.
    drop(epoch);
    if super::recording::before_indirect(
        this,
        obj,
        indirect_dispatch,
        [
            Some((arg_inner, argument_buffer_offset, required_span)),
            count_info.map(|count| (&**count, count_buffer_offset, 4)),
        ],
    ) {
        return;
    }
    let Some(epoch) = EpochForLookup::take_if_open(obj) else {
        reject_indirect(
            action_kind,
            "closed_cmdlist",
            max_command_count,
            has_count_buffer,
        );
        return;
    };
    if !found.still_current(arg_inner, count_info.map(|count| &**count)) {
        let Some(again) = resolve() else {
            return;
        };
        found = again;
    }
    let IndirectBuffers {
        arg,
        arg_host_off,
        single,
        ..
    } = found;
    let arg_buf_id = arg.buf_id;

    // 12. Flush pending CPU shadow / `GuestVaSync` writes on argument & count buffers before recording.
    if let Err(e) = arg_inner.flush_upload_if_mapped() {
        reject_indirect(
            action_kind,
            classify_host_pipeline_error(&e),
            max_command_count,
            has_count_buffer,
        );
        obj.state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .record_err_for("ExecuteIndirect", Err(e));
        return;
    }
    if let Some(cnt_inner) = count_info
        && let Err(e) = cnt_inner.flush_upload_if_mapped()
    {
        reject_indirect(
            action_kind,
            classify_host_pipeline_error(&e),
            max_command_count,
            true,
        );
        obj.state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .record_err_for("ExecuteIndirect", Err(e));
        return;
    }

    let Some((resolved_arg, resolved_count)) = single else {
        // Not only once something is recorded: a promotion or a copy to a shadow goes to the host
        // before it, and may be all that comes of the call.
        epoch.keep();
        execute_multi_arg_cpu_expanded(
            this,
            obj,
            &sig.arguments,
            terminal,
            action_kind,
            sig.byte_stride,
            max_command_count,
            arg_buf_id,
            arg_host_off,
            required_span,
        );
        return;
    };

    match terminal {
        IndirectArgumentDesc::Draw
        | IndirectArgumentDesc::DrawIndexed
        | IndirectArgumentDesc::DispatchMesh => {
            epoch.keep();
            execute_single_arg_graphics(
                obj,
                terminal,
                action_kind,
                sig.byte_stride,
                max_command_count,
                &resolved_arg,
                resolved_count.as_ref(),
            );
        }
        IndirectArgumentDesc::Dispatch => {
            epoch.keep();
            execute_single_arg_dispatch(
                obj,
                ExecuteIndirectActionKind::Dispatch,
                sig.byte_stride,
                max_command_count,
                &resolved_arg,
                resolved_count.as_ref(),
            );
        }
        desc if is_xbox_ext_compute_dispatch(desc) => {
            epoch.keep();
            execute_single_arg_dispatch(
                obj,
                ExecuteIndirectActionKind::XboxExt,
                sig.byte_stride,
                max_command_count,
                &resolved_arg,
                resolved_count.as_ref(),
            );
        }
        _ => {
            reject_indirect(
                action_kind,
                "unsupported_terminal",
                max_command_count,
                has_count_buffer,
            );
        }
    }
}
}
