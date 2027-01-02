//! `ID3D12GraphicsCommandList` constructors and lifecycle FFI handlers (`GetType`, `Close`,
//! `Reset`, `ClearState`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use gantry_host_api::command::CommandListKind;
use gantry_host_api::{BufferId, GpuError, GpuResult, HostGpu};

use crate::com::{ComObject, ComPtr, E_FAIL, E_INVALIDARG, HRESULT, S_OK};
use crate::heap::DescriptorRegistry;
use crate::host_handle::DeferredHostHandleReaper;
use crate::resource::DualDepthUavRegistry;
use crate::types::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_BUNDLE, D3D12_COMMAND_LIST_TYPE_COMPUTE,
    D3D12_COMMAND_LIST_TYPE_COPY,
};

use super::draws::cmd_set_pipeline_state;
use super::readback::flush_b4g4r4a4_readbacks_for_staging;
use super::recording::{InlineUploadBlock, PhaseRootState, Recording, ReplayLog, Segment};
use super::uma::{BufferAddressRegistry, UmaAutoImporter};
use super::va_table::GpuVaTableOwner;
use super::vtable::{
    CMDLIST_VTBL, ID3D12GraphicsCommandListVtbl, ID3D12XboxGraphicsCommandListVtbl,
    XBOX_CMDLIST_VTBL,
};
use super::xbox_slots;
use super::{CommandListState, ID3D12GraphicsCommandList, register_cmdlist};

pub(super) fn default_kind_for_type(ty: D3D12_COMMAND_LIST_TYPE) -> CommandListKind {
    match ty {
        D3D12_COMMAND_LIST_TYPE_COMPUTE => CommandListKind::Compute,
        D3D12_COMMAND_LIST_TYPE_COPY => CommandListKind::Copy,
        _ => CommandListKind::Direct,
    }
}

/// Create a new desktop `ID3D12GraphicsCommandList` COM object in the recording state.
pub fn new_command_list(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_command_list_with_reaper(
        host,
        descriptors,
        buffer_addrs,
        Arc::new(DeferredHostHandleReaper::new_detached()),
        list_type,
        initial_pso,
    )
}

/// Create a new desktop `ID3D12GraphicsCommandList` sharing the device's
/// [`DeferredHostHandleReaper`].
pub fn new_command_list_with_reaper(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_command_list_with_reaper_and_timeline(
        host,
        descriptors,
        buffer_addrs,
        deferred_host_handle_reaper,
        None,
        None,
        Arc::new(crate::rt_control::RtControlState::from_env()),
        None,
        list_type,
        initial_pso,
    )
}

/// Create a new desktop `ID3D12GraphicsCommandList` sharing the device's
/// [`DeferredHostHandleReaper`] and [`crate::resource::DeviceTimeline`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_command_list_with_reaper_and_timeline(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    device_timeline: Option<Arc<crate::resource::DeviceTimeline>>,
    va_table: Option<Arc<GpuVaTableOwner>>,
    rt_control: Arc<crate::rt_control::RtControlState>,
    rt_timestamps: Option<Arc<crate::rt_control::RtTimestampCollector>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_command_list_with_vtbl(
        &CMDLIST_VTBL,
        host,
        descriptors,
        buffer_addrs,
        Arc::new(RwLock::new(HashMap::new())),
        None,
        deferred_host_handle_reaper,
        device_timeline,
        va_table,
        rt_control,
        rt_timestamps,
        list_type,
        initial_pso,
        false,
    )
}

/// Create a new desktop `ID3D12GraphicsCommandList` sharing the device's
/// [`DeferredHostHandleReaper`] and [`crate::resource::DeviceTimeline`], initially in the closed
/// state (`ID3D12Device4::CreateCommandList1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_closed_command_list_with_reaper_and_timeline(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    device_timeline: Option<Arc<crate::resource::DeviceTimeline>>,
    va_table: Option<Arc<GpuVaTableOwner>>,
    rt_control: Arc<crate::rt_control::RtControlState>,
    rt_timestamps: Option<Arc<crate::rt_control::RtTimestampCollector>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_command_list_with_vtbl_and_allocator(
        &CMDLIST_VTBL,
        host,
        descriptors,
        buffer_addrs,
        Arc::new(RwLock::new(HashMap::new())),
        None,
        None,
        deferred_host_handle_reaper,
        device_timeline,
        va_table,
        rt_control,
        rt_timestamps,
        list_type,
        std::ptr::null_mut(),
        false,
        true,
    )
}

/// Create a new Xbox-origin `ID3D12GraphicsCommandList` COM object using
/// [`ID3D12XboxGraphicsCommandListVtbl`] (`XBOX_CMDLIST_VTBL`) in the recording state.
pub fn new_xbox_command_list(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_xbox_command_list_with_uma(
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        None,
        list_type,
        initial_pso,
    )
}

/// Create a new Xbox-origin `ID3D12GraphicsCommandList` COM object with an optional shared
/// [`UmaAutoImporter`] for zero-copy UMA guest-VA buffer resolution.
pub fn new_xbox_command_list_with_uma(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_xbox_command_list_with_uma_and_allocator(
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        uma_importer,
        None,
        list_type,
        initial_pso,
    )
}

/// Create a new Xbox-origin `ID3D12GraphicsCommandList` COM object with an optional shared
/// [`UmaAutoImporter`] and an optional [`crate::exports::GuestResourceAllocator`] backing
/// slot-148 inline command-buffer upload allocations.
#[allow(clippy::too_many_arguments)]
pub fn new_xbox_command_list_with_uma_and_allocator(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    resource_allocator: Option<Arc<dyn crate::exports::GuestResourceAllocator>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_xbox_command_list_with_uma_allocator_and_reaper(
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        uma_importer,
        resource_allocator,
        Arc::new(DeferredHostHandleReaper::new_detached()),
        list_type,
        initial_pso,
    )
}

/// Create a new Xbox-origin `ID3D12GraphicsCommandList` sharing the device's
/// [`DeferredHostHandleReaper`].
#[allow(clippy::too_many_arguments)]
pub fn new_xbox_command_list_with_uma_allocator_and_reaper(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    resource_allocator: Option<Arc<dyn crate::exports::GuestResourceAllocator>>,
    deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        uma_importer,
        resource_allocator,
        deferred_host_handle_reaper,
        None,
        None,
        Arc::new(crate::rt_control::RtControlState::from_env()),
        None,
        list_type,
        initial_pso,
    )
}

/// Create a new Xbox-origin `ID3D12GraphicsCommandList` sharing the device's
/// [`DeferredHostHandleReaper`] and [`crate::resource::DeviceTimeline`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    resource_allocator: Option<Arc<dyn crate::exports::GuestResourceAllocator>>,
    deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    device_timeline: Option<Arc<crate::resource::DeviceTimeline>>,
    va_table: Option<Arc<GpuVaTableOwner>>,
    rt_control: Arc<crate::rt_control::RtControlState>,
    rt_timestamps: Option<Arc<crate::rt_control::RtTimestampCollector>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    // SAFETY: `ID3D12XboxGraphicsCommandListVtbl` and `ID3D12GraphicsCommandListVtbl` are both
    // `#[repr(C)]` structs of exactly 256 non-null `extern "win64"` function pointers (verified by
    // compile-time assertions above). `ComObject::new` stores the pointer (or copies 256 `usize`
    // words when wrapping), and `IUnknown` slots `0..=2` use
    // `unknown_vtbl::<ID3D12GraphicsCommandListVtbl, CommandListState>()` so `Release` drops the
    // exact same `ComObject<ID3D12GraphicsCommandListVtbl, CommandListState>` allocation. No Rust
    // code dereferences shifted desktop fields through `obj.vtbl` on an Xbox command list.
    let vtbl: &'static ID3D12GraphicsCommandListVtbl = unsafe {
        &*(&XBOX_CMDLIST_VTBL as *const ID3D12XboxGraphicsCommandListVtbl
            as *const ID3D12GraphicsCommandListVtbl)
    };
    new_command_list_with_vtbl_and_allocator(
        vtbl,
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        uma_importer,
        resource_allocator,
        deferred_host_handle_reaper,
        device_timeline,
        va_table,
        rt_control,
        rt_timestamps,
        list_type,
        initial_pso,
        true,
        false,
    )
}

/// Create a new Xbox-origin `ID3D12GraphicsCommandList` sharing the device's
/// [`DeferredHostHandleReaper`] and [`crate::resource::DeviceTimeline`], initially in the closed
/// state (`ID3D12Device4::CreateCommandList1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_closed_xbox_command_list_with_uma_allocator_reaper_and_timeline(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    resource_allocator: Option<Arc<dyn crate::exports::GuestResourceAllocator>>,
    deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    device_timeline: Option<Arc<crate::resource::DeviceTimeline>>,
    va_table: Option<Arc<GpuVaTableOwner>>,
    rt_control: Arc<crate::rt_control::RtControlState>,
    rt_timestamps: Option<Arc<crate::rt_control::RtTimestampCollector>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    // SAFETY: Identical layout guarantee to `new_xbox_command_list_with_uma_allocator_reaper_and_timeline`.
    let vtbl: &'static ID3D12GraphicsCommandListVtbl = unsafe {
        &*(&XBOX_CMDLIST_VTBL as *const ID3D12XboxGraphicsCommandListVtbl
            as *const ID3D12GraphicsCommandListVtbl)
    };
    new_command_list_with_vtbl_and_allocator(
        vtbl,
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        uma_importer,
        resource_allocator,
        deferred_host_handle_reaper,
        device_timeline,
        va_table,
        rt_control,
        rt_timestamps,
        list_type,
        std::ptr::null_mut(),
        true,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn new_command_list_with_vtbl(
    vtbl: &'static ID3D12GraphicsCommandListVtbl,
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    device_timeline: Option<Arc<crate::resource::DeviceTimeline>>,
    va_table: Option<Arc<GpuVaTableOwner>>,
    rt_control: Arc<crate::rt_control::RtControlState>,
    rt_timestamps: Option<Arc<crate::rt_control::RtTimestampCollector>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
    is_xbox: bool,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_command_list_with_vtbl_and_allocator(
        vtbl,
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        uma_importer,
        None,
        deferred_host_handle_reaper,
        device_timeline,
        va_table,
        rt_control,
        rt_timestamps,
        list_type,
        initial_pso,
        is_xbox,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn new_command_list_with_vtbl_and_allocator(
    vtbl: &'static ID3D12GraphicsCommandListVtbl,
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    resource_allocator: Option<Arc<dyn crate::exports::GuestResourceAllocator>>,
    deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    device_timeline: Option<Arc<crate::resource::DeviceTimeline>>,
    va_table: Option<Arc<GpuVaTableOwner>>,
    rt_control: Arc<crate::rt_control::RtControlState>,
    rt_timestamps: Option<Arc<crate::rt_control::RtTimestampCollector>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
    is_xbox: bool,
    start_closed: bool,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    let (segments, replay_log) = if start_closed {
        (Vec::new(), ReplayLog::new())
    } else {
        let kind = default_kind_for_type(list_type);
        let id = crate::queue::acquire_pooled_command_list(&*host, kind)?;
        if let Err(e) = host.begin_command_list(id) {
            crate::queue::destroy_failed_command_list(&*host, id);
            return Err(e);
        }
        let mut replay_log = ReplayLog::new();
        replay_log.begin_segment(kind);
        (
            vec![Segment {
                id: Some(id),
                kind,
                ended: false,
                dispatch_count: 0,
                has_recorded_work: false,
                value_waits: Vec::new(),
                bop_writes: Vec::new(),
            }],
            replay_log,
        )
    };
    let has_recording_epoch = Arc::new(AtomicBool::new(false));
    let rec = Recording {
        list_type,
        is_xbox,
        segments,
        replay_log,
        pass_colors_scratch: Vec::new(),
        has_split_compute_segments: false,
        seal_segment_before_next_work: false,
        has_value_sync: false,
        scratch_buffers: Vec::new(),
        inline_upload_blocks: Vec::new(),
        scratch_retire_tickets: Vec::new(),
        reset_gen: 0,
        deferred_in_flight: 0,
        deferred_reset_scratch: Vec::new(),
        deferred_reset_inline: Vec::new(),
        deferred_reset_tickets: Vec::new(),
        pending_b4g4r4a4_readbacks: Vec::new(),
        pending_xbox_texture_transitions: Vec::new(),
        pending_texture_state_transitions: Vec::new(),
        pending_bop_writes: Vec::new(),
        pending_uma_copies: Vec::new(),
        pending_query_resolves: Vec::new(),
        bound_table_ranges: Vec::new(),
        closed: start_closed,
        submitted_since_reset: false,
        in_pass: false,
        device_timeline,
        recording_epoch: None,
        has_recording_epoch: Arc::clone(&has_recording_epoch),
        bound_rtvs: Vec::new(),
        bound_rtv0_dims: None,
        bound_common_area: None,
        bound_rtv0_tex_id: None,
        last_drawn_rtv0: None,
        bound_dsv: None,
        compute_root: PhaseRootState::default(),
        graphics_root: PhaseRootState::default(),
        compute_pso: None,
        compute_pso_template_id: None,
        host_active_phase: None,
        host_bound_compute_pso: None,
        compute_workgroup_size: [1, 1, 1],
        compute_pso_uses_unrooted_bda: false,
        compute_pso_uses_directly_indexed_heap: true,
        compute_pso_uses_va_translated_bda: false,
        binds_va_pipeline: false,
        compute_pso_uses_bvh_software_traversal: false,
        compute_pso_shader_digest: None,
        compute_pso_va_table_root_param: None,
        compute_pso_bvh_telemetry_root_param: None,
        recorded_rt_timestamps: Vec::new(),
        pending_va_table_uploads: Vec::new(),
        loop3_scans: Default::default(),
        oldest_va_table_shadow_generation: None,
        last_va_table_binding: None,
        last_shadow_safe_va_table_binding: None,
        bound_va_table_state: None,
        segment_bound_descriptor_params: HashSet::new(),
        compute_pso_uses_unguarded_psb_bitcast: false,
        compute_pso_uses_guarded_mutating_psb_bitcast: false,
        compute_pso_uses_unbounded_psb_bitcast: false,
        compute_pso_mutating_root_param_mask: 0,
        compute_pso_mutating_unknown_root: true,
        compute_pso_mutating_va_translated: false,
        compute_pso_mutating_root_const_va_pairs: Arc::from([]),
        compute_pso_mutating_root_const_shifted_vas: Arc::from([]),
        compute_pso_mutating_indirect_va_descs: Arc::from([]),
        graphics_pso: None,
        graphics_pso_uses_unrooted_bda: false,
        graphics_pso_uses_directly_indexed_heap: true,
        graphics_pso_uses_va_translated_bda: false,
        graphics_pso_va_table_root_param: None,
        graphics_pso_uses_unguarded_psb_bitcast: false,
        graphics_pso_uses_guarded_mutating_psb_bitcast: false,
        graphics_pso_uses_unbounded_psb_bitcast: false,
        graphics_pso_mutating_root_param_mask: 0,
        graphics_pso_mutating_unknown_root: true,
        graphics_pso_mutating_va_translated: false,
        diag_psb_uma_admitted_in_list: false,
        recorded_mutating_shadow_subranges: Vec::new(),
        recorded_traversal_roots: Vec::new(),
        telemetry_shaders: Vec::new(),
        last_shadow_generation: 0,
        last_graphics_shadow_generation: 0,
        last_ia_shadow_generation: 0,
        ia_shadow_redirected: false,
        shadow_chunks_in_indirect_state: Vec::new(),
        unavailable_compute_pso: None,
        unavailable_graphics_pso: None,
        skips: Default::default(),
        bound_graphics_variant: None,
        topology: None,
        raw_topology: 0,
        descriptor_heaps: Vec::new(),
        bound_cbv_srv_uav_heap: None,
        retained_cbv_srv_uav_heaps: Vec::new(),
        retained_compute_pipelines: Vec::new(),
        retained_graphics_pipelines: Vec::new(),
        retained_mesh_pipelines: Vec::new(),
        retained_descriptor_heaps: Vec::new(),
        uses_directly_indexed_heap: false,
        retained_root_signatures: Vec::new(),
        viewports: Vec::new(),
        scissors: Vec::new(),
        stencil_ref: None,
        blend_factor: None,
        depth_bounds: None,
        vertex_buffers: Vec::new(),
        guest_vertex_buffers: BTreeMap::new(),
        index_buffer: None,
        guest_index_buffer: None,
        last_error: None,
        last_error_op: None,
        ext_slot_131: None,
        ext_slot_132: None,
        ext_slot_131_accepted: 0,
        ext_slot_132_accepted: 0,
        local_skip_events: Vec::new(),
        local_indirect_captures: Vec::new(),
    };
    let ptr = ComObject::new(
        vtbl,
        CommandListState {
            _live: crate::mem_ledger::LiveObject::command_list(),
            inline_header_scratch: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            deferred_host_handle_reaper,
            descriptors,
            buffer_addrs,
            dual_depth_uav_textures,
            uma_importer,
            guest_logical_extent_query: std::sync::OnceLock::new(),
            resource_allocator,
            va_table,
            rt_control,
            rt_timestamps,
            skip_textures: std::sync::OnceLock::new(),
            shadow_arena: std::sync::OnceLock::new(),
            bvh_telemetry: std::sync::OnceLock::new(),
            is_xbox,
            recording: Mutex::new(rec),
            has_recording_epoch,
            com_this: AtomicUsize::new(0),
            device: Default::default(),
        },
    );
    let this = ptr.as_void_ptr();
    ptr.state.com_this.store(this as usize, Ordering::Release);
    register_cmdlist(this);
    if !initial_pso.is_null() {
        // SAFETY: Caller passed a valid `ID3D12PipelineState` or null.
        unsafe { cmd_set_pipeline_state(ptr.as_void_ptr(), initial_pso) };
    }
    Ok(ptr)
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return 0;
    };
    obj.state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .list_type
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_close(this: *mut c_void) -> HRESULT {
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Record);
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::record_cmdlist_close_error();
        crate::trace::trace_cmdlist_lifecycle_error("Close", "null_this");
        return E_INVALIDARG;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        crate::trace::record_cmdlist_close_error();
        crate::trace::trace_cmdlist_lifecycle_error("Close", "already_closed");
        return E_INVALIDARG;
    }
    rec.end_pass_if_active(&*obj.state.host);
    if let Some(seg) = rec.segments.last_mut() {
        if !seg.ended {
            let seg_id = seg.id;
            let seg_kind = seg.kind;
            if let Some(seg_id) = seg_id {
                if seg_kind != gantry_host_api::command::CommandListKind::Copy {
                    let restore_res =
                        rec.restore_shadow_indirect_chunks_to_uav(&*obj.state.host, seg_id);
                    rec.record_err_for("ShadowRestoreIndirectChunks", restore_res);
                }
                let r = obj.state.host.end_command_list(seg_id);
                if let Some(seg) = rec.segments.last_mut() {
                    seg.ended = true;
                }
                rec.record_err_for("EndCommandList", r);
            } else {
                seg.ended = true;
            }
        }
    }
    let mut inline_flush_err = None;
    for block in &rec.inline_upload_blocks {
        if let Err(e) = block.flush_on_close(&*obj.state.host)
            && inline_flush_err.is_none()
        {
            inline_flush_err = Some(e);
        }
    }
    if let Some(e) = inline_flush_err {
        rec.record_err_for("FlushInlineUpload", Err(e));
    }
    rec.closed = true;
    xbox_slots::probe_slot_args_on_close(this, &rec);
    if let Some(err) = rec.last_error.as_ref() {
        // Nothing is submitted during a quiet exit, so a list the closed session could not
        // close does no harm.
        if crate::exports::refused_by_quiet_exit(&*obj.state.host, err) {
            return S_OK;
        }
        crate::trace::record_cmdlist_close_error();
        crate::trace::report_failed_close(err, rec.last_error_op);
        crate::trace::trace_cmdlist_lifecycle_error_with_first_op(
            "Close",
            crate::trace::classify_host_pipeline_error(err),
            rec.last_error_op,
        );
        E_FAIL
    } else {
        S_OK
    }
}
}

/// Shared reset implementation for standard `ID3D12GraphicsCommandList::Reset` (slot 10) and
/// Xbox `ResetX` (slot 139).
pub(super) unsafe fn cmd_reset_inner(
    this: *mut c_void,
    _allocator: *mut c_void,
    initial_pso: *mut c_void,
) -> HRESULT {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::record_cmdlist_reset_error();
        crate::trace::trace_cmdlist_lifecycle_error("Reset", "null_this");
        return E_INVALIDARG;
    };
    let deferred_reaper = obj.state.deferred_buffer_reaper();
    let has_timeline_reaper = deferred_reaper.as_ref().is_some_and(|r| r.has_timeline());
    let (needs_retire_wait, was_submitted_without_tickets, tickets_to_wait) = {
        let rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let is_deferred = rec.deferred_in_flight > 0;
        let has_scratch = !rec.scratch_buffers.is_empty();
        let has_inline = !rec.inline_upload_blocks.is_empty();
        let has_rt_ts = !rec.recorded_rt_timestamps.is_empty();
        let submitted_without_tickets =
            !is_deferred && rec.submitted_since_reset && rec.scratch_retire_tickets.is_empty();
        let inline_needs_wait = has_inline && (!has_timeline_reaper || submitted_without_tickets);
        let tickets = if is_deferred {
            Vec::new()
        } else if has_inline && !has_timeline_reaper {
            // Without a timeline-backed `DeferredBufferReaper`, inline upload blocks must wait on
            // all recorded queue timeline tickets before `destroy_after_quiesce`.
            rec.scratch_retire_tickets.clone()
        } else if has_scratch && rec.scratch_retire_tickets.len() > 1 {
            rec.scratch_retire_tickets[..rec.scratch_retire_tickets.len() - 1].to_vec()
        } else {
            Vec::new()
        };
        (
            !is_deferred && (has_scratch || inline_needs_wait || has_rt_ts),
            submitted_without_tickets,
            tickets,
        )
    };
    let mut waited_tickets: Vec<(Arc<crate::queue::ScratchBufferReaper>, u64)> = Vec::new();
    let mut waited_idle = false;
    // Set when the closed session of a quiet exit refused a wait. The GPU may still be using
    // what the list owns, so nothing it owns may be destroyed or reused.
    let mut wait_refused = false;
    if needs_retire_wait {
        if !tickets_to_wait.is_empty() {
            // Wait on recorded queue timeline fences before destroying inline upload blocks (or
            // before retiring scratch buffers across multiple queues). On failure, leave the list
            // intact (fail closed).
            for (reaper, ticket) in tickets_to_wait {
                if let Err(error) = reaper.wait_and_reap_ticket(ticket) {
                    if crate::exports::refused_by_quiet_exit(&*obj.state.host, &error) {
                        wait_refused = true;
                        break;
                    }
                    crate::trace::record_cmdlist_reset_error();
                    crate::trace::trace_cmdlist_lifecycle_error(
                        "Reset",
                        "scratch_fence_wait_failed",
                    );
                    return E_FAIL;
                }
                waited_tickets.push((reaper, ticket));
            }
        } else if was_submitted_without_tickets {
            // Fallback for command lists submitted directly via raw `HostGpu::submit` outside
            // `CommandQueue`: wait for GPU quiescence before resetting/destroying buffers.
            match obj.state.host.wait_idle() {
                Ok(()) => waited_idle = true,
                Err(error) if crate::exports::refused_by_quiet_exit(&*obj.state.host, &error) => {
                    wait_refused = true;
                }
                Err(_) => {
                    crate::trace::record_cmdlist_reset_error();
                    crate::trace::trace_cmdlist_lifecycle_error("Reset", "wait_idle_failed");
                    return E_FAIL;
                }
            }
        }
    }
    let (
        drained,
        drained_inline,
        retire_tickets,
        submitted_without_tickets,
        unsubmitted_rt_ts,
        retired_segs,
        swapped_main_seg,
        begin_err,
        is_deferred_reset,
    ) = {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let is_deferred = rec.deferred_in_flight > 0;
        let has_unwaited_inline = !is_deferred
            && !rec.inline_upload_blocks.is_empty()
            && ((rec.submitted_since_reset
                && rec.scratch_retire_tickets.is_empty()
                && !waited_idle)
                || (!has_timeline_reaper
                    && rec.scratch_retire_tickets.iter().any(|(r, t)| {
                        !waited_tickets
                            .iter()
                            .any(|(wr, wt)| Arc::ptr_eq(r, wr) && *wt >= *t)
                    })));
        let has_unwaited_rt_ts = !rec.recorded_rt_timestamps.is_empty()
            && rec.submitted_since_reset
            && rec.scratch_retire_tickets.is_empty()
            && !waited_idle;
        if !wait_refused && (has_unwaited_inline || has_unwaited_rt_ts) {
            crate::trace::record_cmdlist_reset_error();
            crate::trace::trace_cmdlist_lifecycle_error("Reset", "concurrent_submit_during_reset");
            return E_FAIL;
        }
        // A list from `CreateCommandList1` has no segment before its first `Reset`.
        let kept = rec.segments.len().min(1);
        let retired_segs: Vec<(gantry_host_api::CommandListId, CommandListKind)> = rec
            .segments
            .drain(kept..)
            .filter_map(|seg| seg.id.map(|id| (id, seg.kind)))
            .collect();
        let wanted = default_kind_for_type(rec.list_type);
        let main_in_flight_ticket = if !wait_refused
            && !is_deferred
            && !waited_idle
            && rec.submitted_since_reset
            && !rec.scratch_retire_tickets.is_empty()
        {
            let ticket =
                crate::queue::CmdlistTicket::from_retire_tickets(&rec.scratch_retire_tickets);
            (!ticket.is_ready_variant()).then_some(ticket)
        } else {
            None
        };
        let mut swapped_main_seg: Option<(
            gantry_host_api::CommandListId,
            CommandListKind,
            crate::queue::CmdlistTicket,
        )> = None;
        let (seg_id, seg_kind) = if let Some(seg) = rec.segments.first_mut() {
            let (id, kind) = if let Some(existing_id) = seg.id {
                if seg.kind == wanted
                    && let Some(ticket) = main_in_flight_ticket
                    && let Some(pool) = crate::queue::lookup_cmdlist_pool(&*obj.state.host)
                    && !pool.is_ticket_complete_now(&ticket)
                    && let Some(fresh_id) = pool.try_acquire_recorded_ready(wanted)
                {
                    swapped_main_seg = Some((existing_id, seg.kind, ticket));
                    seg.id = Some(fresh_id);
                    (fresh_id, wanted)
                } else {
                    let _ = obj.state.host.reset_command_list(existing_id);
                    (existing_id, seg.kind)
                }
            } else {
                // Previous segment handle was transferred directly to `ValueSyncScheduler`;
                // acquire a completed pooled handle (or allocate a fresh host command list)
                // without touching the in-flight handle.
                let Ok(new_id) =
                    crate::queue::acquire_pooled_command_list(&*obj.state.host, wanted)
                else {
                    crate::trace::record_cmdlist_reset_error();
                    crate::trace::trace_cmdlist_lifecycle_error("Reset", "create_segment_failed");
                    return E_FAIL;
                };
                seg.id = Some(new_id);
                seg.kind = wanted;
                (new_id, wanted)
            };
            seg.ended = false;
            seg.dispatch_count = 0;
            seg.has_recorded_work = false;
            seg.value_waits.clear();
            seg.bop_writes.clear();
            (id, kind)
        } else {
            let Ok(id) = crate::queue::acquire_pooled_command_list(&*obj.state.host, wanted) else {
                crate::trace::record_cmdlist_reset_error();
                crate::trace::trace_cmdlist_lifecycle_error("Reset", "create_segment_failed");
                return E_FAIL;
            };
            rec.segments.push(Segment {
                id: Some(id),
                kind: wanted,
                ended: false,
                dispatch_count: 0,
                has_recorded_work: false,
                value_waits: Vec::new(),
                bop_writes: Vec::new(),
            });
            (id, wanted)
        };
        rec.replay_log.reset_and_begin(seg_kind);
        rec.pass_colors_scratch.clear();
        let (drained, drained_inline, retire_tickets) = if is_deferred {
            let rec = &mut *rec;
            rec.deferred_reset_scratch
                .extend(rec.scratch_buffers.drain(..));
            rec.deferred_reset_inline
                .append(&mut rec.inline_upload_blocks);
            let old_tickets: Vec<_> = rec.scratch_retire_tickets.drain(..).collect();
            for (reaper, ticket) in old_tickets {
                if let Some((_, existing)) = rec
                    .deferred_reset_tickets
                    .iter_mut()
                    .find(|(r, _)| Arc::ptr_eq(r, &reaper))
                {
                    *existing = (*existing).max(ticket);
                } else {
                    rec.deferred_reset_tickets.push((reaper, ticket));
                }
            }
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            let drained: Vec<BufferId> = rec.scratch_buffers.drain(..).collect();
            let drained_inline: Vec<InlineUploadBlock> =
                std::mem::take(&mut rec.inline_upload_blocks);
            let retire_tickets = std::mem::take(&mut rec.scratch_retire_tickets);
            (drained, drained_inline, retire_tickets)
        };
        rec.reset_gen = rec.reset_gen.wrapping_add(1);
        let submitted_without_tickets =
            !is_deferred && rec.submitted_since_reset && retire_tickets.is_empty();
        let was_submitted_since_reset = rec.submitted_since_reset;
        let unsubmitted_rt_ts = std::mem::take(&mut rec.recorded_rt_timestamps);
        rec.pending_b4g4r4a4_readbacks.clear();
        rec.pending_xbox_texture_transitions.clear();
        rec.pending_texture_state_transitions.clear();
        rec.pending_bop_writes.clear();
        rec.pending_uma_copies.clear();
        rec.pending_query_resolves.clear();
        rec.bound_table_ranges.clear();
        rec.pending_va_table_uploads.clear();
        rec.loop3_scans.clear();
        rec.oldest_va_table_shadow_generation = None;
        rec.binds_va_pipeline = false;
        rec.last_va_table_binding = None;
        rec.last_shadow_safe_va_table_binding = None;
        rec.bound_va_table_state = None;
        rec.segment_bound_descriptor_params.clear();
        rec.host_active_phase = None;
        rec.host_bound_compute_pso = None;
        rec.release_recording_epoch();
        // A refusal by the closed session still counts as a reset: the list gets the same clean
        // state, and the session refuses whatever is recorded into it.
        let begin_err = obj
            .state
            .host
            .begin_command_list(seg_id)
            .is_err_and(|error| !crate::exports::refused_by_quiet_exit(&*obj.state.host, &error));
        if !begin_err {
            rec.has_split_compute_segments = false;
            rec.seal_segment_before_next_work = false;
            rec.has_value_sync = false;
            rec.closed = false;
            rec.submitted_since_reset = false;
            rec.in_pass = false;
            rec.clear_binding_state();
            rec.last_drawn_rtv0 = None;
            rec.diag_psb_uma_admitted_in_list = false;
            rec.recorded_mutating_shadow_subranges.clear();
            rec.recorded_traversal_roots.clear();
            rec.telemetry_shaders.clear();
            rec.shadow_chunks_in_indirect_state.clear();
            rec.retained_cbv_srv_uav_heaps.clear();
            rec.retained_compute_pipelines.clear();
            rec.retained_graphics_pipelines.clear();
            rec.retained_mesh_pipelines.clear();
            rec.retained_descriptor_heaps.clear();
            rec.uses_directly_indexed_heap = false;
            rec.retained_root_signatures.clear();
            rec.last_error = None;
            rec.last_error_op = None;
            rec.local_skip_events.clear();
            rec.skips = Default::default();
            rec.local_indirect_captures.clear();
            obj.state.zero_inline_header_scratch();
        }
        (
            drained,
            drained_inline,
            retire_tickets,
            (submitted_without_tickets, was_submitted_since_reset),
            unsubmitted_rt_ts,
            retired_segs,
            swapped_main_seg,
            begin_err,
            is_deferred,
        )
    };
    let (submitted_without_tickets, was_submitted_since_reset) = submitted_without_tickets;
    if let Some((old_id, old_kind, old_ticket)) = swapped_main_seg {
        crate::queue::retire_pooled_command_list(&*obj.state.host, old_id, old_kind, old_ticket);
    }
    if !retired_segs.is_empty() {
        if wait_refused
            || is_deferred_reset
            || (was_submitted_since_reset && !waited_idle && retire_tickets.is_empty())
        {
            for (id, _) in retired_segs {
                crate::queue::destroy_failed_command_list(&*obj.state.host, id);
            }
        } else {
            let seg_ticket = if !was_submitted_since_reset || waited_idle {
                crate::queue::CmdlistTicket::Ready
            } else {
                crate::queue::CmdlistTicket::from_retire_tickets(&retire_tickets)
            };
            for (id, kind) in retired_segs {
                crate::queue::retire_pooled_command_list(
                    &*obj.state.host,
                    id,
                    kind,
                    seg_ticket.clone(),
                );
            }
        }
    }
    if !wait_refused
        && !unsubmitted_rt_ts.is_empty()
        && let Some(collector) = obj.state.rt_timestamps.as_ref()
    {
        // `has_unwaited_rt_ts` above already verified `!submitted_without_tickets || waited_idle`,
        // so every drained slot is guaranteed safe to release back into the ring.
        collector.release_unsubmitted_slots(&unsubmitted_rt_ts);
    }
    super::retire_inline_upload_blocks(
        &*obj.state.host,
        &obj.state.buffer_addrs,
        deferred_reaper.as_deref(),
        drained_inline,
        wait_refused,
    );
    if !wait_refused && !drained.is_empty() {
        let mut retire_tickets = retire_tickets;
        if let Some((last_reaper, last_ticket)) = retire_tickets.pop() {
            last_reaper.retire(last_ticket, drained);
        } else if submitted_without_tickets {
            flush_b4g4r4a4_readbacks_for_staging(&obj.state.host, &drained);
            for buf_id in drained {
                obj.state.host.destroy_buffer(buf_id);
            }
        } else {
            for buf_id in drained {
                obj.state.host.destroy_buffer(buf_id);
            }
        }
    }
    if begin_err {
        crate::trace::record_cmdlist_reset_error();
        crate::trace::trace_cmdlist_lifecycle_error("Reset", "begin_failed");
        return E_FAIL;
    }
    if !initial_pso.is_null() {
        // SAFETY: Valid `ID3D12PipelineState` or null.
        unsafe { cmd_set_pipeline_state(this, initial_pso) };
    }
    S_OK
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_reset(
    this: *mut c_void,
    allocator: *mut c_void,
    initial_pso: *mut c_void,
) -> HRESULT {
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Reset);
    // SAFETY: Caller passes a valid command list pointer and optional PSO pointer.
    unsafe { cmd_reset_inner(this, allocator, initial_pso) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_clear_state(this: *mut c_void, pso: *mut c_void) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if rec.closed {
            return;
        }
        if rec.list_type == D3D12_COMMAND_LIST_TYPE_BUNDLE {
            // Public D3D12 contract: calling `ClearState` on a bundle is invalid and causes
            // `Close` to return `E_FAIL`.
            rec.record_err_for(
                "ClearState",
                Err(GpuError::InvalidArgument("clear_state_on_bundle")),
            );
            return;
        }
        if rec.list_type == D3D12_COMMAND_LIST_TYPE_COPY {
            return;
        }
        rec.end_pass_if_active(&*obj.state.host);
        rec.clear_binding_state();
        // Preserve every piece of state belonging to already-recorded commands or the active
        // open host segment: `segments`, `has_split_compute_segments`,
        // `seal_segment_before_next_work`, `has_value_sync`, `scratch_buffers`,
        // `inline_upload_blocks`, `scratch_retire_tickets`, `recording_epoch`,
        // `pending_b4g4r4a4_readbacks`, `pending_xbox_texture_transitions`,
        // `pending_texture_state_transitions`, `pending_bop_writes`, `pending_uma_copies`,
        // `pending_query_resolves`, `bound_table_ranges`, `pending_va_table_uploads`,
        // `loop3_scans`, `oldest_va_table_shadow_generation`, `binds_va_pipeline`,
        // `last_va_table_binding`, `last_shadow_safe_va_table_binding`,
        // `segment_bound_descriptor_params`, `shadow_chunks_in_indirect_state`,
        // `recorded_rt_timestamps`, `telemetry_shaders`, `last_drawn_rtv0`,
        // `diag_psb_uma_admitted_in_list`, `recorded_mutating_shadow_subranges`,
        // `recorded_traversal_roots`, `skips.{pending,addresses,tables}`,
        // `retained_*`, `uses_directly_indexed_heap`, `last_error*`, and `local_*`.
        obj.state.zero_inline_header_scratch();
    }
    if !pso.is_null() {
        // SAFETY: Valid PSO pointer.
        unsafe { cmd_set_pipeline_state(this, pso) };
    }
}
}
