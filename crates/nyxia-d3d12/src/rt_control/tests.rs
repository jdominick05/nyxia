use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, ClearColor, CommandListKind,
    DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView, IndirectArgs,
    RenderPassDesc, RootConstants, RootDescriptor, ScissorRect, SubmitDesc, TextureCopy,
    TextureResolve, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::execution::GlobalBarrier;
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc, ShaderCode, ShaderDesc,
    ShaderStage,
};
use gantry_host_api::query::{QueryHeapDesc, QueryRange};
use gantry_host_api::resource::{
    BufferDesc, MemoryClass, SubresourceRange, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuAddress, GpuError,
    GpuResult, GraphicsPipelineId, HostGpu, MappedRange, QueryHeapId, RootSignatureId, SwapchainId,
    TextureId, TextureViewId,
};

use super::*;
use crate::cmdlist::BufferAddressRegistry;
use crate::cmdlist::new_command_list;
use crate::com::S_OK;
use crate::heap::DescriptorRegistry;
use crate::pipeline::{ComputeSpirvMeta, new_compute_pipeline_with_meta};
use crate::queue::ScratchBufferReaper;
use crate::types::D3D12_COMMAND_LIST_TYPE_COMPUTE;

fn digest_from_hex_prefix(hex_prefix: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    let bytes = hex_prefix.as_bytes();
    for i in 0..(bytes.len() / 2).min(32) {
        let hi = (bytes[2 * i] as char).to_digit(16).unwrap() as u8;
        let lo = (bytes[2 * i + 1] as char).to_digit(16).unwrap() as u8;
        out[i] = (hi << 4) | lo;
    }
    out
}

#[test]
fn parse_rt_stage_variants_and_fail_closed_unknown() {
    assert_eq!(parse_rt_stage(None), RtStage::All);
    assert_eq!(parse_rt_stage(Some("")), RtStage::All);
    assert_eq!(parse_rt_stage(Some("  ")), RtStage::All);
    assert_eq!(parse_rt_stage(Some("all")), RtStage::All);
    assert_eq!(parse_rt_stage(Some("ALL")), RtStage::All);
    assert_eq!(parse_rt_stage(Some("4")), RtStage::All);

    assert_eq!(parse_rt_stage(Some("0")), RtStage::Off);
    assert_eq!(parse_rt_stage(Some("off")), RtStage::Off);
    assert_eq!(parse_rt_stage(Some("OFF")), RtStage::Off);

    assert_eq!(parse_rt_stage(Some("1")), RtStage::BuildersOnly);
    assert_eq!(parse_rt_stage(Some("builders")), RtStage::BuildersOnly);
    assert_eq!(parse_rt_stage(Some("BUILDERS")), RtStage::BuildersOnly);

    // Unrecognized values fail closed to Off.
    assert_eq!(parse_rt_stage(Some("invalid_stage")), RtStage::Off);
    assert_eq!(parse_rt_stage(Some("2")), RtStage::Off);
}

#[test]
fn parse_pso_hex_prefix_list_and_nibble_matching() {
    assert_eq!(parse_pso_hex_prefix_list(None), None);
    assert_eq!(parse_pso_hex_prefix_list(Some("   ")), None);
    assert_eq!(
        parse_pso_hex_prefix_list(Some(" 0xDEAD, beef , dead , 0X1234a ")),
        Some(vec![
            "dead".to_string(),
            "beef".to_string(),
            "1234a".to_string()
        ])
    );
    // Malformed non-empty allowlist parses to `Some([])` (fail closed: admits nothing).
    assert_eq!(parse_pso_hex_prefix_list(Some("not_hex,zzz")), Some(vec![]));

    let d = digest_from_hex_prefix("deadbeef01234567");
    assert_eq!(format_pso_hash_prefix(d), "deadbeef01234567");
    assert!(digest_matches_hex_prefix(&d, "d"));
    assert!(digest_matches_hex_prefix(&d, "dead"));
    assert!(digest_matches_hex_prefix(&d, "deadb"));
    assert!(digest_matches_hex_prefix(&d, "DEADBEEF01234567"));
    assert!(!digest_matches_hex_prefix(&d, "deadc"));
    assert!(!digest_matches_hex_prefix(&d, ""));
    assert!(!digest_matches_hex_prefix(&d, "zzzz"));
}

#[test]
fn rt_stage_gate_and_allow_deny_precedence() {
    let builder_digest = digest_from_hex_prefix("aaaa111122223333");
    let trav_digest = digest_from_hex_prefix("bbbb444455556666");

    // Stage All: admits both.
    let cfg_all = RtControlConfig::default();
    assert!(!cfg_all.is_gate_active());
    assert_eq!(
        cfg_all.evaluate_va_compute(false, Some(builder_digest)),
        RtGateDecision::Admit
    );
    assert_eq!(
        cfg_all.evaluate_va_compute(true, Some(trav_digest)),
        RtGateDecision::Admit
    );

    // Stage Off: skips both with accurate rt_kind and pso_hash.
    let cfg_off = RtControlConfig {
        stage: RtStage::Off,
        ..Default::default()
    };
    assert!(cfg_off.is_gate_active());
    assert_eq!(
        cfg_off.evaluate_va_compute(false, Some(builder_digest)),
        RtGateDecision::Skip {
            kind: RtPassKind::VaBuilder,
            reason: RtGateSkipReason::StageOff,
            pso_hash: "aaaa111122223333".to_string(),
        }
    );
    assert_eq!(
        cfg_off.evaluate_va_compute(true, Some(trav_digest)),
        RtGateDecision::Skip {
            kind: RtPassKind::BvhTraversal,
            reason: RtGateSkipReason::StageOff,
            pso_hash: "bbbb444455556666".to_string(),
        }
    );

    // Stage BuildersOnly: admits builder, skips traversal.
    let cfg_builders = RtControlConfig {
        stage: RtStage::BuildersOnly,
        ..Default::default()
    };
    assert_eq!(
        cfg_builders.evaluate_va_compute(false, Some(builder_digest)),
        RtGateDecision::Admit
    );
    assert_eq!(
        cfg_builders.evaluate_va_compute(true, Some(trav_digest)),
        RtGateDecision::Skip {
            kind: RtPassKind::BvhTraversal,
            reason: RtGateSkipReason::BuildersOnly,
            pso_hash: "bbbb444455556666".to_string(),
        }
    );

    // Allow + Deny: deny always wins over allow.
    let cfg_filter = RtControlConfig {
        stage: RtStage::All,
        allow_pso: Some(vec!["aaaa".to_string(), "bbbb".to_string()]),
        deny_pso: vec!["bbbb44".to_string()],
        timestamps_enabled: false,
        bvh_telemetry_enabled: false,
        diag_validate_enabled: false,
    };
    assert_eq!(
        cfg_filter.evaluate_va_compute(false, Some(builder_digest)),
        RtGateDecision::Admit
    );
    assert_eq!(
        cfg_filter.evaluate_va_compute(true, Some(trav_digest)),
        RtGateDecision::Skip {
            kind: RtPassKind::BvhTraversal,
            reason: RtGateSkipReason::PsoDenied,
            pso_hash: "bbbb444455556666".to_string(),
        }
    );
    let other = digest_from_hex_prefix("cccc777788889999");
    assert_eq!(
        cfg_filter.evaluate_va_compute(false, Some(other)),
        RtGateDecision::Skip {
            kind: RtPassKind::VaBuilder,
            reason: RtGateSkipReason::PsoNotAllowed,
            pso_hash: "cccc777788889999".to_string(),
        }
    );

    // Malformed allowlist (empty vec) fails closed for every VA PSO.
    let cfg_malformed = RtControlConfig::from_lookup(|k| match k {
        RT_ALLOW_PSO_ENV => Some("not_valid_hex".to_string()),
        _ => None,
    });
    assert!(matches!(
        cfg_malformed.evaluate_va_compute(false, Some(builder_digest)),
        RtGateDecision::Skip {
            reason: RtGateSkipReason::PsoNotAllowed,
            ..
        }
    ));
}

#[test]
fn rt_control_state_override_updates_fast_atomics() {
    let state = RtControlState::with_config(RtControlConfig::default());
    assert!(!state.is_gate_active());
    assert!(!state.timestamps_enabled());

    state.set_config(RtControlConfig {
        stage: RtStage::BuildersOnly,
        allow_pso: None,
        deny_pso: Vec::new(),
        timestamps_enabled: true,
        bvh_telemetry_enabled: false,
        diag_validate_enabled: false,
    });
    assert!(state.is_gate_active());
    assert!(state.timestamps_enabled());
    assert!(!state.diag_validate_enabled());

    state.set_diag_validate_enabled(true);
    assert!(state.diag_validate_enabled());
    state.set_config(RtControlConfig {
        stage: RtStage::All,
        allow_pso: None,
        deny_pso: Vec::new(),
        timestamps_enabled: false,
        bvh_telemetry_enabled: false,
        diag_validate_enabled: true,
    });
    assert!(!state.is_gate_active());
    assert!(!state.timestamps_enabled());
    assert!(state.diag_validate_enabled());
}

/// Custom `HostGpu` wrapper around `MockHost` enabling timestamp queries with deterministic
/// synthetic `(start_ticks, end_ticks)` injection and manual fence control.
pub(crate) struct TimestampTestHost {
    inner: MockHost,
    features: Features,
    query_heaps_created: AtomicUsize,
    query_heaps_destroyed: AtomicUsize,
    write_timestamp_calls: AtomicUsize,
    resolve_queries_calls: AtomicUsize,
    dispatches_recorded: AtomicUsize,
    /// Fail the next submissions, one per count.
    pub(crate) fail_submits: AtomicUsize,
    /// Submissions that carried no command list.
    pub(crate) signal_only_submits: AtomicUsize,
    fence_values: Mutex<HashMap<FenceId, u64>>,
    readback_addrs: Mutex<HashMap<u64, (BufferId, u64)>>,
    next_delta_ticks: AtomicU64,
    fail_fence_poll: AtomicBool,
    fail_wait_idle: AtomicBool,
}

impl TimestampTestHost {
    /// Report every fence as passed.
    pub(crate) fn complete_all_fences(&self) {
        for value in self.fence_values.lock().unwrap().values_mut() {
            *value = u64::MAX;
        }
    }

    pub(crate) fn new(timestamps: bool, frequency: u64) -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.timestamps = timestamps;
        features.timestamp_frequency = frequency;
        Self {
            inner,
            features,
            query_heaps_created: AtomicUsize::new(0),
            query_heaps_destroyed: AtomicUsize::new(0),
            write_timestamp_calls: AtomicUsize::new(0),
            resolve_queries_calls: AtomicUsize::new(0),
            dispatches_recorded: AtomicUsize::new(0),
            fail_submits: AtomicUsize::new(0),
            signal_only_submits: AtomicUsize::new(0),
            fence_values: Mutex::new(HashMap::new()),
            readback_addrs: Mutex::new(HashMap::new()),
            next_delta_ticks: AtomicU64::new(1_000_000), // 1.0 ms at 1 GHz
            fail_fence_poll: AtomicBool::new(false),
            fail_wait_idle: AtomicBool::new(false),
        }
    }

    fn set_fence_value(&self, fence: FenceId, val: u64) {
        self.fence_values.lock().unwrap().insert(fence, val);
    }

    fn set_next_delta_ticks(&self, ticks: u64) {
        self.next_delta_ticks.store(ticks, Ordering::Release);
    }
}

impl HostGpu for TimestampTestHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &Features {
        &self.features
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        let id = self.inner.create_buffer(desc)?;
        if desc.memory == MemoryClass::Readback
            && let Ok(addr) = self.inner.buffer_address(id)
        {
            self.readback_addrs
                .lock()
                .unwrap()
                .insert(addr, (id, desc.size));
        }
        Ok(id)
    }
    fn destroy_buffer(&self, id: BufferId) {
        self.inner.destroy_buffer(id);
    }
    fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(id)
    }
    fn buffer_address(&self, id: BufferId) -> GpuResult<GpuAddress> {
        self.inner.buffer_address(id)
    }
    fn map_buffer(&self, id: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.inner.map_buffer(id, offset, size)
    }
    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, id: TextureId) {
        self.inner.destroy_texture(id);
    }
    fn texture_desc(&self, id: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(id)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, id: TextureViewId) {
        self.inner.destroy_texture_view(id);
    }
    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(id);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first_slot: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first_slot, descriptors)
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, id: RootSignatureId) {
        self.inner.destroy_root_signature(id);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(id);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(id);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, id: CommandListId) {
        self.inner.destroy_command_list(id);
    }
    fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(id)
    }
    fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(id)
    }
    fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(id)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(list, barriers)
    }
    fn global_barriers(&self, list: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
        self.inner.global_barriers(list, barriers)
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        self.inner.fill_buffer(list, fill)
    }
    fn clear_color_texture(
        &self,
        list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        self.inner
            .clear_color_texture(list, texture, subresource, color)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
        self.inner.resolve_texture(list, resolve)
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.inner.set_descriptor_heaps(list, heaps)
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(list, view)
    }
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.inner.draw(list, args)
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.dispatches_recorded.fetch_add(1, Ordering::Relaxed);
        self.inner.dispatch(list, args)
    }
    fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.inner.draw_indirect(list, args)
    }
    fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.inner.draw_indexed_indirect(list, args)
    }
    fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        self.dispatches_recorded.fetch_add(1, Ordering::Relaxed);
        self.inner.dispatch_indirect(list, address)
    }
    fn create_query_heap(&self, _desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        if !self.features.timestamps {
            return Err(GpuError::Unsupported("timestamps"));
        }
        let idx = self.query_heaps_created.fetch_add(1, Ordering::Relaxed) as u32 + 1;
        Ok(QueryHeapId::new(idx, 1))
    }
    fn destroy_query_heap(&self, _heap: QueryHeapId) {
        self.query_heaps_destroyed.fetch_add(1, Ordering::Relaxed);
    }
    fn reset_queries(&self, _list: CommandListId, _range: QueryRange) -> GpuResult<()> {
        Ok(())
    }
    fn write_timestamp(
        &self,
        _list: CommandListId,
        _heap: QueryHeapId,
        _index: u32,
    ) -> GpuResult<()> {
        self.write_timestamp_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn resolve_queries(
        &self,
        _list: CommandListId,
        _range: QueryRange,
        destination: GpuAddress,
    ) -> GpuResult<()> {
        self.resolve_queries_calls.fetch_add(1, Ordering::Relaxed);
        let target = {
            let map = self.readback_addrs.lock().unwrap();
            map.iter().find_map(|(&base, &(buf_id, size))| {
                if destination >= base && destination + 16 <= base + size {
                    Some((buf_id, destination - base))
                } else {
                    None
                }
            })
        };
        if let Some((buf_id, offset)) = target {
            let start: u64 = 10_000_000;
            let end = start + self.next_delta_ticks.load(Ordering::Acquire);
            let mut raw = [0u8; 16];
            raw[0..8].copy_from_slice(&start.to_le_bytes());
            raw[8..16].copy_from_slice(&end.to_le_bytes());
            let mut mapped = self.inner.map_buffer(buf_id, offset, 16)?;
            mapped.write(0, &raw)?;
            self.inner.unmap_buffer(mapped);
        }
        Ok(())
    }
    fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
        let f = self.inner.create_fence(initial)?;
        self.fence_values.lock().unwrap().insert(f, initial);
        Ok(f)
    }
    fn destroy_fence(&self, id: FenceId) {
        self.fence_values.lock().unwrap().remove(&id);
        self.inner.destroy_fence(id);
    }
    fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
        if self.fail_fence_poll.load(Ordering::Acquire) {
            return Err(GpuError::DeviceLost);
        }
        Ok(self
            .fence_values
            .lock()
            .unwrap()
            .get(&id)
            .copied()
            .unwrap_or(0))
    }
    fn wait_fence(&self, id: FenceId, value: u64, _timeout_ns: Option<u64>) -> GpuResult<()> {
        if self.fence_value(id)? >= value {
            Ok(())
        } else {
            Err(GpuError::Timeout)
        }
    }
    fn submit(&self, submit: &SubmitDesc<'_>) -> GpuResult<()> {
        let failing = self
            .fail_submits
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1));
        if failing.is_ok() {
            return Err(GpuError::OutOfMemory);
        }
        if submit.command_lists.is_empty() {
            self.signal_only_submits.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.submit(submit)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        if self.fail_wait_idle.load(Ordering::Acquire) {
            return Err(GpuError::DeviceLost);
        }
        self.inner.wait_idle()
    }
    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, id: SwapchainId) {
        self.inner.destroy_swapchain(id);
    }
    fn swapchain_info(&self, id: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.inner.swapchain_info(id)
    }
    fn resize_swapchain(
        &self,
        id: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.inner.resize_swapchain(id, width, height)
    }
    fn acquire_next_image(
        &self,
        id: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        self.inner.acquire_next_image(id, timeout_ns)
    }
    fn present(&self, id: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        self.inner.present(id, image)
    }
}

#[test]
fn timestamp_ring_zero_cost_when_disabled_or_unsupported() {
    // 1. Unsupported host (`timestamps == false`): zero heap allocations, zero drops.
    let unsupported = Arc::new(TimestampTestHost::new(false, 0));
    let collector =
        RtTimestampCollector::with_capacity(Arc::clone(&unsupported) as Arc<dyn HostGpu>, 4, false);
    assert!(collector.try_acquire_slot().is_none());
    assert!(!collector.has_allocated_host_resources());
    assert_eq!(unsupported.query_heaps_created.load(Ordering::Relaxed), 0);
    assert!(collector.snapshot().is_empty());

    // 2. Supported host, but `timestamps_enabled == false` on `RtControlState`: zero queries.
    let supported = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let host_arc: Arc<dyn HostGpu> = Arc::clone(&supported) as Arc<dyn HostGpu>;
    let rs = host_arc
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let pipe = host_arc
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .unwrap();
    let mut meta = ComputeSpirvMeta::default();
    meta.uses_va_translated_bda = true;
    meta.va_table_root_param = Some(0);
    let pso = new_compute_pipeline_with_meta(Arc::clone(&host_arc), pipe, meta);
    let cl = new_command_list(
        Arc::clone(&host_arc),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        pso.as_void_ptr(),
    )
    .unwrap();
    cl.state.rt_control.set_config(RtControlConfig {
        timestamps_enabled: false,
        ..Default::default()
    });
    assert_eq!(supported.query_heaps_created.load(Ordering::Relaxed), 0);
    assert_eq!(supported.write_timestamp_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn every_submission_of_a_replayed_list_is_timed_and_leaks_no_slot() {
    replayed_dispatch_is_timed(false);
}

#[test]
fn every_submission_of_a_replayed_traversal_is_timed() {
    replayed_dispatch_is_timed(true);
}

fn replayed_dispatch_is_timed(traversal: bool) {
    use crate::queue::new_command_queue_for_device;
    use crate::resource::UploadTracker;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let raw = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 32,
            },
        ]))
        .unwrap();
    let pipe = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .unwrap();
    let root_signature = crate::root_sig::new_root_signature(
        Arc::clone(&host),
        rs_id,
        vec![crate::root_sig::RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 32,
        }],
        Vec::new(),
    );
    let pso = new_compute_pipeline_with_meta(
        Arc::clone(&host),
        pipe,
        ComputeSpirvMeta {
            uses_va_translated_bda: true,
            uses_bvh_software_traversal: traversal,
            va_table_root_param: Some(0),
            ..ComputeSpirvMeta::default()
        },
    );
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig {
        timestamps_enabled: true,
        ..Default::default()
    }));
    let dev = crate::device::create_device(Arc::clone(&host));
    // Two slots: a slot left claimed by any replay shows up as a dropped sample.
    let collector = RtTimestampCollector::with_capacity(Arc::clone(&host), 2, false);
    let cmd = crate::cmdlist::new_command_list_with_reaper_and_timeline(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached()),
        None,
        Some(dev.state.va_table.clone()),
        rt_control,
        Some(Arc::clone(&collector)),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        pso.as_void_ptr(),
    )
    .expect("cmdlist");
    let queue = new_command_queue_for_device(
        Arc::clone(&host),
        Arc::new(UploadTracker::with_dirty_page_tracker(None)),
        Arc::new(DescriptorRegistry::new()),
        crate::types::D3D12_COMMAND_QUEUE_DESC::default(),
        crate::device::DeviceOrigin::Xbox,
        None,
        None,
        None,
    );
    let vtbl = unsafe { &*(*cmd.as_ptr()).vtbl };
    let lists = [cmd.as_void_ptr()];
    unsafe {
        (vtbl.set_compute_root_signature)(cmd.as_void_ptr(), root_signature.as_void_ptr());
        (vtbl.dispatch)(cmd.as_void_ptr(), 1, 1, 1);
        assert_eq!(
            (vtbl.close)(cmd.as_void_ptr()),
            S_OK,
            "{:?}",
            cmd.state.last_recorded_error_op()
        );
    }
    for _ in 0..5 {
        unsafe {
            ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
        }
        raw.complete_all_fences();
    }
    let snapshot = collector.snapshot();
    let timed = if traversal {
        snapshot.traversal_dispatches
    } else {
        snapshot.builder_dispatches
    };
    assert_eq!(timed, 5, "{snapshot:?}");
    assert_eq!(snapshot.dropped_samples, 0, "{snapshot:?}");
}

#[test]
fn timestamp_ring_rollover_fence_gated_harvest_and_drop_without_stall() {
    let raw = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let fence = host.create_fence(0).unwrap();
    let reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence));
    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();

    // Small 2-slot ring to test exhaustion -> graceful drop -> fence retirement -> rollover.
    let collector = RtTimestampCollector::with_capacity(Arc::clone(&host), 2, false);

    // Acquire 2 slots (fills the ring completely).
    raw.set_next_delta_ticks(2_500_000); // 2.5 ms
    let s0 = collector.try_acquire_slot().expect("slot 0");
    host.resolve_queries(
        cmd,
        QueryRange::new(s0.heap, s0.begin_query, 2),
        s0.resolve_dst_addr,
    )
    .unwrap();

    raw.set_next_delta_ticks(7_500_000); // 7.5 ms
    let s1 = collector.try_acquire_slot().expect("slot 1");
    host.resolve_queries(
        cmd,
        QueryRange::new(s1.heap, s1.begin_query, 2),
        s1.resolve_dst_addr,
    )
    .unwrap();

    // 3rd and 4th acquires MUST drop gracefully without stalling!
    assert!(collector.try_acquire_slot().is_none());
    assert!(collector.try_acquire_slot().is_none());

    // Commit slots 0 & 1 against timeline ticket 1 (still in-flight since fence == 0).
    collector.commit_submitted_slots(
        vec![
            RecordedRtTimestamp {
                slot_index: s0.slot_index,
                tag: Some(RtTimestampDispatchTag {
                    pso_hash: "1111111111111111".to_string(),
                    kind: RtPassKind::VaBuilder,
                    dispatch_dims: Some([4, 1, 1]),
                }),
            },
            RecordedRtTimestamp {
                slot_index: s1.slot_index,
                tag: Some(RtTimestampDispatchTag {
                    pso_hash: "2222222222222222".to_string(),
                    kind: RtPassKind::BvhTraversal,
                    dispatch_dims: None,
                }),
            },
        ],
        &reaper,
        1,
    );

    // Before fence retires: ZERO samples harvested, 2 drops recorded, ring still full.
    let before = collector.snapshot();
    assert_eq!(before.builder_dispatches, 0);
    assert_eq!(before.traversal_dispatches, 0);
    assert_eq!(before.dropped_samples, 2);
    assert!(collector.try_acquire_slot().is_none());
    assert_eq!(collector.snapshot().dropped_samples, 3);

    // Advance fence to 1: both slots harvest cleanly and recycle!
    raw.set_fence_value(fence, 1);
    let after = collector.snapshot();
    assert_eq!(after.builder_dispatches, 1);
    assert!((after.builder_gpu_ms_total - 2.5).abs() < 1e-6);
    assert!((after.builder_gpu_ms_max - 2.5).abs() < 1e-6);
    assert_eq!(after.traversal_dispatches, 1);
    assert!((after.traversal_gpu_ms_total - 7.5).abs() < 1e-6);
    assert!((after.traversal_gpu_ms_max - 7.5).abs() < 1e-6);
    assert_eq!(after.dropped_samples, 3);
    assert_eq!(after.top_psos.len(), 2);
    assert_eq!(after.top_psos[0].pso_hash, "2222222222222222");
    assert_eq!(after.top_psos[0].kind, "rt_bvh_traversal");
    assert_eq!(after.top_psos[1].pso_hash, "1111111111111111");
    assert_eq!(after.top_psos[1].kind, "rt_va_builder");

    // Rollover reuse: both slots are now Free again!
    raw.set_next_delta_ticks(5_000_000); // 5.0 ms
    let s2 = collector.try_acquire_slot().expect("reused slot A");
    host.resolve_queries(
        cmd,
        QueryRange::new(s2.heap, s2.begin_query, 2),
        s2.resolve_dst_addr,
    )
    .unwrap();
    let s3 = collector.try_acquire_slot().expect("reused slot B");
    // Unsubmitted slot s3 released cleanly back to Free.
    collector.release_unsubmitted_slot(s3.slot_index);
    let s3_again = collector.try_acquire_slot().expect("released slot reused");
    collector.release_unsubmitted_slot(s3_again.slot_index);

    collector.commit_submitted_slots(
        vec![RecordedRtTimestamp {
            slot_index: s2.slot_index,
            tag: Some(RtTimestampDispatchTag {
                pso_hash: "1111111111111111".to_string(),
                kind: RtPassKind::VaBuilder,
                dispatch_dims: Some([8, 1, 1]),
            }),
        }],
        &reaper,
        2,
    );
    raw.set_fence_value(fence, 2);
    let rolled = collector.snapshot();
    assert_eq!(rolled.builder_dispatches, 2);
    assert!((rolled.builder_gpu_ms_total - 7.5).abs() < 1e-6);
    assert!((rolled.builder_gpu_ms_max - 5.0).abs() < 1e-6);

    // Clean teardown destroys exactly 1 query heap.
    collector.destroy_after_quiesce();
    assert!(!collector.has_allocated_host_resources());
    assert_eq!(raw.query_heaps_created.load(Ordering::Relaxed), 1);
    assert_eq!(raw.query_heaps_destroyed.load(Ordering::Relaxed), 1);
}

#[test]
fn timestamp_top_psos_truncates_to_limit_sorted_by_total_ms() {
    let raw = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let fence = host.create_fence(100).unwrap();
    let reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence));
    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();

    let collector = RtTimestampCollector::with_capacity(Arc::clone(&host), 64, false);
    for i in 0..40u64 {
        raw.set_next_delta_ticks((i + 1) * 100_000); // 0.1 ms .. 4.0 ms
        let slot = collector.try_acquire_slot().expect("slot");
        host.resolve_queries(
            cmd,
            QueryRange::new(slot.heap, slot.begin_query, 2),
            slot.resolve_dst_addr,
        )
        .unwrap();
        collector.commit_submitted_slots(
            vec![RecordedRtTimestamp {
                slot_index: slot.slot_index,
                tag: Some(RtTimestampDispatchTag {
                    pso_hash: format!("{i:016x}"),
                    kind: if i % 2 == 0 {
                        RtPassKind::VaBuilder
                    } else {
                        RtPassKind::BvhTraversal
                    },
                    dispatch_dims: Some([1, 1, 1]),
                }),
            }],
            &reaper,
            1,
        );
    }
    let snap = collector.snapshot();
    assert_eq!(snap.top_psos.len(), RT_TIMESTAMP_TOP_PSOS_LIMIT);
    assert_eq!(snap.top_psos[0].pso_hash, format!("{:016x}", 39u64));
    assert_eq!(
        snap.top_psos[RT_TIMESTAMP_TOP_PSOS_LIMIT - 1].pso_hash,
        format!("{:016x}", 8u64)
    );
    for pair in snap.top_psos.windows(2) {
        assert!(pair[0].gpu_ms_total >= pair[1].gpu_ms_total);
    }
    collector.destroy_after_quiesce();
}

#[test]
fn cmdlist_rt_stage_gate_skips_before_flush_and_records_frame_inspect_event() {
    let raw = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let rs = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let make_va_pso = |is_bvh: bool, hex_id: &str| {
        let pipe = host
            .create_compute_pipeline(&ComputePipelineDesc::new(
                rs,
                ShaderDesc::new(
                    ShaderStage::Compute,
                    ShaderCode::Spirv(&[0x0723_0203]),
                    "main",
                ),
            ))
            .unwrap();
        let meta = ComputeSpirvMeta {
            workgroup_size: [64, 1, 1],
            uses_va_translated_bda: true,
            uses_bvh_software_traversal: is_bvh,
            va_table_root_param: Some(0),
            ..Default::default()
        };
        let pso = new_compute_pipeline_with_meta(Arc::clone(&host), pipe, meta);
        // SAFETY: Test-only unique ComPtr before sharing.
        let digest = digest_from_hex_prefix(hex_id);
        unsafe {
            let pso_mut = &mut *(pso.as_void_ptr() as *mut crate::pipeline::ID3D12PipelineState);
            pso_mut.state.compute_shader_digest_override = Some(digest);
        }
        pso
    };

    let pso_builder = make_va_pso(false, "aaaa000011112222");
    let pso_trav = make_va_pso(true, "bbbb000033334444");

    let cl = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        std::ptr::null_mut(),
    )
    .unwrap();
    let vt = unsafe { &*cl.vtbl };

    // Stage 0 skips BOTH builder and traversal without needing va_table or root flush!
    cl.state.rt_control.set_config(RtControlConfig {
        stage: RtStage::Off,
        ..Default::default()
    });
    let before = crate::trace::snapshot_gpu_execution_milestones();
    crate::frame_inspect::with_capturing_phase_for_test(|| unsafe {
        (vt.set_pipeline_state)(cl.as_void_ptr(), pso_builder.as_void_ptr());
        (vt.dispatch)(cl.as_void_ptr(), 1, 1, 1);
        (vt.set_pipeline_state)(cl.as_void_ptr(), pso_trav.as_void_ptr());
        (vt.dispatch)(cl.as_void_ptr(), 2, 1, 1);
    });
    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.rt_stage_gated_dispatches_skipped >= 2);
    assert_eq!(raw.dispatches_recorded.load(Ordering::Relaxed), 0);

    let (_, skips, _) = cl.state.snapshot_for_frame_inspect();
    assert_eq!(skips.len(), 2);
    assert_eq!(skips[0].class, "rt_stage_gated_dispatches");
    assert_eq!(skips[0].reason, "rt_stage_off");
    assert_eq!(skips[0].pso_hash.as_deref(), Some("aaaa000011112222"));
    assert_eq!(skips[0].rt_kind, Some("rt_va_builder"));
    assert_eq!(skips[1].class, "rt_stage_gated_dispatches");
    assert_eq!(skips[1].reason, "rt_stage_off");
    assert_eq!(skips[1].pso_hash.as_deref(), Some("bbbb000033334444"));
    assert_eq!(skips[1].rt_kind, Some("rt_bvh_traversal"));

    // Close stays S_OK (gated skips never latch recording errors).
    assert_eq!(unsafe { (vt.close)(cl.as_void_ptr()) }, S_OK);
}

#[test]
fn global_rt_timestamps_harvests_sole_batch_isolates_sessions_and_frame_inspect_delta() {
    let _global_guard = super::timestamps::GLOBAL_RT_TIMESTAMPS_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    begin_rt_timestamps_session();

    let raw = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let fence = host.create_fence(0).unwrap();
    let reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence));
    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();

    // Global-forwarding collector auto-registers in the live collector registry.
    let collector = RtTimestampCollector::with_capacity(Arc::clone(&host), 4, true);

    // 1. Sole-batch shape: submit ONE RT dispatch, retire its fence, perform NO further submit
    //    or device-local `collector.snapshot()`, and assert `snapshot_global_rt_timestamps()`
    //    actively harvests and includes that exact batch!
    raw.set_next_delta_ticks(3_250_000); // 3.25 ms
    let s0 = collector.try_acquire_slot().expect("slot 0");
    host.resolve_queries(
        cmd,
        QueryRange::new(s0.heap, s0.begin_query, 2),
        s0.resolve_dst_addr,
    )
    .unwrap();
    collector.commit_submitted_slots(
        vec![RecordedRtTimestamp {
            slot_index: s0.slot_index,
            tag: Some(RtTimestampDispatchTag {
                pso_hash: "aaaa111122223333".to_string(),
                kind: RtPassKind::VaBuilder,
                dispatch_dims: Some([4, 1, 1]),
            }),
        }],
        &reaper,
        1,
    );
    assert!(snapshot_global_rt_timestamps().is_empty());

    raw.set_fence_value(fence, 1);
    let sole_snap = snapshot_global_rt_timestamps();
    assert_eq!(sole_snap.builder_dispatches, 1);
    assert!((sole_snap.builder_gpu_ms_total - 3.25).abs() < 1e-6);
    assert!((sole_snap.builder_gpu_ms_max - 3.25).abs() < 1e-6);
    assert_eq!(sole_snap.traversal_dispatches, 0);
    assert_eq!(sole_snap.top_psos.len(), 1);
    assert_eq!(sole_snap.top_psos[0].pso_hash, "aaaa111122223333");

    // 2. Session-reset isolation: submit an in-flight batch in session 1, start session 2,
    //    then retire the session-1 fence. The late harvest MUST NOT leak into session 2!
    raw.set_next_delta_ticks(9_000_000); // 9.0 ms (old session)
    let s1 = collector.try_acquire_slot().expect("slot 1");
    host.resolve_queries(
        cmd,
        QueryRange::new(s1.heap, s1.begin_query, 2),
        s1.resolve_dst_addr,
    )
    .unwrap();
    collector.commit_submitted_slots(
        vec![RecordedRtTimestamp {
            slot_index: s1.slot_index,
            tag: Some(RtTimestampDispatchTag {
                pso_hash: "deadbeef00001111".to_string(),
                kind: RtPassKind::BvhTraversal,
                dispatch_dims: Some([2, 1, 1]),
            }),
        }],
        &reaper,
        2,
    );

    begin_rt_timestamps_session();
    raw.set_fence_value(fence, 2);
    let after_reset = snapshot_global_rt_timestamps();
    assert!(
        after_reset.is_empty(),
        "prior-session late harvest must never leak across begin_rt_timestamps_session: {after_reset:?}"
    );

    // 3. Session 2 baseline + `frame_inspect` per-capture delta (sole-batch shape).
    raw.set_next_delta_ticks(1_500_000); // 1.5 ms pre-capture builder
    let s2 = collector.try_acquire_slot().expect("slot 2");
    host.resolve_queries(
        cmd,
        QueryRange::new(s2.heap, s2.begin_query, 2),
        s2.resolve_dst_addr,
    )
    .unwrap();
    collector.commit_submitted_slots(
        vec![RecordedRtTimestamp {
            slot_index: s2.slot_index,
            tag: Some(RtTimestampDispatchTag {
                pso_hash: "1111aaaa00000001".to_string(),
                kind: RtPassKind::VaBuilder,
                dispatch_dims: Some([1, 1, 1]),
            }),
        }],
        &reaper,
        3,
    );
    raw.set_fence_value(fence, 3);

    // Opening capture window harvests the pre-capture batch (ticket 3) first so it stays
    // excluded from the capture delta.
    let capture_guard = RtTimestampCaptureGuard::begin();
    raw.set_next_delta_ticks(4_750_000); // 4.75 ms inside capture window
    let s3 = collector.try_acquire_slot().expect("slot 3");
    host.resolve_queries(
        cmd,
        QueryRange::new(s3.heap, s3.begin_query, 2),
        s3.resolve_dst_addr,
    )
    .unwrap();
    collector.commit_submitted_slots(
        vec![RecordedRtTimestamp {
            slot_index: s3.slot_index,
            tag: Some(RtTimestampDispatchTag {
                pso_hash: "2222bbbb00000002".to_string(),
                kind: RtPassKind::BvhTraversal,
                dispatch_dims: None,
            }),
        }],
        &reaper,
        4,
    );
    // Retire ticket 4 with NO further submit, then finish capture window.
    raw.set_fence_value(fence, 4);
    let capture_delta = capture_guard.finish();
    assert_eq!(capture_delta.builder_dispatches, 0);
    assert_eq!(capture_delta.traversal_dispatches, 1);
    assert!((capture_delta.traversal_gpu_ms_total - 4.75).abs() < 1e-6);
    assert!((capture_delta.traversal_gpu_ms_max - 4.75).abs() < 1e-6);
    assert_eq!(capture_delta.top_psos.len(), 1);
    assert_eq!(capture_delta.top_psos[0].pso_hash, "2222bbbb00000002");

    // Global session snapshot contains both ticket 3 (builder) and ticket 4 (traversal).
    let session_snap = snapshot_global_rt_timestamps();
    assert_eq!(session_snap.builder_dispatches, 1);
    assert_eq!(session_snap.traversal_dispatches, 1);
    assert!((session_snap.builder_gpu_ms_total - 1.5).abs() < 1e-6);
    assert!((session_snap.traversal_gpu_ms_total - 4.75).abs() < 1e-6);

    collector.destroy_after_quiesce();
    begin_rt_timestamps_session();
}

#[test]
fn cmdlist_reset_and_drop_never_leak_rt_timestamp_slots_on_wait_idle_failure() {
    use crate::cmdlist::new_command_list_with_reaper_and_timeline;
    use crate::com::E_FAIL;
    use crate::host_handle::DeferredHostHandleReaper;

    let raw = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    // 1-slot ring so ANY leaked `Recording` slot immediately exhausts the ring!
    let collector = RtTimestampCollector::with_capacity(Arc::clone(&host), 1, false);
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig {
        timestamps_enabled: true,
        ..Default::default()
    }));

    let cl = new_command_list_with_reaper_and_timeline(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(DeferredHostHandleReaper::new()),
        None,
        None,
        Arc::clone(&rt_control),
        Some(Arc::clone(&collector)),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        std::ptr::null_mut(),
    )
    .unwrap();
    let vt = unsafe { &*cl.vtbl };

    // 1. Simulate a recorded RT timestamp slot on a command list submitted directly without queue
    //    tickets (`submitted_since_reset = true`, `scratch_retire_tickets` empty).
    let slot0 = collector.try_acquire_slot().expect("initial slot 0");
    assert!(collector.try_acquire_slot().is_none());
    cl.state
        .inject_rt_timestamp_submitted_without_tickets_for_test(slot0.slot_index);

    // Failing `wait_idle()` during `Reset` MUST fail closed (`E_FAIL`) WITHOUT silently dropping
    // `recorded_rt_timestamps`!
    raw.fail_wait_idle.store(true, Ordering::Release);
    assert_eq!(
        unsafe { (vt.reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut()) },
        E_FAIL
    );
    assert_eq!(cl.state.recorded_rt_timestamps_len_for_test(), 1);

    // Once the host recovers, retrying `Reset` succeeds AND releases slot 0 back into the ring!
    raw.fail_wait_idle.store(false, Ordering::Release);
    assert_eq!(
        unsafe { (vt.reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    let slot_reused = collector
        .try_acquire_slot()
        .expect("slot 0 must be released after Reset recovery");
    assert_eq!(slot_reused.slot_index, slot0.slot_index);

    // 2. Attach slot 0 again with `submitted_since_reset = true` and drop the command list while
    //    `wait_idle()` errors: `Drop` must fail closed by poisoning the slot (never reusing
    //    potentially still-executing query indices, and never stranding it in `Recording`)!
    cl.state
        .inject_rt_timestamp_submitted_without_tickets_for_test(slot_reused.slot_index);
    raw.fail_wait_idle.store(true, Ordering::Release);
    drop(cl);

    raw.fail_wait_idle.store(false, Ordering::Release);
    assert!(
        collector.try_acquire_slot().is_none(),
        "poisoned slot 0 must not be reused after wait_idle() failed on Drop"
    );
    assert!(
        collector.snapshot().dropped_samples >= 1,
        "exhausted poisoned ring must gracefully drop without stalling"
    );

    // 3. Dropping an UNSUBMITTED command list releases its slot cleanly back to `Free` even
    //    without calling `wait_idle()`.
    let collector2 = RtTimestampCollector::with_capacity(Arc::clone(&host), 1, false);
    let cl2 = new_command_list_with_reaper_and_timeline(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(DeferredHostHandleReaper::new()),
        None,
        None,
        Arc::clone(&rt_control),
        Some(Arc::clone(&collector2)),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        std::ptr::null_mut(),
    )
    .unwrap();
    let slot_unsub = collector2.try_acquire_slot().expect("collector2 slot 0");
    collector2.release_unsubmitted_slot(slot_unsub.slot_index);
    let slot_unsub = collector2.try_acquire_slot().expect("collector2 slot 0");
    cl2.state
        .inject_rt_timestamp_submitted_without_tickets_for_test(slot_unsub.slot_index);
    drop(cl2);
    let reused_after_ok_drop = collector2
        .try_acquire_slot()
        .expect("slot 0 must release cleanly when wait_idle() succeeds on Drop");
    collector2.release_unsubmitted_slot(reused_after_ok_drop.slot_index);

    collector.destroy_after_quiesce();
    collector2.destroy_after_quiesce();
}

#[test]
fn parse_diag_psb_uma_mode_fails_closed() {
    assert_eq!(parse_diag_psb_uma_mode(None), DiagPsbUmaMode::Off);
    assert_eq!(parse_diag_psb_uma_mode(Some("")), DiagPsbUmaMode::Off);
    assert_eq!(parse_diag_psb_uma_mode(Some("   ")), DiagPsbUmaMode::Off);
    assert_eq!(parse_diag_psb_uma_mode(Some("off")), DiagPsbUmaMode::Off);
    assert_eq!(parse_diag_psb_uma_mode(Some("OFF")), DiagPsbUmaMode::Off);
    assert_eq!(
        parse_diag_psb_uma_mode(Some("shadow_canary")),
        DiagPsbUmaMode::Off
    );
    assert_eq!(
        parse_diag_psb_uma_mode(Some("anything")),
        DiagPsbUmaMode::Off
    );
    assert_eq!(
        parse_diag_psb_uma_mode(Some("verified_extent")),
        DiagPsbUmaMode::VerifiedExtent
    );
    assert_eq!(
        parse_diag_psb_uma_mode(Some("  VERIFIED_EXTENT  ")),
        DiagPsbUmaMode::VerifiedExtent
    );
    assert_eq!(
        parse_diag_psb_uma_mode(Some("shadow_arena")),
        DiagPsbUmaMode::ShadowArena
    );
    assert_eq!(
        parse_diag_psb_uma_mode(Some("  SHADOW_ARENA  ")),
        DiagPsbUmaMode::ShadowArena
    );
    assert_eq!(DiagPsbUmaMode::Off.as_str(), "off");
    assert_eq!(DiagPsbUmaMode::VerifiedExtent.as_str(), "verified_extent");
    assert_eq!(DiagPsbUmaMode::ShadowArena.as_str(), "shadow_arena");
    assert!(!DiagPsbUmaMode::Off.uses_verified_extent());
    assert!(DiagPsbUmaMode::VerifiedExtent.uses_verified_extent());
    assert!(DiagPsbUmaMode::ShadowArena.uses_verified_extent());
}

#[test]
fn parse_diag_shadow_loop3_enabled_defaults_true_and_parses_false_tokens() {
    assert!(parse_diag_shadow_loop3_enabled(None));
    assert!(parse_diag_shadow_loop3_enabled(Some("")));
    assert!(parse_diag_shadow_loop3_enabled(Some("   ")));
    assert!(parse_diag_shadow_loop3_enabled(Some("1")));
    assert!(parse_diag_shadow_loop3_enabled(Some("true")));
    assert!(parse_diag_shadow_loop3_enabled(Some("ON")));
    assert!(parse_diag_shadow_loop3_enabled(Some("yes")));
    assert!(!parse_diag_shadow_loop3_enabled(Some("0")));
    assert!(!parse_diag_shadow_loop3_enabled(Some("false")));
    assert!(!parse_diag_shadow_loop3_enabled(Some("  FALSE  ")));
    assert!(!parse_diag_shadow_loop3_enabled(Some("off")));
    assert!(!parse_diag_shadow_loop3_enabled(Some("OFF")));
    assert!(!parse_diag_shadow_loop3_enabled(Some("no")));

    let state = RtControlState::with_config(RtControlConfig::default());
    state.set_diag_shadow_loop3_enabled(false);
    assert!(!state.diag_shadow_loop3_enabled());
    state.set_diag_shadow_loop3_enabled(true);
    assert!(state.diag_shadow_loop3_enabled());
}

#[test]
fn parse_diag_shadow_anchors_and_ordinary_uav_toggles_default_true_and_parse_false_tokens() {
    for (parse_fn, _env_name) in [
        (
            parse_diag_shadow_anchors_enabled as fn(Option<&str>) -> bool,
            DIAG_SHADOW_ANCHORS_ENV,
        ),
        (
            parse_diag_shadow_ordinary_uav_enabled as fn(Option<&str>) -> bool,
            DIAG_SHADOW_ORDINARY_UAV_ENV,
        ),
    ] {
        assert!(parse_fn(None));
        assert!(parse_fn(Some("")));
        assert!(parse_fn(Some("   ")));
        assert!(parse_fn(Some("1")));
        assert!(parse_fn(Some("true")));
        assert!(parse_fn(Some("ON")));
        assert!(parse_fn(Some("yes")));
        assert!(!parse_fn(Some("0")));
        assert!(!parse_fn(Some("false")));
        assert!(!parse_fn(Some("  FALSE  ")));
        assert!(!parse_fn(Some("off")));
        assert!(!parse_fn(Some("OFF")));
        assert!(!parse_fn(Some("no")));
    }

    let state = RtControlState::with_config(RtControlConfig::default());
    assert!(state.diag_shadow_anchors_enabled());
    assert!(state.diag_shadow_ordinary_uav_enabled());
    state.set_diag_shadow_anchors_enabled(false);
    assert!(!state.diag_shadow_anchors_enabled());
    state.set_diag_shadow_anchors_enabled(true);
    assert!(state.diag_shadow_anchors_enabled());

    state.set_diag_shadow_ordinary_uav_enabled(false);
    assert!(!state.diag_shadow_ordinary_uav_enabled());
    state.set_diag_shadow_ordinary_uav_enabled(true);
    assert!(state.diag_shadow_ordinary_uav_enabled());
}

#[test]
fn rt_timestamps_histogram_percentiles_are_accurate_and_monotonic() {
    use super::timestamps::{RtTimestampDispatchTag, RtTimestampsSnapshot};

    let empty = RtTimestampsSnapshot::default();
    assert_eq!(empty.builder_p50_us, 0.0);
    assert_eq!(empty.builder_p95_us, 0.0);
    assert_eq!(empty.builder_p99_us, 0.0);
    assert_eq!(empty.traversal_p50_us, 0.0);
    assert_eq!(empty.traversal_p95_us, 0.0);
    assert_eq!(empty.traversal_p99_us, 0.0);

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let collector = RtTimestampCollector::with_capacity(Arc::clone(&host), 128, false);
    let builder_tag = RtTimestampDispatchTag {
        pso_hash: "aaaa000000000000".to_string(),
        kind: RtPassKind::VaBuilder,
        dispatch_dims: None,
    };
    let traversal_tag = RtTimestampDispatchTag {
        pso_hash: "bbbb000000000000".to_string(),
        kind: RtPassKind::BvhTraversal,
        dispatch_dims: None,
    };

    // Record 100 uniform samples 1..=100 us for VaBuilder and bimodal samples for BvhTraversal.
    collector.record_samples_for_test(
        (1u64..=100).map(|us| (builder_tag.clone(), (us as f64) / 1000.0)),
    );
    collector.record_samples_for_test(
        (0..90)
            .map(|_| (traversal_tag.clone(), 0.010)) // 10 us
            .chain((0..6).map(|_| (traversal_tag.clone(), 0.500))) // 500 us
            .chain((0..4).map(|_| (traversal_tag.clone(), 2.000))), // 2000 us
    );

    let snap = collector.snapshot();
    assert_eq!(snap.builder_dispatches, 100);
    assert!(
        (snap.builder_p50_us - 50.0).abs() <= 4.0,
        "p50={}",
        snap.builder_p50_us
    );
    assert!(
        (snap.builder_p95_us - 95.0).abs() <= 4.0,
        "p95={}",
        snap.builder_p95_us
    );
    assert!(
        (snap.builder_p99_us - 99.0).abs() <= 4.0,
        "p99={}",
        snap.builder_p99_us
    );
    assert!(snap.builder_p50_us <= snap.builder_p95_us);
    assert!(snap.builder_p95_us <= snap.builder_p99_us);

    assert_eq!(snap.traversal_dispatches, 100);
    assert!((snap.traversal_p50_us - 10.0).abs() < 1e-6);
    assert!(
        (snap.traversal_p95_us - 500.0).abs() <= 32.0,
        "p95={}",
        snap.traversal_p95_us
    );
    assert!(
        (snap.traversal_p99_us - 2000.0).abs() <= 128.0,
        "p99={}",
        snap.traversal_p99_us
    );
    assert!(snap.traversal_p50_us <= snap.traversal_p95_us);
    assert!(snap.traversal_p95_us <= snap.traversal_p99_us);

    // Overflow sample saturates cleanly instead of panicking or producing NaN/Inf.
    collector.record_samples_for_test([(builder_tag, 500_000.0)]);
    let overflow_snap = collector.snapshot();
    assert!(overflow_snap.builder_p99_us.is_finite());
    assert!(overflow_snap.builder_p99_us > 0.0);
}

#[test]
fn bvh_telemetry_env_parser_and_control_state() {
    assert!(!parse_rt_bvh_telemetry_enabled(None));
    assert!(!parse_rt_bvh_telemetry_enabled(Some("")));
    assert!(!parse_rt_bvh_telemetry_enabled(Some("  ")));
    assert!(!parse_rt_bvh_telemetry_enabled(Some("0")));
    assert!(!parse_rt_bvh_telemetry_enabled(Some("false")));
    assert!(!parse_rt_bvh_telemetry_enabled(Some("bogus")));
    assert!(parse_rt_bvh_telemetry_enabled(Some("1")));
    assert!(parse_rt_bvh_telemetry_enabled(Some("true")));
    assert!(parse_rt_bvh_telemetry_enabled(Some("YES")));
    assert!(parse_rt_bvh_telemetry_enabled(Some(" On ")));

    let cfg =
        RtControlConfig::from_lookup(|k| (k == RT_BVH_TELEMETRY_ENV).then(|| "1".to_string()));
    assert!(cfg.bvh_telemetry_enabled);
    assert!(!cfg.timestamps_enabled);

    let state = RtControlState::with_config(RtControlConfig::default());
    assert!(!state.bvh_telemetry_enabled());
    state.set_config(cfg);
    assert!(state.bvh_telemetry_enabled());
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TelemMockOp {
    CopyBuffer { src: BufferId, dst: BufferId },
    GlobalBarrier(GlobalBarrier),
    BufferBarrier(Barrier),
}

struct MockBvhTelemetryHost {
    inner: MockHost,
    features: Features,
    created_buffers: AtomicUsize,
    destroyed_buffers: AtomicUsize,
    destroyed_cmd_lists: AtomicUsize,
    destroyed_fences: AtomicUsize,
    wait_idles: AtomicUsize,
    created_cmd_kinds: Mutex<Vec<CommandListKind>>,
    submits: AtomicUsize,
    ops: Mutex<Vec<TelemMockOp>>,
    pushed_constants: Mutex<Vec<(u32, Vec<u32>)>>,
    fail_readback_copy: AtomicBool,
    fail_barrier: AtomicBool,
    fail_init_wait_fence: AtomicBool,
    fail_readback_wait_fence: AtomicBool,
    /// Failed waits report `DeviceLost` instead of `Timeout`.
    wait_fails_device_lost: AtomicBool,
    fail_create_fence: AtomicBool,
    fail_guest_submit: AtomicBool,
    readback_cmds: Mutex<std::collections::HashSet<CommandListId>>,
    readback_fences: Mutex<std::collections::HashSet<FenceId>>,
    inject_bytes: Mutex<Option<[u8; BVH_TELEMETRY_BUFFER_BYTES as usize]>>,
    last_counter_buf: Mutex<Option<BufferId>>,
    pending_readback_dst: Mutex<Option<(BufferId, u64)>>,
}

impl MockBvhTelemetryHost {
    fn new() -> Arc<Self> {
        Self::new_with_global_barriers(true)
    }

    fn new_with_global_barriers(global_barriers: bool) -> Arc<Self> {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.global_barriers = global_barriers;
        Arc::new(Self {
            inner,
            features,
            created_buffers: AtomicUsize::new(0),
            destroyed_buffers: AtomicUsize::new(0),
            destroyed_cmd_lists: AtomicUsize::new(0),
            destroyed_fences: AtomicUsize::new(0),
            wait_idles: AtomicUsize::new(0),
            created_cmd_kinds: Mutex::new(Vec::new()),
            submits: AtomicUsize::new(0),
            ops: Mutex::new(Vec::new()),
            pushed_constants: Mutex::new(Vec::new()),
            fail_readback_copy: AtomicBool::new(false),
            fail_barrier: AtomicBool::new(false),
            fail_init_wait_fence: AtomicBool::new(false),
            fail_readback_wait_fence: AtomicBool::new(false),
            wait_fails_device_lost: AtomicBool::new(false),
            fail_create_fence: AtomicBool::new(false),
            fail_guest_submit: AtomicBool::new(false),
            readback_cmds: Mutex::new(std::collections::HashSet::new()),
            readback_fences: Mutex::new(std::collections::HashSet::new()),
            inject_bytes: Mutex::new(None),
            last_counter_buf: Mutex::new(None),
            pending_readback_dst: Mutex::new(None),
        })
    }
}

impl HostGpu for MockBvhTelemetryHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &Features {
        &self.features
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.created_buffers.fetch_add(1, Ordering::Relaxed);
        let id = self.inner.create_buffer(desc)?;
        if desc.memory == MemoryClass::Device
            && desc.size == crate::rt_control::bvh_rays::TELEMETRY_ALLOC_BYTES
        {
            *self.last_counter_buf.lock().unwrap() = Some(id);
        }
        Ok(id)
    }
    fn destroy_buffer(&self, id: BufferId) {
        self.destroyed_buffers.fetch_add(1, Ordering::Relaxed);
        self.inner.destroy_buffer(id);
    }
    fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(id)
    }
    fn buffer_address(&self, id: BufferId) -> GpuResult<GpuAddress> {
        self.inner.buffer_address(id)
    }
    fn map_buffer(&self, id: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.inner.map_buffer(id, offset, size)
    }
    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, id: TextureId) {
        self.inner.destroy_texture(id);
    }
    fn texture_desc(&self, id: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(id)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, id: TextureViewId) {
        self.inner.destroy_texture_view(id);
    }
    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(id);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first_slot: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first_slot, descriptors)
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, id: RootSignatureId) {
        self.inner.destroy_root_signature(id);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(id);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(id);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.created_cmd_kinds.lock().unwrap().push(kind);
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, id: CommandListId) {
        self.destroyed_cmd_lists.fetch_add(1, Ordering::Relaxed);
        self.readback_cmds.lock().unwrap().remove(&id);
        self.inner.destroy_command_list(id);
    }
    fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(id)
    }
    fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(id)
    }
    fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(id)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        if self.fail_barrier.load(Ordering::Relaxed) {
            return Err(GpuError::DeviceLost);
        }
        let mut ops = self.ops.lock().unwrap();
        for b in barriers {
            ops.push(TelemMockOp::BufferBarrier(*b));
        }
        drop(ops);
        self.inner.barriers(list, barriers)
    }
    fn global_barriers(&self, list: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
        if self.fail_barrier.load(Ordering::Relaxed) {
            return Err(GpuError::DeviceLost);
        }
        if !self.features.global_barriers {
            return self.inner.global_barriers(list, barriers);
        }
        let mut ops = self.ops.lock().unwrap();
        for b in barriers {
            ops.push(TelemMockOp::GlobalBarrier(*b));
        }
        Ok(())
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        if self.fail_readback_copy.load(Ordering::Relaxed)
            && *self.last_counter_buf.lock().unwrap() == Some(copy.src.buffer)
        {
            return Err(GpuError::DeviceLost);
        }
        let res = self.inner.copy_buffer(list, copy);
        if res.is_ok() {
            self.ops.lock().unwrap().push(TelemMockOp::CopyBuffer {
                src: copy.src.buffer,
                dst: copy.dst_buffer,
            });
            // The counter block starts the buffer; the ray sample region is copied separately.
            if *self.last_counter_buf.lock().unwrap() == Some(copy.src.buffer)
                && copy.src.offset == 0
            {
                self.readback_cmds.lock().unwrap().insert(list);
                *self.pending_readback_dst.lock().unwrap() =
                    Some((copy.dst_buffer, copy.dst_offset));
            }
        }
        res
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        self.inner.fill_buffer(list, fill)
    }
    fn clear_color_texture(
        &self,
        list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        self.inner
            .clear_color_texture(list, texture, subresource, color)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
        self.inner.resolve_texture(list, resolve)
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.inner.set_descriptor_heaps(list, heaps)
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.pushed_constants
            .lock()
            .unwrap()
            .push((constants.parameter, constants.data.to_vec()));
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(list, view)
    }
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.inner.draw(list, args)
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.inner.dispatch(list, args)
    }
    fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.inner.draw_indirect(list, args)
    }
    fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.inner.draw_indexed_indirect(list, args)
    }
    fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        self.inner.dispatch_indirect(list, address)
    }
    fn create_query_heap(&self, desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        self.inner.create_query_heap(desc)
    }
    fn destroy_query_heap(&self, heap: QueryHeapId) {
        self.inner.destroy_query_heap(heap);
    }
    fn reset_queries(&self, list: CommandListId, range: QueryRange) -> GpuResult<()> {
        self.inner.reset_queries(list, range)
    }
    fn write_timestamp(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.inner.write_timestamp(list, heap, index)
    }
    fn resolve_queries(
        &self,
        list: CommandListId,
        range: QueryRange,
        destination: GpuAddress,
    ) -> GpuResult<()> {
        self.inner.resolve_queries(list, range, destination)
    }
    fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
        if self.fail_create_fence.load(Ordering::Relaxed) {
            return Err(GpuError::OutOfMemory);
        }
        self.inner.create_fence(initial)
    }
    fn destroy_fence(&self, id: FenceId) {
        self.destroyed_fences.fetch_add(1, Ordering::Relaxed);
        self.readback_fences.lock().unwrap().remove(&id);
        self.inner.destroy_fence(id);
    }
    fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
        self.inner.fence_value(id)
    }
    fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        let is_readback = self.readback_fences.lock().unwrap().contains(&id);
        let error = if self.wait_fails_device_lost.load(Ordering::Relaxed) {
            GpuError::DeviceLost
        } else {
            GpuError::Timeout
        };
        if is_readback && self.fail_readback_wait_fence.load(Ordering::Relaxed) {
            return Err(error);
        }
        if !is_readback && self.fail_init_wait_fence.load(Ordering::Relaxed) {
            return Err(error);
        }
        self.inner.wait_fence(id, value, timeout_ns)
    }
    fn submit(&self, submit: &SubmitDesc<'_>) -> GpuResult<()> {
        self.submits.fetch_add(1, Ordering::Relaxed);
        let has_readback = {
            let rb_cmds = self.readback_cmds.lock().unwrap();
            submit.command_lists.iter().any(|c| rb_cmds.contains(c))
        };
        if !has_readback && self.fail_guest_submit.load(Ordering::Relaxed) {
            return Err(GpuError::OutOfMemory);
        }
        if has_readback && let Some(sig) = submit.signal {
            self.readback_fences.lock().unwrap().insert(sig.fence);
        }
        let res = self.inner.submit(submit);
        if res.is_ok()
            && let Some((dst, off)) = self.pending_readback_dst.lock().unwrap().take()
            && let Some(bytes) = *self.inject_bytes.lock().unwrap()
            && let Ok(mut mapped) = self.inner.map_buffer(dst, off, BVH_TELEMETRY_BUFFER_BYTES)
        {
            let _ = mapped.write(0, &bytes);
            self.inner.unmap_buffer(mapped);
        }
        res
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.wait_idles.fetch_add(1, Ordering::Relaxed);
        self.inner.wait_idle()
    }
    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, id: SwapchainId) {
        self.inner.destroy_swapchain(id);
    }
    fn swapchain_info(&self, id: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.inner.swapchain_info(id)
    }
    fn resize_swapchain(
        &self,
        id: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.inner.resize_swapchain(id, width, height)
    }
    fn acquire_next_image(
        &self,
        id: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        self.inner.acquire_next_image(id, timeout_ns)
    }
    fn present(&self, id: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        self.inner.present(id, image)
    }
}

#[test]
fn bvh_telemetry_buffer_lazy_alloc_bda_injection_and_readback() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = MockBvhTelemetryHost::new();
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host_dyn));

    // Default-off: zero host buffer allocations.
    assert!(!buf.has_allocated_host_resources());
    assert_eq!(buf.ensure_bda(false), None);
    assert_eq!(host.created_buffers.load(Ordering::Relaxed), 0);
    assert_eq!(buf.readback(), None);

    // Dispatch with compile-time telemetry slot but dispatch-time disabled -> fails safe to BDA 0.
    let rs = host_dyn
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let pso_id = host_dyn
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("pso");
    let pso = new_compute_pipeline_with_meta(
        Arc::clone(&host_dyn),
        pso_id,
        ComputeSpirvMeta {
            bvh_telemetry_root_param: Some(2),
            ..ComputeSpirvMeta::default()
        },
    );
    let cmd_obj = new_command_list(
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        pso.as_void_ptr(),
    )
    .expect("cmdlist");
    cmd_obj.state.set_bvh_telemetry(Arc::clone(&buf));
    cmd_obj
        .state
        .rt_control
        .set_config(RtControlConfig::default());

    let vtbl = unsafe { &*(*cmd_obj.as_ptr()).vtbl };
    unsafe { (vtbl.dispatch)(cmd_obj.as_void_ptr(), 1, 1, 1) };
    assert_eq!(
        host.created_buffers.load(Ordering::Relaxed),
        0,
        "mismatch with dispatch-time disabled must not allocate"
    );
    assert_eq!(host.submits.load(Ordering::Relaxed), 0);
    assert_eq!(
        host.pushed_constants.lock().unwrap().as_slice(),
        &[(2, vec![0, 0])]
    );

    // Dispatch-time enabled while buffer is still unallocated: recording thread MUST stay
    // lock-free/allocation-free and fail safe to BDA 0 with zero submits.
    cmd_obj.state.rt_control.set_config(RtControlConfig {
        bvh_telemetry_enabled: true,
        ..Default::default()
    });
    host.pushed_constants.lock().unwrap().clear();
    unsafe { (vtbl.dispatch)(cmd_obj.as_void_ptr(), 1, 1, 1) };
    assert_eq!(host.created_buffers.load(Ordering::Relaxed), 0);
    assert_eq!(host.submits.load(Ordering::Relaxed), 0);
    assert_eq!(
        host.pushed_constants.lock().unwrap().as_slice(),
        &[(2, vec![0, 0])]
    );

    // Pre-allocate before dispatch: initializes on Compute list with post-copy barrier.
    let bda = buf.ensure_bda(true).expect("eager init ok");
    assert_ne!(bda, 0);
    let creates_after_init = host.created_buffers.load(Ordering::Relaxed);
    let submits_after_init = host.submits.load(Ordering::Relaxed);
    assert_eq!(submits_after_init, 1);
    assert!(
        host.created_cmd_kinds
            .lock()
            .unwrap()
            .contains(&CommandListKind::Compute)
    );
    assert!(
        !host
            .created_cmd_kinds
            .lock()
            .unwrap()
            .contains(&CommandListKind::Copy)
    );

    // Dispatch with pre-allocated buffer: pushes non-zero [lo, hi] BDA with zero creates/submits.
    host.pushed_constants.lock().unwrap().clear();
    unsafe { (vtbl.dispatch)(cmd_obj.as_void_ptr(), 1, 1, 1) };
    assert_eq!(buf.bda_if_allocated(), bda);
    assert_eq!(
        host.created_buffers.load(Ordering::Relaxed),
        creates_after_init
    );
    assert_eq!(host.submits.load(Ordering::Relaxed), submits_after_init);
    assert_eq!(
        host.pushed_constants.lock().unwrap().as_slice(),
        &[(2, vec![bda as u32, (bda >> 32) as u32])]
    );

    // Decode a full counter block: Gantry [0..16] + Nyxia F_va [16..20] + the sample cursors and
    // rings of both paths (#1140, #1143).
    assert_eq!(BVH_TELEMETRY_BUFFER_BYTES, 2400);
    const BLOCK: usize = BVH_TELEMETRY_BUFFER_BYTES as usize;
    let sample_words: [u32; 20] = [
        11, 22, 33, 14, 19, 3, 7, 9, 41, 42, 43, 44, 45, 46, 47, 48, 25, 6, 8, 12,
    ];
    let mut injected = [0u8; BLOCK];
    for (i, w) in sample_words.into_iter().enumerate() {
        injected[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    let sample_r0 = FvaMissSample {
        path: crate::rt_control::FvaSamplePath::Dxil,
        guest_va: 0x0000_0001_2345_6780,
        kind: FVA_MISS_KIND_NONZERO_READ_MISS,
        access_bytes: 16,
        site: 11,
        shader_tag: 0xA000_0001,
    };
    let sample_r1 = FvaMissSample {
        path: crate::rt_control::FvaSamplePath::Dxil,
        guest_va: 0x0000_0001_2345_6790,
        kind: FVA_MISS_KIND_NONZERO_READ_MISS,
        access_bytes: 8,
        site: 22,
        shader_tag: 0xA000_0011,
    };
    let sample_w0 = FvaMissSample {
        path: crate::rt_control::FvaSamplePath::Dxil,
        guest_va: 0x0000_0002_ABCD_EF00,
        kind: FVA_MISS_KIND_WP_DROPPED_WRITE,
        access_bytes: 4,
        site: 33,
        shader_tag: 0xA000_0003,
    };
    let sample_w1 = FvaMissSample {
        path: crate::rt_control::FvaSamplePath::Dxil,
        guest_va: 0x0000_0002_ABCD_EF10,
        kind: FVA_MISS_KIND_UNMAPPED_WRITE_MISS,
        access_bytes: 16,
        site: 44,
        shader_tag: 0xA000_0013,
    };
    let fssm_read = FvaMissSample {
        path: crate::rt_control::FvaSamplePath::Fssm,
        guest_va: 0x40,
        ..sample_r0
    };
    let fssm_write = FvaMissSample {
        path: crate::rt_control::FvaSamplePath::Fssm,
        ..sample_w0
    };
    // A second DXIL shader, in another bucket.
    let other_shader = FvaMissSample {
        shader_tag: 0xA000_0005,
        ..sample_r0
    };
    // Put a sample in slot `slot` of its ring and say the ring's cursor reached `cursor`.
    let write_sample_at = |buf: &mut [u8; BLOCK], slot: usize, cursor: u32, s: FvaMissSample| {
        let rings = s
            .path
            .rings(crate::rt_control::fva_sample_bucket(s.shader_tag));
        let (cursor_at, base) = if s.kind == FVA_MISS_KIND_NONZERO_READ_MISS {
            (rings.read_cursor, rings.read_base)
        } else {
            (rings.write_cursor, rings.write_base)
        };
        let cursor_at = cursor_at as usize;
        buf[cursor_at..cursor_at + 4].copy_from_slice(&cursor.to_le_bytes());
        let base = base as usize + slot * 16;
        buf[base..base + 4].copy_from_slice(&(s.guest_va as u32).to_le_bytes());
        buf[base + 4..base + 8].copy_from_slice(&((s.guest_va >> 32) as u32).to_le_bytes());
        buf[base + 8..base + 12].copy_from_slice(
            &FvaMissSample::pack_kind_site_access(s.kind, s.site, s.access_bytes).to_le_bytes(),
        );
        buf[base + 12..base + 16].copy_from_slice(&s.shader_tag.to_le_bytes());
    };
    // Cursors past the two slots of a ring clamp without starving any other ring.
    write_sample_at(&mut injected, 0, 1000, sample_r0);
    write_sample_at(&mut injected, 1, 1000, sample_r1);
    write_sample_at(&mut injected, 0, 1, other_shader);
    write_sample_at(&mut injected, 0, 384, sample_w0);
    write_sample_at(&mut injected, 1, 384, sample_w1);
    write_sample_at(&mut injected, 0, 1, fssm_read);
    write_sample_at(&mut injected, 0, 1, fssm_write);
    *host.inject_bytes.lock().unwrap() = Some(injected);
    let snap = buf.readback().expect("readback ok");
    let mut expected_samples = [FvaMissSample::default(); FVA_TELEMETRY_SAMPLE_COUNT];
    let expected = [
        sample_r0,
        sample_r1,
        other_shader,
        sample_w0,
        sample_w1,
        fssm_read,
        fssm_write,
    ];
    expected_samples[..expected.len()].copy_from_slice(&expected);
    assert_eq!(
        snap,
        BvhTelemetrySnapshot {
            box16_tests: 11,
            box32_tests: 22,
            tri_tests: 33,
            tri_hits: 14,
            box_hits: 19,
            invalid_nodes: 3,
            tri_bad_or_degenerate: 7,
            translate_invalid_nodes: 9,
            box_inverted_bounds_rejected: 41,
            box_hit_child_box: 42,
            box_hit_child_tri: 43,
            box_hit_child_instance: 44,
            box_hit_child_other: 45,
            box_nan_bounds_rejected: 46,
            box_ray_bad_rejected: 47,
            box_miss_slab: 48,
            fva_all_read_misses: 25,
            fva_wp_dropped_writes: 6,
            fva_write_misses_unmapped: 8,
            fva_null_read_misses: 12,
            fva_miss_sample_count: 7,
            fva_miss_samples: expected_samples,
            fva_path_misses: crate::rt_control::FvaPathMisses {
                dxil_read: 1001,
                dxil_write: 384,
                fssm_read: 1,
                fssm_write: 1,
            },
        }
    );
    assert_eq!(snap.fva_read_misses_non_bvh(), 16);
    assert_eq!(snap.fva_nonzero_read_misses(), 13);
    assert_eq!(snap.fva_miss_samples_slice(), expected);
    // A merge fills each ring to its own capacity: the two full DXIL rings take nothing more, the
    // others take the second copy.
    let merged = snap.saturating_add(snap);
    assert_eq!(merged.fva_miss_sample_count, 10);
    assert_eq!(
        merged
            .fva_miss_samples_slice()
            .iter()
            .filter(|s| s.path == crate::rt_control::FvaSamplePath::Fssm)
            .count(),
        4
    );
    assert_eq!(merged.fva_path_misses.dxil_read, 2002);
    assert_eq!(merged.fva_path_misses.fssm_write, 2);
    let sample1 = sample_w0;
    assert_eq!(snap.to_words(), sample_words);
    assert!(!snap.is_zero());
    assert!(BvhTelemetrySnapshot::default().is_zero());
    assert!(
        !BvhTelemetrySnapshot {
            tri_bad_or_degenerate: 1,
            ..Default::default()
        }
        .is_zero()
    );
    assert!(
        !BvhTelemetrySnapshot {
            translate_invalid_nodes: 1,
            ..Default::default()
        }
        .is_zero()
    );
    assert!(
        !BvhTelemetrySnapshot {
            box_inverted_bounds_rejected: 1,
            ..Default::default()
        }
        .is_zero()
    );
    assert!(
        !BvhTelemetrySnapshot {
            fva_wp_dropped_writes: 1,
            ..Default::default()
        }
        .is_zero()
    );
    assert!(
        !BvhTelemetrySnapshot {
            fva_null_read_misses: 1,
            ..Default::default()
        }
        .is_zero()
    );
    // `fva_read_misses_non_bvh` and `fva_nonzero_read_misses` saturate at 0.
    assert_eq!(
        BvhTelemetrySnapshot {
            translate_invalid_nodes: 10,
            fva_all_read_misses: 4,
            fva_null_read_misses: 9,
            ..Default::default()
        }
        .fva_read_misses_non_bvh(),
        0
    );
    assert_eq!(
        BvhTelemetrySnapshot {
            fva_all_read_misses: 4,
            fva_null_read_misses: 9,
            ..Default::default()
        }
        .fva_nonzero_read_misses(),
        0
    );
    let mut raw_le = [0u8; BLOCK];
    raw_le[24..28].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    raw_le[28..32].copy_from_slice(&0x9ABC_DEF0u32.to_le_bytes());
    raw_le[32..36].copy_from_slice(&0x0102_0304u32.to_le_bytes());
    raw_le[60..64].copy_from_slice(&0x0506_0708u32.to_le_bytes());
    raw_le[64..68].copy_from_slice(&0x1111_2222u32.to_le_bytes());
    raw_le[68..72].copy_from_slice(&0x3333_4444u32.to_le_bytes());
    raw_le[72..76].copy_from_slice(&0x5555_6666u32.to_le_bytes());
    raw_le[76..80].copy_from_slice(&0x0000_2222u32.to_le_bytes());
    write_sample_at(
        &mut raw_le,
        0,
        1,
        FvaMissSample {
            path: crate::rt_control::FvaSamplePath::Dxil,
            guest_va: 0x0000_0003_DEAD_BEE0,
            kind: FVA_MISS_KIND_UNMAPPED_WRITE_MISS,
            access_bytes: 8,
            site: 55,
            shader_tag: 0xA000_0005,
        },
    );
    let from_bytes = BvhTelemetrySnapshot::from_le_bytes(&raw_le);
    assert_eq!(from_bytes.tri_bad_or_degenerate, 0x1234_5678);
    assert_eq!(from_bytes.translate_invalid_nodes, 0x9ABC_DEF0);
    assert_eq!(from_bytes.box_inverted_bounds_rejected, 0x0102_0304);
    assert_eq!(from_bytes.box_miss_slab, 0x0506_0708);
    assert_eq!(from_bytes.fva_all_read_misses, 0x1111_2222);
    assert_eq!(from_bytes.fva_wp_dropped_writes, 0x3333_4444);
    assert_eq!(from_bytes.fva_write_misses_unmapped, 0x5555_6666);
    assert_eq!(from_bytes.fva_null_read_misses, 0x0000_2222);
    assert_eq!(from_bytes.fva_nonzero_read_misses(), 0x1111_0000);
    assert_eq!(from_bytes.fva_miss_sample_count, 1);
    assert_eq!(
        from_bytes.fva_miss_samples[0].guest_va,
        0x0000_0003_DEAD_BEE0
    );
    assert_eq!(
        from_bytes.fva_miss_samples[0].kind,
        FVA_MISS_KIND_UNMAPPED_WRITE_MISS
    );
    assert_eq!(from_bytes.fva_miss_samples[0].access_bytes, 8);
    let mut other_snap = BvhTelemetrySnapshot {
        tri_bad_or_degenerate: u32::MAX - 2,
        translate_invalid_nodes: 4,
        box_inverted_bounds_rejected: u32::MAX - 5,
        fva_all_read_misses: 5,
        fva_wp_dropped_writes: u32::MAX,
        fva_write_misses_unmapped: 2,
        fva_null_read_misses: 3,
        fva_miss_sample_count: 1,
        ..Default::default()
    };
    other_snap.fva_miss_samples[0] = sample1;
    let added = from_bytes.saturating_add(other_snap);
    assert_eq!(added.tri_bad_or_degenerate, u32::MAX);
    assert_eq!(added.translate_invalid_nodes, 0x9ABC_DEF4);
    assert_eq!(added.box_inverted_bounds_rejected, u32::MAX);
    assert_eq!(added.fva_all_read_misses, 0x1111_2227);
    assert_eq!(added.fva_null_read_misses, 0x0000_2225);
    assert_eq!(added.fva_nonzero_read_misses(), 0x1111_0002);
    assert_eq!(added.fva_wp_dropped_writes, u32::MAX);
    assert_eq!(added.fva_write_misses_unmapped, 0x5555_6668);
    assert_eq!(added.fva_miss_sample_count, 2);
    assert_eq!(added.fva_miss_samples[0], from_bytes.fva_miss_samples[0]);
    assert_eq!(added.fva_miss_samples[1], sample1);

    // Readback failure returns None without panicking.
    host.fail_readback_copy.store(true, Ordering::Relaxed);
    assert_eq!(buf.readback(), None);

    buf.destroy_after_quiesce();
    assert!(!buf.has_allocated_host_resources());
    assert_eq!(buf.bda_if_allocated(), 0);

    // One-shot logger does not burn its token when callback returns false (#1143).
    host.fail_readback_copy.store(false, Ordering::Relaxed);
    let logger_buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host) as Arc<dyn HostGpu>);
    assert!(logger_buf.ensure_bda(true).is_some());
    let mut one_shot_raw = [0u8; BLOCK];
    write_sample_at(&mut one_shot_raw, 0, 1, sample_r0);
    *host.inject_bytes.lock().unwrap() = Some(one_shot_raw);
    let allow_log = Arc::new(AtomicBool::new(false));
    let log_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let allow_log_c = Arc::clone(&allow_log);
    let log_calls_c = Arc::clone(&log_calls);
    logger_buf.set_miss_sample_logger(move |_snap| {
        log_calls_c.fetch_add(1, Ordering::Relaxed);
        allow_log_c.load(Ordering::Relaxed)
    });
    assert!(logger_buf.readback().is_some());
    assert_eq!(log_calls.load(Ordering::Relaxed), 1);
    allow_log.store(true, Ordering::Relaxed);
    assert!(logger_buf.readback().is_some());
    assert_eq!(log_calls.load(Ordering::Relaxed), 2);
    assert!(logger_buf.readback().is_some());
    assert_eq!(log_calls.load(Ordering::Relaxed), 2);
    logger_buf.destroy_after_quiesce();
}

#[test]
fn bvh_telemetry_init_barrier_device_default_off_and_set_rt_control() {
    use gantry_host_api::execution::{MemoryAccess, SyncStages};
    use gantry_host_api::resource::ResourceState;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    // 1. Default-off device creation + dispatch: ZERO buffer allocations and ZERO submits.
    let host_global = MockBvhTelemetryHost::new_with_global_barriers(true);
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host_global) as Arc<dyn HostGpu>;
    let dev = crate::device::create_device(Arc::clone(&host_dyn));
    assert_eq!(host_global.created_buffers.load(Ordering::Relaxed), 0);
    assert_eq!(host_global.submits.load(Ordering::Relaxed), 0);
    assert!(!dev.state.bvh_telemetry.has_allocated_host_resources());
    assert_eq!(dev.state.bvh_telemetry.bda_if_allocated(), 0);

    let rs = host_dyn
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let pso_id = host_dyn
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("pso");
    let pso = new_compute_pipeline_with_meta(
        Arc::clone(&host_dyn),
        pso_id,
        ComputeSpirvMeta {
            bvh_telemetry_root_param: Some(3),
            ..ComputeSpirvMeta::default()
        },
    );
    let cmd_obj = new_command_list(
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        pso.as_void_ptr(),
    )
    .expect("cmdlist");
    cmd_obj
        .state
        .set_bvh_telemetry(Arc::clone(&dev.state.bvh_telemetry));
    let vtbl = unsafe { &*(*cmd_obj.as_ptr()).vtbl };

    // 2. Enabling via `DeviceState::set_rt_control` eagerly allocates on Compute cmdlist,
    //    emits COPY -> COMPUTE_SHADING global barrier right after copy_buffer, and submits once.
    host_global.created_cmd_kinds.lock().unwrap().clear();
    dev.state.set_rt_control(RtControlConfig {
        bvh_telemetry_enabled: true,
        ..Default::default()
    });
    let bda = dev.state.bvh_telemetry.bda_if_allocated();
    assert_ne!(bda, 0);
    assert!(dev.state.bvh_telemetry.has_allocated_host_resources());
    let creates_after_enable = host_global.created_buffers.load(Ordering::Relaxed);
    let submits_after_enable = host_global.submits.load(Ordering::Relaxed);
    assert_eq!(creates_after_enable, 3);
    assert_eq!(submits_after_enable, 1);
    let cmd_kinds = host_global.created_cmd_kinds.lock().unwrap().clone();
    assert_eq!(cmd_kinds.as_slice(), &[CommandListKind::Compute]);
    let counter_buf = host_global
        .last_counter_buf
        .lock()
        .unwrap()
        .expect("counter");
    let expected_global = GlobalBarrier::new(
        SyncStages::COPY,
        MemoryAccess::COPY_WRITE,
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
    );
    let ops = host_global.ops.lock().unwrap().clone();
    assert_eq!(
        ops.len(),
        2,
        "expected copy_buffer + global_barrier, got {ops:?}"
    );
    assert!(matches!(ops[0], TelemMockOp::CopyBuffer { dst, .. } if dst == counter_buf));
    assert_eq!(ops[1], TelemMockOp::GlobalBarrier(expected_global));

    // Dispatch uses cached BDA with ZERO buffer creates and ZERO submits.
    cmd_obj.state.rt_control.set_config(RtControlConfig {
        bvh_telemetry_enabled: true,
        ..Default::default()
    });
    host_global.pushed_constants.lock().unwrap().clear();
    unsafe { (vtbl.dispatch)(cmd_obj.as_void_ptr(), 1, 1, 1) };
    assert_eq!(
        host_global.created_buffers.load(Ordering::Relaxed),
        creates_after_enable
    );
    assert_eq!(
        host_global.submits.load(Ordering::Relaxed),
        submits_after_enable
    );
    assert_eq!(
        host_global.pushed_constants.lock().unwrap().as_slice(),
        &[(3, vec![bda as u32, (bda >> 32) as u32])]
    );

    // Toggling off -> on reuses the allocated buffer with zero extra creates/submits.
    dev.state.set_rt_control(RtControlConfig::default());
    dev.state.set_rt_control(RtControlConfig {
        bvh_telemetry_enabled: true,
        ..Default::default()
    });
    assert_eq!(
        host_global.created_buffers.load(Ordering::Relaxed),
        creates_after_enable
    );
    assert_eq!(
        host_global.submits.load(Ordering::Relaxed),
        submits_after_enable
    );
    drop(cmd_obj);
    drop(pso);
    drop(dev);

    // 3. Fallback (`global_barriers == false`): emits CopyDest -> UnorderedAccess buffer barrier.
    let host_legacy = MockBvhTelemetryHost::new_with_global_barriers(false);
    let legacy_buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host_legacy) as Arc<dyn HostGpu>);
    assert!(legacy_buf.ensure_bda(true).is_some());
    assert_eq!(
        host_legacy.created_cmd_kinds.lock().unwrap().as_slice(),
        &[CommandListKind::Compute]
    );
    let legacy_counter = host_legacy
        .last_counter_buf
        .lock()
        .unwrap()
        .expect("counter");
    let expected_legacy = Barrier::buffer(
        legacy_counter,
        ResourceState::CopyDest,
        ResourceState::UnorderedAccess,
    );
    {
        let ops = host_legacy.ops.lock().unwrap();
        assert_eq!(ops.len(), 2, "expected copy_buffer + barrier, got {ops:?}");
        assert!(matches!(ops[0], TelemMockOp::CopyBuffer { dst, .. } if dst == legacy_counter));
        assert_eq!(ops[1], TelemMockOp::BufferBarrier(expected_legacy));
    }
    legacy_buf.destroy_after_quiesce();

    // 4. Barrier failure cleans up all allocated buffers and latches `init_failed`.
    for use_global in [true, false] {
        let host_fail = MockBvhTelemetryHost::new_with_global_barriers(use_global);
        host_fail.fail_barrier.store(true, Ordering::Relaxed);
        let fail_buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host_fail) as Arc<dyn HostGpu>);
        assert_eq!(fail_buf.ensure_bda(true), None);
        assert!(!fail_buf.has_allocated_host_resources());
        assert_eq!(fail_buf.bda_if_allocated(), 0);
        let created = host_fail.created_buffers.load(Ordering::Relaxed);
        let destroyed = host_fail.destroyed_buffers.load(Ordering::Relaxed);
        assert_eq!(created, 3);
        assert_eq!(
            destroyed, created,
            "barrier failure must destroy all buffers"
        );
        assert_eq!(host_fail.submits.load(Ordering::Relaxed), 0);

        // Retry stays latched as a strict no-op.
        host_fail.fail_barrier.store(false, Ordering::Relaxed);
        assert_eq!(fail_buf.ensure_bda(true), None);
        assert_eq!(host_fail.created_buffers.load(Ordering::Relaxed), created);
        assert_eq!(host_fail.submits.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn bvh_telemetry_fail_closed_on_wait_fence_and_surviving_cmdlist_lifetime() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    // 1. `allocate_zeroed_buffers`: submit succeeds + wait_fence fails -> ZERO destroys of
    //    in-flight buffers, command list, or fence; latch failed and BDA remains 0.
    let host_init_fail = MockBvhTelemetryHost::new_with_global_barriers(true);
    host_init_fail
        .fail_init_wait_fence
        .store(true, Ordering::Relaxed);
    host_init_fail
        .wait_fails_device_lost
        .store(true, Ordering::Relaxed);
    let init_fail_buf =
        BvhTelemetryBuffer::new_isolated(Arc::clone(&host_init_fail) as Arc<dyn HostGpu>);
    assert_eq!(init_fail_buf.ensure_bda(true), None);
    assert!(!init_fail_buf.has_allocated_host_resources());
    assert_eq!(init_fail_buf.bda_if_allocated(), 0);
    assert_eq!(host_init_fail.submits.load(Ordering::Relaxed), 1);
    assert_eq!(host_init_fail.created_buffers.load(Ordering::Relaxed), 3);
    assert_eq!(
        host_init_fail.destroyed_buffers.load(Ordering::Relaxed),
        0,
        "must not destroy zero_buf/counter_buf/staging_buf while init copy may be in flight"
    );
    assert_eq!(
        host_init_fail.destroyed_cmd_lists.load(Ordering::Relaxed),
        0,
        "must not destroy init cmdlist while init copy may be in flight"
    );
    assert_eq!(
        host_init_fail.destroyed_fences.load(Ordering::Relaxed),
        0,
        "must not destroy init fence while init copy may be in flight"
    );
    // Retry remains latched as a strict no-op.
    assert_eq!(init_fail_buf.ensure_bda(true), None);
    assert_eq!(host_init_fail.submits.load(Ordering::Relaxed), 1);
    drop(init_fail_buf);
    assert_eq!(host_init_fail.destroyed_buffers.load(Ordering::Relaxed), 0);

    // 2. `destroy_after_quiesce`: readback submit succeeds + wait_fence fails -> ZERO destroys
    //    of in-flight counter_buf, staging_buf, readback cmdlist, or readback fence.
    let host_rb_fail = MockBvhTelemetryHost::new_with_global_barriers(true);
    let rb_fail_buf =
        BvhTelemetryBuffer::new_isolated(Arc::clone(&host_rb_fail) as Arc<dyn HostGpu>);
    assert!(rb_fail_buf.ensure_bda(true).is_some());
    let destroyed_bufs_after_init = host_rb_fail.destroyed_buffers.load(Ordering::Relaxed);
    let destroyed_cmds_after_init = host_rb_fail.destroyed_cmd_lists.load(Ordering::Relaxed);
    let destroyed_fences_after_init = host_rb_fail.destroyed_fences.load(Ordering::Relaxed);
    assert_eq!(destroyed_bufs_after_init, 1); // zero_buf only
    host_rb_fail
        .fail_readback_wait_fence
        .store(true, Ordering::Relaxed);
    rb_fail_buf.destroy_after_quiesce();
    assert!(!rb_fail_buf.has_allocated_host_resources());
    assert_eq!(rb_fail_buf.bda_if_allocated(), 0);
    assert_eq!(
        host_rb_fail.destroyed_buffers.load(Ordering::Relaxed),
        destroyed_bufs_after_init,
        "must not destroy counter_buf/staging_buf when readback wait_fence fails"
    );
    assert_eq!(
        host_rb_fail.destroyed_cmd_lists.load(Ordering::Relaxed),
        destroyed_cmds_after_init,
        "must not destroy readback cmdlist when readback wait_fence fails"
    );
    assert_eq!(
        host_rb_fail.destroyed_fences.load(Ordering::Relaxed),
        destroyed_fences_after_init,
        "must not destroy readback fence when readback wait_fence fails"
    );

    // 3. `DeviceState::drop` while a `CommandListState` still holds `Arc<BvhTelemetryBuffer>`:
    //    counter_buf stays alive & valid until the command list drops, then quiesces + destroys.
    let host_life = MockBvhTelemetryHost::new_with_global_barriers(true);
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host_life) as Arc<dyn HostGpu>;
    let dev = crate::device::create_device(Arc::clone(&host_dyn));
    dev.state.set_rt_control(RtControlConfig {
        bvh_telemetry_enabled: true,
        ..Default::default()
    });
    let bda = dev.state.bvh_telemetry.bda_if_allocated();
    assert_ne!(bda, 0);
    let cmd_obj = new_command_list(
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        std::ptr::null_mut(),
    )
    .expect("cmdlist");
    cmd_obj
        .state
        .set_bvh_telemetry(Arc::clone(&dev.state.bvh_telemetry));
    let created_after_init = host_life.created_buffers.load(Ordering::Relaxed);
    let destroyed_before_dev_drop = host_life.destroyed_buffers.load(Ordering::Relaxed);
    let wait_idles_before_dev_drop = host_life.wait_idles.load(Ordering::Relaxed);
    assert_eq!(created_after_init, 3);
    assert_eq!(destroyed_before_dev_drop, 1); // zero_buf only

    drop(dev);
    let surviving = cmd_obj.state.bvh_telemetry().expect("surviving arc");
    assert!(surviving.has_allocated_host_resources());
    assert_eq!(surviving.bda_if_allocated(), bda);
    assert_eq!(
        host_life.destroyed_buffers.load(Ordering::Relaxed),
        destroyed_before_dev_drop,
        "DeviceState::drop must not destroy counter_buf while a CommandListState holds an Arc"
    );

    drop(cmd_obj);
    assert!(
        host_life.wait_idles.load(Ordering::Relaxed) > wait_idles_before_dev_drop,
        "last Arc drop must quiesce via wait_idle before destroying buffers"
    );
    assert_eq!(
        host_life.destroyed_buffers.load(Ordering::Relaxed),
        created_after_init,
        "counter_buf and staging_buf must be destroyed once the last CommandListState drops"
    );
}

#[test]
fn parse_rt_diag_validate_enabled_variants_and_fail_closed() {
    assert!(!parse_rt_diag_validate_enabled(None));
    assert!(!parse_rt_diag_validate_enabled(Some("")));
    assert!(!parse_rt_diag_validate_enabled(Some("   ")));
    assert!(!parse_rt_diag_validate_enabled(Some("0")));
    assert!(!parse_rt_diag_validate_enabled(Some("false")));
    assert!(!parse_rt_diag_validate_enabled(Some("off")));
    assert!(!parse_rt_diag_validate_enabled(Some("invalid")));
    assert!(!parse_rt_diag_validate_enabled(Some("2")));
    assert!(parse_rt_diag_validate_enabled(Some("1")));
    assert!(parse_rt_diag_validate_enabled(Some("true")));
    assert!(parse_rt_diag_validate_enabled(Some("TRUE")));
    assert!(parse_rt_diag_validate_enabled(Some("yes")));
    assert!(parse_rt_diag_validate_enabled(Some(" on ")));

    let cfg = RtControlConfig::from_lookup(|k| match k {
        RT_DIAG_VALIDATE_ENV => Some("1".to_string()),
        _ => None,
    });
    assert!(cfg.diag_validate_enabled);
    assert!(!cfg.timestamps_enabled);
}

/// Custom `HostGpu` wrapper around `MockHost` backing buffers with real byte storage so
/// `copy_buffer` executes deterministically on `submit`, synthetic GPU mutations can be injected
/// on `dispatch`, and readback failures can be triggered on demand.
struct BvhValidateTestHost {
    inner: MockHost,
    storage: Mutex<HashMap<BufferId, Vec<u8>>>,
    pending_copies: Mutex<HashMap<CommandListId, Vec<gantry_host_api::command::BufferCopy>>>,
    pending_dispatches: Mutex<HashMap<CommandListId, usize>>,
    on_dispatch_write: Mutex<Option<(BufferId, usize, Vec<u8>)>>,
    copy_buffer_calls: AtomicUsize,
    staging_buffers_created: AtomicUsize,
    fence_values: Mutex<HashMap<FenceId, u64>>,
    fail_copy_readback: AtomicBool,
    fail_dispatch_submit: AtomicBool,
}

impl BvhValidateTestHost {
    fn new() -> Self {
        Self {
            inner: MockHost::new(),
            storage: Mutex::new(HashMap::new()),
            pending_copies: Mutex::new(HashMap::new()),
            pending_dispatches: Mutex::new(HashMap::new()),
            on_dispatch_write: Mutex::new(None),
            copy_buffer_calls: AtomicUsize::new(0),
            staging_buffers_created: AtomicUsize::new(0),
            fence_values: Mutex::new(HashMap::new()),
            fail_copy_readback: AtomicBool::new(false),
            fail_dispatch_submit: AtomicBool::new(false),
        }
    }

    fn set_buffer_bytes(&self, id: BufferId, offset: usize, bytes: &[u8]) {
        let mut storage = self.storage.lock().unwrap();
        let buf = storage.entry(id).or_default();
        if buf.len() < offset + bytes.len() {
            buf.resize(offset + bytes.len(), 0);
        }
        buf[offset..offset + bytes.len()].copy_from_slice(bytes);
    }

    fn get_buffer_bytes(&self, id: BufferId, offset: usize, len: usize) -> Vec<u8> {
        let storage = self.storage.lock().unwrap();
        let buf = storage.get(&id).expect("backing buffer");
        buf[offset..offset + len].to_vec()
    }
}

impl HostGpu for BvhValidateTestHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &Features {
        self.inner.features()
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        if desc.memory == MemoryClass::Readback {
            if self.fail_copy_readback.load(Ordering::Acquire) {
                return Err(GpuError::OutOfMemory);
            }
            self.staging_buffers_created.fetch_add(1, Ordering::Relaxed);
        }
        let id = self.inner.create_buffer(desc)?;
        self.storage
            .lock()
            .unwrap()
            .insert(id, vec![0u8; desc.size as usize]);
        Ok(id)
    }
    fn destroy_buffer(&self, id: BufferId) {
        self.storage.lock().unwrap().remove(&id);
        self.inner.destroy_buffer(id);
    }
    fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(id)
    }
    fn buffer_address(&self, id: BufferId) -> GpuResult<GpuAddress> {
        self.inner.buffer_address(id)
    }
    fn map_buffer(&self, id: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.inner.map_buffer(id, offset, size)
    }
    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, id: TextureId) {
        self.inner.destroy_texture(id);
    }
    fn texture_desc(&self, id: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(id)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, id: TextureViewId) {
        self.inner.destroy_texture_view(id);
    }
    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(id);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first_slot: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first_slot, descriptors)
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, id: RootSignatureId) {
        self.inner.destroy_root_signature(id);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(id);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(id);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, id: CommandListId) {
        self.pending_copies.lock().unwrap().remove(&id);
        self.pending_dispatches.lock().unwrap().remove(&id);
        self.inner.destroy_command_list(id);
    }
    fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.pending_copies.lock().unwrap().remove(&id);
        self.pending_dispatches.lock().unwrap().remove(&id);
        self.inner.reset_command_list(id)
    }
    fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(id)
    }
    fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(id)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(list, barriers)
    }
    fn global_barriers(&self, list: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
        self.inner.global_barriers(list, barriers)
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.copy_buffer_calls.fetch_add(1, Ordering::Relaxed);
        self.pending_copies
            .lock()
            .unwrap()
            .entry(list)
            .or_default()
            .push(*copy);
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        self.inner.fill_buffer(list, fill)
    }
    fn clear_color_texture(
        &self,
        list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        self.inner
            .clear_color_texture(list, texture, subresource, color)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
        self.inner.resolve_texture(list, resolve)
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.inner.set_descriptor_heaps(list, heaps)
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(list, view)
    }
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.inner.draw(list, args)
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        *self
            .pending_dispatches
            .lock()
            .unwrap()
            .entry(list)
            .or_default() += 1;
        self.inner.dispatch(list, args)
    }
    fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.inner.draw_indirect(list, args)
    }
    fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.inner.draw_indexed_indirect(list, args)
    }
    fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        self.inner.dispatch_indirect(list, address)
    }
    fn create_query_heap(&self, desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        self.inner.create_query_heap(desc)
    }
    fn destroy_query_heap(&self, heap: QueryHeapId) {
        self.inner.destroy_query_heap(heap);
    }
    fn reset_queries(&self, list: CommandListId, range: QueryRange) -> GpuResult<()> {
        self.inner.reset_queries(list, range)
    }
    fn write_timestamp(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.inner.write_timestamp(list, heap, index)
    }
    fn resolve_queries(
        &self,
        list: CommandListId,
        range: QueryRange,
        destination: GpuAddress,
    ) -> GpuResult<()> {
        self.inner.resolve_queries(list, range, destination)
    }
    fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
        let f = self.inner.create_fence(initial)?;
        self.fence_values.lock().unwrap().insert(f, initial);
        Ok(f)
    }
    fn destroy_fence(&self, id: FenceId) {
        self.fence_values.lock().unwrap().remove(&id);
        self.inner.destroy_fence(id);
    }
    fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
        Ok(self
            .fence_values
            .lock()
            .unwrap()
            .get(&id)
            .copied()
            .unwrap_or(0))
    }
    fn wait_fence(&self, id: FenceId, value: u64, _timeout_ns: Option<u64>) -> GpuResult<()> {
        if self.fence_value(id)? >= value {
            Ok(())
        } else {
            Err(GpuError::Timeout)
        }
    }
    fn submit(&self, submit: &SubmitDesc<'_>) -> GpuResult<()> {
        if self.fail_dispatch_submit.load(Ordering::Acquire)
            && submit.command_lists.iter().any(|cmd| {
                self.pending_dispatches
                    .lock()
                    .unwrap()
                    .get(cmd)
                    .copied()
                    .unwrap_or(0)
                    > 0
            })
        {
            return Err(GpuError::DeviceLost);
        }
        self.inner.submit(submit)?;
        for &cmd in submit.command_lists {
            let copies = self
                .pending_copies
                .lock()
                .unwrap()
                .get(&cmd)
                .cloned()
                .unwrap_or_default();
            for c in copies {
                let bytes = {
                    let storage = self.storage.lock().unwrap();
                    let src = storage.get(&c.src.buffer).expect("copy src");
                    src[c.src.offset as usize..(c.src.offset + c.src.size) as usize].to_vec()
                };
                if let Ok(desc) = self.inner.buffer_desc(c.dst_buffer)
                    && desc.memory == MemoryClass::Readback
                {
                    if let Ok(mut mapped) =
                        self.inner
                            .map_buffer(c.dst_buffer, c.dst_offset, c.src.size)
                    {
                        let _ = mapped.write(0, &bytes);
                        self.inner.unmap_buffer(mapped);
                    }
                }
                let mut storage = self.storage.lock().unwrap();
                let dst = storage.get_mut(&c.dst_buffer).expect("copy dst");
                dst[c.dst_offset as usize..c.dst_offset as usize + bytes.len()]
                    .copy_from_slice(&bytes);
            }
            let dispatches = self
                .pending_dispatches
                .lock()
                .unwrap()
                .get(&cmd)
                .copied()
                .unwrap_or(0);
            if dispatches > 0
                && let Some((buf_id, offset, ref bytes)) = *self.on_dispatch_write.lock().unwrap()
            {
                let mut storage = self.storage.lock().unwrap();
                if let Some(dst) = storage.get_mut(&buf_id) {
                    dst[offset..offset + bytes.len()].copy_from_slice(bytes);
                }
            }
        }
        if let Some(sig) = submit.signal {
            self.fence_values
                .lock()
                .unwrap()
                .insert(sig.fence, sig.value);
        }
        Ok(())
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, id: SwapchainId) {
        self.inner.destroy_swapchain(id);
    }
    fn swapchain_info(&self, id: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.inner.swapchain_info(id)
    }
    fn resize_swapchain(
        &self,
        id: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.inner.resize_swapchain(id, width, height)
    }
    fn acquire_next_image(
        &self,
        id: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        self.inner.acquire_next_image(id, timeout_ns)
    }
    fn present(&self, id: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        self.inner.present(id, image)
    }
}

#[test]
fn bvh_validate_shadow_arena_disabled_zero_cost_and_enabled_end_to_end() {
    use crate::cmdlist::shadow_arena::ShadowArenaOwner;
    use crate::cmdlist::{
        UmaAutoImporter, new_xbox_command_list_with_uma_allocator_reaper_and_timeline,
    };
    use crate::host_handle::DeferredHostHandleReaper;
    use crate::pipeline::new_compute_pipeline_with_root_params_and_meta;
    use crate::queue::new_command_queue_for_device;
    use crate::resource::{DeferredBufferReaper, DeviceTimeline, UploadTracker};
    use crate::root_sig::{RootParamMeta, new_root_signature};
    use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};
    use gantry_host_api::resource::BufferUsage;
    use std::sync::RwLock;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _bvh_guard = super::bvh_validate::GLOBAL_BVH_VALIDATION_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    begin_bvh_validation_session();

    let test_host = Arc::new(BvhValidateTestHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&test_host) as Arc<dyn HostGpu>;
    let descriptors = Arc::new(DescriptorRegistry::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    let shadow_arena = Arc::new(ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    ));

    let slab_va = 0x7000_0000u64;
    let slab_size = 4096u64;
    let slab_buf = host
        .create_buffer(
            &BufferDesc::new(
                slab_size,
                BufferUsage {
                    shader_read: true,
                    unordered_access: true,
                    constant: true,
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .unwrap();
    let initial_slab = vec![0x5Au8; slab_size as usize];
    test_host.set_buffer_bytes(slab_buf, 0, &initial_slab);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);

    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ]))
        .unwrap();
    let root_params = vec![RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    }];
    let rs = new_root_signature(Arc::clone(&host), rs_id, root_params.clone(), Vec::new());
    let spirv: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 1, 0];
    let pso_id = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&spirv), "main"),
        ))
        .unwrap();
    let meta = ComputeSpirvMeta {
        uses_unguarded_psb_bitcast: false,
        uses_guarded_mutating_psb_bitcast: true,
        mutating_root_param_mask: 1u64,
        mutating_unknown_root: false,
        ..ComputeSpirvMeta::default()
    };
    let pso = new_compute_pipeline_with_root_params_and_meta(
        Arc::clone(&host),
        pso_id,
        root_params,
        meta,
    );

    let make_cl = || {
        let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
            Arc::clone(&host),
            Arc::clone(&descriptors),
            Arc::clone(&buffer_addrs),
            Arc::new(RwLock::new(HashMap::new())),
            Some(Arc::new(UmaAutoImporter::new(
                Arc::clone(&host),
                Arc::clone(&buffer_addrs),
                None,
                None,
                true,
            ))),
            None,
            Arc::clone(&handle_reaper),
            Some(Arc::clone(&timeline)),
            None,
            Arc::clone(&rt_control),
            None,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .unwrap();
        cl.state.set_shadow_arena(Arc::clone(&shadow_arena));
        unsafe {
            let xvt = &*(cl.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
            (xvt.set_compute_root_signature)(cl.as_void_ptr(), rs.as_void_ptr());
            (xvt.set_pipeline_state)(cl.as_void_ptr(), pso.as_void_ptr());
        }
        cl
    };

    let q = new_command_queue_for_device(
        Arc::clone(&host),
        Arc::new(UploadTracker::with_dirty_page_tracker(None)),
        Arc::clone(&descriptors),
        D3D12_COMMAND_QUEUE_DESC::default(),
        crate::device::DeviceOrigin::Xbox,
        None,
        Some(Arc::clone(&buffer_addrs)),
        None,
    );

    // 1. Disabled mode (`diag_validate_enabled == false`): ZERO staging buffers, ZERO extra copies.
    let cl0 = make_cl();
    unsafe {
        let xvt = &*(cl0.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        (xvt.set_compute_root_unordered_access_view)(cl0.as_void_ptr(), 0, slab_va + 512);
        (xvt.dispatch)(cl0.as_void_ptr(), 1, 1, 1);
        assert_eq!((xvt.close)(cl0.as_void_ptr()), S_OK);
        let ptrs = [cl0.as_void_ptr()];
        ((*q.vtbl).execute_command_lists)(q.as_void_ptr(), 1, ptrs.as_ptr());
    }
    assert_eq!(test_host.staging_buffers_created.load(Ordering::Relaxed), 0);
    // Exactly 1 copy_buffer for the one-time shadow creation fill, zero for readbacks.
    assert_eq!(test_host.copy_buffer_calls.load(Ordering::Relaxed), 1);
    assert!(rt_control.bvh_validation_snapshot().is_empty());
    assert!(snapshot_global_bvh_validation().is_empty());

    // 2. Enabled mode (`diag_validate_enabled == true`): mutating dispatch writes a valid BVH
    //    into the shadow buffer at offset 512 (without touching host slab or overwriting shadow).
    let shadow_entry = shadow_arena.get(slab_buf).expect("shadow exists");
    let shadow_buf = shadow_entry.chunks[0].buffer_id;
    let mut bvh = vec![0u8; 320];
    let put = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    };
    put(&mut bvh, 0, (1u32 << 3) | 4); // box16 @ granule 1 (offset 64)
    put(&mut bvh, 4, (2u32 << 3) | 5); // box32 @ granule 2 (offset 128, 128 B)
    put(&mut bvh, 8, u32::MAX);
    put(&mut bvh, 12, u32::MAX);
    put(&mut bvh, 64, (4u32 << 3) | 0); // tri @ granule 4 (offset 256)
    put(&mut bvh, 68, (4u32 << 3) | 1); // tri @ granule 4 (offset 256)
    put(&mut bvh, 72, u32::MAX);
    put(&mut bvh, 76, u32::MAX);
    put(&mut bvh, 128, u32::MAX);
    put(&mut bvh, 132, u32::MAX);
    put(&mut bvh, 136, u32::MAX);
    put(&mut bvh, 140, u32::MAX);
    put(&mut bvh, 256, 0x3F80_0000);
    *test_host.on_dispatch_write.lock().unwrap() = Some((shadow_buf, 512, bvh));

    rt_control.set_diag_validate_enabled(true);
    let cl1 = make_cl();
    unsafe {
        let xvt = &*(cl1.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        (xvt.set_compute_root_unordered_access_view)(cl1.as_void_ptr(), 0, slab_va + 512);
        (xvt.dispatch)(cl1.as_void_ptr(), 1, 1, 1);
        assert_eq!((xvt.close)(cl1.as_void_ptr()), S_OK);
        let ptrs = [cl1.as_void_ptr()];
        ((*q.vtbl).execute_command_lists)(q.as_void_ptr(), 1, ptrs.as_ptr());
    }
    assert!(test_host.staging_buffers_created.load(Ordering::Relaxed) >= 2);
    // Original host slab must remain completely untouched.
    assert_eq!(
        test_host.get_buffer_bytes(slab_buf, 0, slab_size as usize),
        initial_slab
    );
    // Shadow buffer must retain the written BVH nodes.
    assert_eq!(
        test_host.get_buffer_bytes(shadow_buf, 512, 4),
        (12u32).to_le_bytes()
    );

    let snap = rt_control.bvh_validation_snapshot();
    assert_eq!(snap.subranges_checked, 1);
    assert_eq!(snap.subranges_unchecked, 0);
    assert!(snap.mutated_bytes > 0);
    assert!(snap.populated_granules > 0);
    assert_eq!(snap.box16_child_ptrs, 1);
    assert_eq!(snap.box32_child_ptrs, 1);
    assert_eq!(snap.tri_child_ptrs, 2);
    assert_eq!(snap.valid_child_ptrs, 4);
    assert_eq!(snap.valid_box16_child_ptrs, 1);
    assert_eq!(snap.valid_box32_child_ptrs, 1);
    assert_eq!(snap.valid_tri_child_ptrs, 2);
    assert_eq!(snap.invalid_child_ptrs, 0);
    assert_eq!(snap.invalid_unsupported_tag, 0);
    assert_eq!(snap.invalid_outside_sampled_window, 0);
    assert_eq!(snap.invalid_arithmetic_overflow, 0);
    assert_eq!(snap.invalid_outside_allocation, 0);
    assert_eq!(snapshot_global_bvh_validation(), snap);

    // 3. Readback failure increments `subranges_unchecked` cleanly without failing submission.
    test_host.fail_copy_readback.store(true, Ordering::Release);
    *test_host.on_dispatch_write.lock().unwrap() = None;
    let cl2 = make_cl();
    unsafe {
        let xvt = &*(cl2.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        (xvt.set_compute_root_unordered_access_view)(cl2.as_void_ptr(), 0, slab_va + 512);
        (xvt.dispatch)(cl2.as_void_ptr(), 1, 1, 1);
        assert_eq!((xvt.close)(cl2.as_void_ptr()), S_OK);
        let ptrs = [cl2.as_void_ptr()];
        ((*q.vtbl).execute_command_lists)(q.as_void_ptr(), 1, ptrs.as_ptr());
    }
    let after_fail = rt_control.bvh_validation_snapshot();
    assert_eq!(after_fail.subranges_checked, 1);
    assert_eq!(after_fail.subranges_unchecked, 1);

    // 4. Per-batch scoping regression test:
    //    - Batch A (`slab_va + 512`) was already submitted above (arena list holds A).
    //    - Keep an OPEN unsubmitted command list recording subrange C (`slab_va + 2048`).
    //    - Submit Batch B (`slab_va + 1024`).
    //    - Verify Batch B checks strictly 1 subrange (B only: neither recounting A nor C!).
    test_host.fail_copy_readback.store(false, Ordering::Release);
    let cl_unsubmitted = make_cl();
    unsafe {
        let xvt =
            &*(cl_unsubmitted.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        (xvt.set_compute_root_unordered_access_view)(
            cl_unsubmitted.as_void_ptr(),
            0,
            slab_va + 2048,
        );
        (xvt.dispatch)(cl_unsubmitted.as_void_ptr(), 1, 1, 1);
        // Intentionally left open & unsubmitted.
    }
    let cl_batch_b = make_cl();
    let mut bvh_b = vec![0u8; 64];
    put(&mut bvh_b, 0, u32::MAX);
    put(&mut bvh_b, 4, u32::MAX);
    put(&mut bvh_b, 8, u32::MAX);
    put(&mut bvh_b, 12, u32::MAX);
    *test_host.on_dispatch_write.lock().unwrap() = Some((shadow_buf, 1024, bvh_b));
    unsafe {
        let xvt = &*(cl_batch_b.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        (xvt.set_compute_root_unordered_access_view)(cl_batch_b.as_void_ptr(), 0, slab_va + 1024);
        (xvt.dispatch)(cl_batch_b.as_void_ptr(), 1, 1, 1);
        assert_eq!((xvt.close)(cl_batch_b.as_void_ptr()), S_OK);
        let ptrs = [cl_batch_b.as_void_ptr()];
        ((*q.vtbl).execute_command_lists)(q.as_void_ptr(), 1, ptrs.as_ptr());
    }
    let after_batch_b = rt_control.bvh_validation_snapshot();
    // Exactly +1 checked subrange (B only), NOT +3 (A, B, C)!
    assert_eq!(after_batch_b.subranges_checked, 2);
    assert_eq!(after_batch_b.subranges_unchecked, 1);

    // 5. Non-shadow batch performs ZERO validation staging readbacks and changes no counters.
    let staging_before_empty = test_host.staging_buffers_created.load(Ordering::Relaxed);
    let cl_empty = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        None,
        None,
        Arc::clone(&handle_reaper),
        Some(Arc::clone(&timeline)),
        None,
        Arc::clone(&rt_control),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .unwrap();
    cl_empty.state.set_shadow_arena(Arc::clone(&shadow_arena));
    unsafe {
        let xvt = &*(cl_empty.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        assert_eq!((xvt.close)(cl_empty.as_void_ptr()), S_OK);
        let ptrs = [cl_empty.as_void_ptr()];
        ((*q.vtbl).execute_command_lists)(q.as_void_ptr(), 1, ptrs.as_ptr());
    }
    assert_eq!(
        test_host.staging_buffers_created.load(Ordering::Relaxed),
        staging_before_empty
    );
    assert_eq!(rt_control.bvh_validation_snapshot(), after_batch_b);

    // 6. `submit()` returning `Err(DeviceLost)` increments `subranges_unchecked` cleanly.
    test_host
        .fail_dispatch_submit
        .store(true, Ordering::Release);
    *test_host.on_dispatch_write.lock().unwrap() = None;
    let cl_submit_err = make_cl();
    unsafe {
        let xvt =
            &*(cl_submit_err.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        (xvt.set_compute_root_unordered_access_view)(
            cl_submit_err.as_void_ptr(),
            0,
            slab_va + 1536,
        );
        (xvt.dispatch)(cl_submit_err.as_void_ptr(), 1, 1, 1);
        assert_eq!((xvt.close)(cl_submit_err.as_void_ptr()), S_OK);
        let ptrs = [cl_submit_err.as_void_ptr()];
        ((*q.vtbl).execute_command_lists)(q.as_void_ptr(), 1, ptrs.as_ptr());
    }
    let after_submit_err = rt_control.bvh_validation_snapshot();
    assert_eq!(after_submit_err.subranges_checked, 2);
    assert_eq!(after_submit_err.subranges_unchecked, 2);
    drop(cl_unsubmitted);
}

#[test]
fn bvh_validate_shadow_arena_end_to_end_threads_allocation_len_for_taxonomy() {
    use crate::cmdlist::shadow_arena::ShadowArenaOwner;
    use crate::cmdlist::{
        UmaAutoImporter, new_xbox_command_list_with_uma_allocator_reaper_and_timeline,
    };
    use crate::host_handle::DeferredHostHandleReaper;
    use crate::pipeline::new_compute_pipeline_with_root_params_and_meta;
    use crate::queue::new_command_queue_for_device;
    use crate::resource::{DeferredBufferReaper, DeviceTimeline, UploadTracker};
    use crate::root_sig::{RootParamMeta, new_root_signature};
    use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};
    use gantry_host_api::resource::BufferUsage;
    use std::sync::RwLock;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _bvh_guard = super::bvh_validate::GLOBAL_BVH_VALIDATION_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    begin_bvh_validation_session();

    let test_host = Arc::new(BvhValidateTestHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&test_host) as Arc<dyn HostGpu>;
    let descriptors = Arc::new(DescriptorRegistry::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    rt_control.set_diag_validate_enabled(true);
    let shadow_arena = Arc::new(ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    ));

    // 128 KiB slab (> 64 KiB readback window): binding at offset 0 yields `len = 64 KiB` and
    // `allocation_len = 128 KiB`.
    let slab_va = 0x7800_0000u64;
    let slab_size = 128 * 1024u64;
    let slab_buf = host
        .create_buffer(
            &BufferDesc::new(
                slab_size,
                BufferUsage {
                    shader_read: true,
                    unordered_access: true,
                    constant: true,
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .unwrap();
    test_host.set_buffer_bytes(slab_buf, 0, &vec![0u8; slab_size as usize]);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);

    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ]))
        .unwrap();
    let root_params = vec![RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    }];
    let rs = new_root_signature(Arc::clone(&host), rs_id, root_params.clone(), Vec::new());
    let spirv: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 1, 0];
    let pso_id = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&spirv), "main"),
        ))
        .unwrap();
    let meta = ComputeSpirvMeta {
        uses_unguarded_psb_bitcast: false,
        uses_guarded_mutating_psb_bitcast: true,
        mutating_root_param_mask: 1u64,
        mutating_unknown_root: false,
        ..ComputeSpirvMeta::default()
    };
    let pso = new_compute_pipeline_with_root_params_and_meta(
        Arc::clone(&host),
        pso_id,
        root_params,
        meta,
    );

    let make_cl = || {
        let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
            Arc::clone(&host),
            Arc::clone(&descriptors),
            Arc::clone(&buffer_addrs),
            Arc::new(RwLock::new(HashMap::new())),
            Some(Arc::new(UmaAutoImporter::new(
                Arc::clone(&host),
                Arc::clone(&buffer_addrs),
                None,
                None,
                true,
            ))),
            None,
            Arc::clone(&handle_reaper),
            Some(Arc::clone(&timeline)),
            None,
            Arc::clone(&rt_control),
            None,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .unwrap();
        cl.state.set_shadow_arena(Arc::clone(&shadow_arena));
        unsafe {
            let xvt = &*(cl.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
            (xvt.set_compute_root_signature)(cl.as_void_ptr(), rs.as_void_ptr());
            (xvt.set_pipeline_state)(cl.as_void_ptr(), pso.as_void_ptr());
        }
        cl
    };

    let q = new_command_queue_for_device(
        Arc::clone(&host),
        Arc::new(UploadTracker::with_dirty_page_tracker(None)),
        Arc::clone(&descriptors),
        D3D12_COMMAND_QUEUE_DESC::default(),
        crate::device::DeviceOrigin::Xbox,
        None,
        Some(Arc::clone(&buffer_addrs)),
        None,
    );

    // Prime the shadow slab first so we know its shadow chunk buffer ID.
    let cl_prime = make_cl();
    unsafe {
        let xvt = &*(cl_prime.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        (xvt.set_compute_root_unordered_access_view)(cl_prime.as_void_ptr(), 0, slab_va);
        (xvt.dispatch)(cl_prime.as_void_ptr(), 1, 1, 1);
        assert_eq!((xvt.close)(cl_prime.as_void_ptr()), S_OK);
        let ptrs = [cl_prime.as_void_ptr()];
        ((*q.vtbl).execute_command_lists)(q.as_void_ptr(), 1, ptrs.as_ptr());
    }
    let shadow_buf = shadow_arena.get(slab_buf).expect("shadow").chunks[0].buffer_id;

    // Granule 0 root node writes:
    //   child0: tri @ granule 1 (offset 64..128 <= 64 KiB -> valid_tri_child_ptrs)
    //   child1: tri @ granule 1500 (offset 96000..96064 > 64 KiB, <= 128 KiB -> outside_sampled_window)
    //   child2: tri @ granule 3000 (offset 192000..192064 > 128 KiB -> outside_allocation)
    //   child3: tag 7 @ granule 1 (-> invalid_unsupported_tag)
    let mut root_bytes = vec![0u8; 64];
    let put = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    };
    put(&mut root_bytes, 0, 1u32 << 3); // tag 0 (triangle) @ granule 1
    put(&mut root_bytes, 4, (1500u32 << 3) | 1);
    put(&mut root_bytes, 8, (3000u32 << 3) | 2);
    put(&mut root_bytes, 12, (1u32 << 3) | 7);
    *test_host.on_dispatch_write.lock().unwrap() = Some((shadow_buf, 0, root_bytes));

    let cl_check = make_cl();
    unsafe {
        let xvt = &*(cl_check.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        (xvt.set_compute_root_unordered_access_view)(cl_check.as_void_ptr(), 0, slab_va);
        (xvt.dispatch)(cl_check.as_void_ptr(), 1, 1, 1);
        assert_eq!((xvt.close)(cl_check.as_void_ptr()), S_OK);
        let ptrs = [cl_check.as_void_ptr()];
        ((*q.vtbl).execute_command_lists)(q.as_void_ptr(), 1, ptrs.as_ptr());
    }

    let snap = rt_control.bvh_validation_snapshot();
    assert_eq!(snap.subranges_checked, 2);
    assert_eq!(snap.tri_child_ptrs, 3);
    assert_eq!(snap.valid_child_ptrs, 1);
    assert_eq!(snap.valid_box16_child_ptrs, 0);
    assert_eq!(snap.valid_box32_child_ptrs, 0);
    assert_eq!(snap.valid_tri_child_ptrs, 1);
    assert_eq!(snap.invalid_child_ptrs, 3);
    assert_eq!(snap.invalid_unsupported_tag, 1);
    assert_eq!(snap.invalid_outside_sampled_window, 1);
    assert_eq!(snap.invalid_arithmetic_overflow, 0);
    assert_eq!(snap.invalid_outside_allocation, 1);
}

#[test]
fn observed_rt_bvh_traversal_counter_tracks_admitted_traversal_only_and_resets() {
    let _guard = super::timestamps::GLOBAL_RT_TIMESTAMPS_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    let builder_digest = digest_from_hex_prefix("aaaa111122223333");
    let trav_digest = digest_from_hex_prefix("bbbb444455556666");

    reset_observed_rt_bvh_traversal_dispatches();
    assert_eq!(observed_rt_bvh_traversal_dispatches(), 0);

    // Default fast path (is_gate_active == false, timestamps_enabled == false):
    // builder dispatches do NOT increment; traversal dispatches DO increment.
    let state = RtControlState::with_config(RtControlConfig::default());
    assert!(!state.is_gate_active());
    assert!(!state.timestamps_enabled());
    assert_eq!(
        state.evaluate_va_compute(false, Some(builder_digest)),
        RtGateDecision::Admit
    );
    assert_eq!(observed_rt_bvh_traversal_dispatches(), 0);

    assert_eq!(
        state.evaluate_va_compute(true, Some(trav_digest)),
        RtGateDecision::Admit
    );
    assert_eq!(observed_rt_bvh_traversal_dispatches(), 1);

    // Gated paths: skipped traversal dispatches must NOT increment.
    state.set_config(RtControlConfig {
        stage: RtStage::BuildersOnly,
        ..Default::default()
    });
    assert!(matches!(
        state.evaluate_va_compute(true, Some(trav_digest)),
        RtGateDecision::Skip {
            reason: RtGateSkipReason::BuildersOnly,
            ..
        }
    ));
    assert_eq!(
        state.evaluate_va_compute(false, Some(builder_digest)),
        RtGateDecision::Admit
    );
    assert_eq!(observed_rt_bvh_traversal_dispatches(), 1);

    state.set_config(RtControlConfig {
        stage: RtStage::Off,
        ..Default::default()
    });
    assert!(matches!(
        state.evaluate_va_compute(true, Some(trav_digest)),
        RtGateDecision::Skip {
            reason: RtGateSkipReason::StageOff,
            ..
        }
    ));
    assert_eq!(observed_rt_bvh_traversal_dispatches(), 1);

    // Active allowlist admitting traversal increments; denylist skipping traversal does not.
    state.set_config(RtControlConfig {
        stage: RtStage::All,
        allow_pso: Some(vec!["bbbb".to_string()]),
        deny_pso: Vec::new(),
        ..Default::default()
    });
    assert_eq!(
        state.evaluate_va_compute(true, Some(trav_digest)),
        RtGateDecision::Admit
    );
    assert_eq!(observed_rt_bvh_traversal_dispatches(), 2);

    state.set_config(RtControlConfig {
        stage: RtStage::All,
        allow_pso: Some(vec!["bbbb".to_string()]),
        deny_pso: vec!["bbbb44".to_string()],
        ..Default::default()
    });
    assert!(matches!(
        state.evaluate_va_compute(true, Some(trav_digest)),
        RtGateDecision::Skip {
            reason: RtGateSkipReason::PsoDenied,
            ..
        }
    ));
    assert_eq!(observed_rt_bvh_traversal_dispatches(), 2);

    // Explicit direct helper + session reset (both direct and via canonical begin_rt_timestamps_session).
    record_observed_rt_bvh_traversal_dispatch();
    assert_eq!(observed_rt_bvh_traversal_dispatches(), 3);
    reset_observed_rt_bvh_traversal_dispatches();
    assert_eq!(observed_rt_bvh_traversal_dispatches(), 0);
    record_observed_rt_bvh_traversal_dispatch();
    assert_eq!(observed_rt_bvh_traversal_dispatches(), 1);
    begin_rt_timestamps_session();
    assert_eq!(observed_rt_bvh_traversal_dispatches(), 0);
}

#[test]
fn bvh_traversal_validate_mock_host_harvests_roots_and_zero_overhead_when_off() {
    use crate::cmdlist::shadow_arena::ShadowArenaOwner;
    use crate::cmdlist::{
        UmaAutoImporter, new_xbox_command_list_with_uma_allocator_reaper_and_timeline,
    };
    use crate::host_handle::DeferredHostHandleReaper;
    use crate::pipeline::new_compute_pipeline_with_root_params_and_meta;
    use crate::queue::new_command_queue_for_device;
    use crate::resource::{DeferredBufferReaper, DeviceTimeline, UploadTracker};
    use crate::root_sig::{RootParamMeta, new_root_signature};
    use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};
    use gantry_host_api::resource::BufferUsage;
    use std::sync::RwLock;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _bvh_guard = super::bvh_validate::GLOBAL_BVH_VALIDATION_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    begin_bvh_validation_session();

    let test_host = Arc::new(BvhValidateTestHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&test_host) as Arc<dyn HostGpu>;
    let descriptors = Arc::new(DescriptorRegistry::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    let shadow_arena = Arc::new(ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    ));
    let va_table = Arc::new(crate::cmdlist::va_table::GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    ));

    // Allocate a 64 KiB UMA slab holding TLAS @ +0 and BLAS @ +1024, shadowed into device memory.
    let slab_va = 0x7900_0000u64;
    let blas_va = slab_va + 1024;
    let slab_size = 64 * 1024u64;
    let slab_buf = host
        .create_buffer(
            &BufferDesc::new(
                slab_size,
                BufferUsage {
                    shader_read: true,
                    unordered_access: true,
                    constant: true,
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .unwrap();
    let mut slab_bytes = vec![0u8; slab_size as usize];
    let put_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let put_f32 = |buf: &mut [u8], off: usize, v: f32| {
        put_u32(buf, off, v.to_bits());
    };
    // TLAS direct box32 @ +0 -> InstanceNode (tag 6) @ granule 2 (+128)
    put_u32(&mut slab_bytes, 0, (2u32 << 3) | 6);
    put_u32(&mut slab_bytes, 4, u32::MAX);
    put_u32(&mut slab_bytes, 8, u32::MAX);
    put_u32(&mut slab_bytes, 12, u32::MAX);
    for (k, v) in [-5.0f32, -5.0, -5.0, 5.0, 5.0, 5.0].into_iter().enumerate() {
        put_f32(&mut slab_bytes, 16 + k * 4, v);
    }
    // InstanceNode @ +128: identity 3x4, mask 0xFF, BLAS VA = slab_va + 1024
    put_f32(&mut slab_bytes, 128, 1.0);
    put_f32(&mut slab_bytes, 128 + 20, 1.0);
    put_f32(&mut slab_bytes, 128 + 40, 1.0);
    put_u32(&mut slab_bytes, 128 + 0x30, 0xFF00_0001);
    slab_bytes[128 + 0x38..128 + 0x40].copy_from_slice(&blas_va.to_le_bytes());
    // BLAS direct box32 @ +1024 -> Triangle leaf (tag 0) @ granule 2 (+1152)
    put_u32(&mut slab_bytes, 1024, 2u32 << 3);
    put_u32(&mut slab_bytes, 1028, u32::MAX);
    put_u32(&mut slab_bytes, 1032, u32::MAX);
    put_u32(&mut slab_bytes, 1036, u32::MAX);
    for (k, v) in [-1.0f32, -1.0, -1.0, 1.0, 1.0, 1.0].into_iter().enumerate() {
        put_f32(&mut slab_bytes, 1024 + 16 + k * 4, v);
    }
    // Valid triangle @ +1152: (0,0,0), (1,0,0), (0,1,0)
    put_f32(&mut slab_bytes, 1152 + 12, 1.0);
    put_f32(&mut slab_bytes, 1152 + 28, 1.0);

    test_host.set_buffer_bytes(slab_buf, 0, &slab_bytes);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let shadow_entry = shadow_arena.ensure_shadow(slab_buf).expect("shadow").entry;
    test_host.set_buffer_bytes(shadow_entry.chunks[0].buffer_id, 0, &slab_bytes);
    shadow_arena.record_gpu_written_range(slab_buf, 0, slab_size);

    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[
            gantry_host_api::pipeline::RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 0,
                register_space: 1,
                dword_count: 8,
            },
        ]))
        .unwrap();
    let root_params = vec![RootParamMeta::Srv {
        shader_register: 0,
        register_space: 0,
    }];
    let rs = new_root_signature(Arc::clone(&host), rs_id, root_params.clone(), Vec::new());
    let spirv: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 1, 0];
    let pso_id = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&spirv), "main"),
        ))
        .unwrap();
    let pso = new_compute_pipeline_with_root_params_and_meta(
        Arc::clone(&host),
        pso_id,
        root_params,
        ComputeSpirvMeta {
            uses_unguarded_psb_bitcast: false,
            uses_va_translated_bda: true,
            uses_bvh_software_traversal: true,
            va_table_root_param: Some(1),
            mutating_unknown_root: false,
            ..ComputeSpirvMeta::default()
        },
    );

    let make_cl = || {
        let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
            Arc::clone(&host),
            Arc::clone(&descriptors),
            Arc::clone(&buffer_addrs),
            Arc::new(RwLock::new(HashMap::new())),
            Some(Arc::new(UmaAutoImporter::new(
                Arc::clone(&host),
                Arc::clone(&buffer_addrs),
                None,
                None,
                true,
            ))),
            None,
            Arc::clone(&handle_reaper),
            Some(Arc::clone(&timeline)),
            Some(Arc::clone(&va_table)),
            Arc::clone(&rt_control),
            None,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .unwrap();
        cl.state.set_shadow_arena(Arc::clone(&shadow_arena));
        unsafe {
            let xvt = &*(cl.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
            (xvt.set_compute_root_signature)(cl.as_void_ptr(), rs.as_void_ptr());
            (xvt.set_pipeline_state)(cl.as_void_ptr(), pso.as_void_ptr());
        }
        cl
    };

    let q = new_command_queue_for_device(
        Arc::clone(&host),
        Arc::new(UploadTracker::with_dirty_page_tracker(None)),
        Arc::clone(&descriptors),
        D3D12_COMMAND_QUEUE_DESC::default(),
        crate::device::DeviceOrigin::Xbox,
        None,
        Some(Arc::clone(&buffer_addrs)),
        None,
    );

    // 1. Default-off (`diag_validate_enabled == false`): ZERO roots harvested, ZERO validation readbacks.
    let cl_off = make_cl();
    unsafe {
        let xvt = &*(cl_off.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        (xvt.set_compute_root_shader_resource_view)(cl_off.as_void_ptr(), 0, slab_va);
        (xvt.dispatch)(cl_off.as_void_ptr(), 1, 1, 1);
        assert_eq!((xvt.close)(cl_off.as_void_ptr()), S_OK);
        let ptrs = [cl_off.as_void_ptr()];
        ((*q.vtbl).execute_command_lists)(q.as_void_ptr(), 1, ptrs.as_ptr());
    }
    assert!(rt_control.bvh_traversal_validation_snapshot().is_empty());
    assert!(snapshot_global_bvh_traversal_validation().is_empty());

    // 2. Opt-in (`diag_validate_enabled == true`): harvests TLAS root SRV and walks TLAS -> Instance -> BLAS -> Triangle!
    rt_control.set_diag_validate_enabled(true);
    let cl_on = make_cl();
    unsafe {
        let xvt = &*(cl_on.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        (xvt.set_compute_root_shader_resource_view)(cl_on.as_void_ptr(), 0, slab_va);
        (xvt.dispatch)(cl_on.as_void_ptr(), 1, 1, 1);
        assert_eq!(
            cl_on.state.snapshot_recorded_traversal_roots(),
            vec![slab_va],
            "expected traversal root to be harvested during dispatch"
        );
        assert_eq!((xvt.close)(cl_on.as_void_ptr()), S_OK);
        let ptrs = [cl_on.as_void_ptr()];
        ((*q.vtbl).execute_command_lists)(q.as_void_ptr(), 1, ptrs.as_ptr());
    }
    let snap = rt_control.bvh_traversal_validation_snapshot();
    assert_eq!(snap.tlas_roots_inspected, 1, "snap={snap:?}");
    assert_eq!(snap.tlas_box32_nodes, 1);
    assert_eq!(snap.instance_nodes_inspected, 1);
    assert_eq!(snap.unique_blas_reached, 1);
    assert_eq!(snap.blas_reachable_tri_nodes, 1);
    assert_eq!(snapshot_global_bvh_traversal_validation(), snap);
}

struct TelemetrySubmitSetup {
    host: Arc<MockBvhTelemetryHost>,
    host_dyn: Arc<dyn HostGpu>,
    dev: crate::com::ComPtr<crate::device::ID3D12Device>,
    root_signature: crate::com::ComPtr<crate::root_sig::ID3D12RootSignature>,
    pso: crate::com::ComPtr<crate::pipeline::ID3D12PipelineState>,
}

/// A device with telemetry on, and a compute PSO whose metadata names a telemetry root parameter.
fn telemetry_submit_setup() -> TelemetrySubmitSetup {
    let host = MockBvhTelemetryHost::new_with_global_barriers(true);
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = crate::device::create_device(Arc::clone(&host_dyn));
    dev.state.set_rt_control(RtControlConfig {
        bvh_telemetry_enabled: true,
        ..Default::default()
    });
    assert!(dev.state.bvh_telemetry.has_allocated_host_resources());

    // The telemetry root parameter the PSO metadata names, as two root constants.
    let rs_id = host_dyn
        .create_root_signature(&RootSignatureDesc::new(&[
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
        ]))
        .expect("rs");
    let root_signature = crate::root_sig::new_root_signature(
        Arc::clone(&host_dyn),
        rs_id,
        vec![crate::root_sig::RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        }],
        Vec::new(),
    );
    let pso_id = host_dyn
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("pso");
    let pso = new_compute_pipeline_with_meta(
        Arc::clone(&host_dyn),
        pso_id,
        ComputeSpirvMeta {
            bvh_telemetry_root_param: Some(0),
            ..ComputeSpirvMeta::default()
        },
    );

    TelemetrySubmitSetup {
        host,
        host_dyn,
        dev,
        root_signature,
        pso,
    }
}

#[test]
fn submit_samples_counters_only_for_instrumented_batches_and_clear_state_keeps_them() {
    use crate::queue::new_command_queue_for_device;
    use crate::resource::UploadTracker;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let TelemetrySubmitSetup {
        host,
        host_dyn,
        dev,
        root_signature,
        pso,
    } = telemetry_submit_setup();
    let telemetry_on = || RtControlConfig {
        bvh_telemetry_enabled: true,
        ..Default::default()
    };
    let buffer = Arc::clone(&dev.state.bvh_telemetry);

    let cmd_obj = new_command_list(
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        pso.as_void_ptr(),
    )
    .expect("cmdlist");
    cmd_obj.state.set_bvh_telemetry(Arc::clone(&buffer));
    let vtbl = unsafe { &*(*cmd_obj.as_ptr()).vtbl };
    unsafe {
        (vtbl.set_compute_root_signature)(cmd_obj.as_void_ptr(), root_signature.as_void_ptr());
    }

    // Telemetry off on the list: nothing is remembered.
    unsafe { (vtbl.dispatch)(cmd_obj.as_void_ptr(), 1, 1, 1) };
    assert!(cmd_obj.state.telemetry_shaders().is_empty());

    cmd_obj.state.rt_control.set_config(telemetry_on());
    unsafe {
        (vtbl.dispatch)(cmd_obj.as_void_ptr(), 1, 1, 1);
        (vtbl.dispatch)(cmd_obj.as_void_ptr(), 1, 1, 1);
        (vtbl.clear_state)(cmd_obj.as_void_ptr(), std::ptr::null_mut());
    }
    let shaders = cmd_obj.state.telemetry_shaders();
    assert_eq!(shaders.len(), 1, "ClearState keeps recorded dispatches");
    assert_eq!(shaders[0].calls, 2);

    let queue = new_command_queue_for_device(
        Arc::clone(&host_dyn),
        Arc::new(UploadTracker::with_dirty_page_tracker(None)),
        Arc::new(DescriptorRegistry::new()),
        crate::types::D3D12_COMMAND_QUEUE_DESC::default(),
        crate::device::DeviceOrigin::Xbox,
        None,
        None,
        None,
    );
    let waits_and_submits = host.submits.load(Ordering::Relaxed);
    unsafe {
        assert_eq!(
            (vtbl.close)(cmd_obj.as_void_ptr()),
            S_OK,
            "{:?}",
            cmd_obj.state.last_recorded_error_op()
        );
        let lists = [cmd_obj.as_void_ptr()];
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
    }
    // The guest batch plus one counter readback.
    assert_eq!(host.submits.load(Ordering::Relaxed), waits_and_submits + 2);
    assert!(
        (0..16).all(|_| buffer.take_sample_slot(true).is_some()),
        "a builder-only batch leaves the traversal allowance whole"
    );
    let next = buffer.take_sample_slot(false).expect("session window");
    assert_eq!(next.batch, 18);
    drop(next);

    unsafe {
        (vtbl.reset)(
            cmd_obj.as_void_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    assert!(cmd_obj.state.telemetry_shaders().is_empty());
}

#[test]
fn a_submit_that_returns_early_gives_its_sample_slot_back() {
    use crate::queue::new_command_queue_for_device;
    use crate::resource::UploadTracker;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let TelemetrySubmitSetup {
        host,
        host_dyn,
        dev,
        root_signature,
        pso,
    } = telemetry_submit_setup();
    let buffer = Arc::clone(&dev.state.bvh_telemetry);
    let queue = new_command_queue_for_device(
        Arc::clone(&host_dyn),
        Arc::new(UploadTracker::with_dirty_page_tracker(None)),
        Arc::new(DescriptorRegistry::new()),
        crate::types::D3D12_COMMAND_QUEUE_DESC::default(),
        crate::device::DeviceOrigin::Xbox,
        None,
        None,
        None,
    );
    let submit_one_dispatch = || {
        let cmd_obj = new_command_list(
            Arc::clone(&host_dyn),
            Arc::new(DescriptorRegistry::new()),
            Arc::new(BufferAddressRegistry::default()),
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            pso.as_void_ptr(),
        )
        .expect("cmdlist");
        cmd_obj.state.set_bvh_telemetry(Arc::clone(&buffer));
        cmd_obj.state.rt_control.set_config(RtControlConfig {
            bvh_telemetry_enabled: true,
            ..Default::default()
        });
        let vtbl = unsafe { &*(*cmd_obj.as_ptr()).vtbl };
        unsafe {
            (vtbl.set_compute_root_signature)(cmd_obj.as_void_ptr(), root_signature.as_void_ptr());
            (vtbl.dispatch)(cmd_obj.as_void_ptr(), 1, 1, 1);
            assert_eq!((vtbl.close)(cmd_obj.as_void_ptr()), S_OK);
            let lists = [cmd_obj.as_void_ptr()];
            ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
        }
    };

    // The queue has no timeline yet, so its fence cannot be created.
    host.fail_create_fence.store(true, Ordering::Relaxed);
    submit_one_dispatch();
    host.fail_create_fence.store(false, Ordering::Relaxed);
    assert_eq!(buffer.sampler_backlog(), (0, 1));

    // The guest submit itself fails.
    host.fail_guest_submit.store(true, Ordering::Relaxed);
    submit_one_dispatch();
    host.fail_guest_submit.store(false, Ordering::Relaxed);
    assert_eq!(buffer.sampler_backlog(), (0, 2));

    // The next batch is sampled, and the one after it is exact again.
    submit_one_dispatch();
    assert_eq!(buffer.sampler_backlog(), (0, 0));
    let shader = crate::rt_control::TelemetryShader {
        digest: None,
        bvh: false,
        calls: 1,
    };
    let line = buffer
        .take_sample_slot(false)
        .expect("slot")
        .sample(&[shader]);
    assert!(line.contains(" unsampled_batches=0 exact=true "), "{line}");
}

#[test]
fn a_readback_timeout_is_temporary_and_its_leak_is_bounded() {
    let host = MockBvhTelemetryHost::new_with_global_barriers(true);
    let buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host) as Arc<dyn HostGpu>);
    assert!(buf.ensure_bda(true).is_some());
    let count = |counter: &AtomicUsize| counter.load(Ordering::Relaxed);
    let destroyed = || {
        (
            count(&host.destroyed_buffers),
            count(&host.destroyed_cmd_lists),
            count(&host.destroyed_fences),
        )
    };
    let after_init = destroyed();

    host.fail_readback_wait_fence.store(true, Ordering::Relaxed);
    assert_eq!(buf.readback(), None);
    assert_eq!(destroyed(), after_init, "the copy may still be in flight");
    assert_eq!(count(&host.created_buffers), 4, "a fresh staging buffer");
    host.fail_readback_wait_fence
        .store(false, Ordering::Relaxed);
    assert!(buf.readback().is_some(), "a timeout does not latch");

    // Every further timeout leaks one more set of handles, until readback stops for good.
    host.fail_readback_wait_fence.store(true, Ordering::Relaxed);
    for _ in 1..super::bvh_telemetry::MAX_TIMED_OUT_WAITS {
        assert_eq!(buf.readback(), None);
    }
    assert_eq!(
        count(&host.created_buffers),
        3 + super::bvh_telemetry::MAX_TIMED_OUT_WAITS as usize - 1
    );
    host.fail_readback_wait_fence
        .store(false, Ordering::Relaxed);
    let submits = count_submits(&host);
    assert_eq!(buf.readback(), None);
    assert_eq!(count_submits(&host), submits, "latched: nothing submitted");
    buf.destroy_after_quiesce();

    // A lost device latches on the first failed wait.
    let lost = MockBvhTelemetryHost::new_with_global_barriers(true);
    let buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&lost) as Arc<dyn HostGpu>);
    assert!(buf.ensure_bda(true).is_some());
    lost.wait_fails_device_lost.store(true, Ordering::Relaxed);
    lost.fail_readback_wait_fence.store(true, Ordering::Relaxed);
    assert_eq!(buf.readback(), None);
    lost.fail_readback_wait_fence
        .store(false, Ordering::Relaxed);
    let submits = count_submits(&lost);
    assert_eq!(buf.readback(), None);
    assert_eq!(count_submits(&lost), submits);
    assert_eq!(count(&lost.created_buffers), 3);
}

fn count_submits(host: &MockBvhTelemetryHost) -> u64 {
    u64::try_from(host.submits.load(Ordering::Relaxed)).expect("small count")
}

#[test]
fn a_timeout_while_zeroing_the_counters_can_be_retried_a_bounded_number_of_times() {
    let host = MockBvhTelemetryHost::new_with_global_barriers(true);
    let buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host) as Arc<dyn HostGpu>);
    host.fail_init_wait_fence.store(true, Ordering::Relaxed);
    assert_eq!(buf.ensure_bda(true), None);
    host.fail_init_wait_fence.store(false, Ordering::Relaxed);
    assert!(buf.ensure_bda(true).is_some(), "a timeout does not latch");
    assert_eq!(
        host.destroyed_buffers.load(Ordering::Relaxed),
        1,
        "only the second attempt's zero buffer"
    );

    let host = MockBvhTelemetryHost::new_with_global_barriers(true);
    let buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host) as Arc<dyn HostGpu>);
    host.fail_init_wait_fence.store(true, Ordering::Relaxed);
    for _ in 0..super::bvh_telemetry::MAX_TIMED_OUT_WAITS + 2 {
        assert_eq!(buf.ensure_bda(true), None);
    }
    assert_eq!(
        count_submits(&host),
        u64::from(super::bvh_telemetry::MAX_TIMED_OUT_WAITS)
    );
}

#[test]
fn capture_sampling_waits_for_a_baseline_it_can_read() {
    let shader = crate::rt_control::TelemetryShader {
        digest: None,
        bvh: true,
        calls: 1,
    };
    let host = MockBvhTelemetryHost::new_with_global_barriers(true);
    let buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host) as Arc<dyn HostGpu>);
    assert!(buf.ensure_bda(true).is_some());
    host.fail_readback_wait_fence.store(true, Ordering::Relaxed);
    let line = buf.begin_capture_sampling().expect("one line");
    assert!(
        line.contains("phase=capture_start unread=baseline_read_failed"),
        "{line}"
    );
    host.fail_readback_wait_fence
        .store(false, Ordering::Relaxed);
    // The retry at the next batch reads the baseline and opens the window.
    let slot = buf.take_sample_slot(true).expect("slot");
    assert_eq!(slot.phase, "capture");
    assert!(slot.sample(&[shader]).contains(" exact=true "));
}

/// `failures` baseline reads time out in a row, starting with the one at capture start. Returns
/// the buffer and host after the last of them.
fn fail_capture_baselines(failures: u32) -> (Arc<BvhTelemetryBuffer>, Arc<MockBvhTelemetryHost>) {
    let host = MockBvhTelemetryHost::new_with_global_barriers(true);
    let buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host) as Arc<dyn HostGpu>);
    assert!(buf.ensure_bda(true).is_some());
    host.fail_readback_wait_fence.store(true, Ordering::Relaxed);
    let line = buf.begin_capture_sampling().expect("one line");
    assert!(line.contains("attempt=1/3 (retrying"), "{line}");
    for _ in 1..failures {
        // The batch that retries is not part of a window that did not open.
        assert_eq!(buf.take_sample_slot(true).expect("slot").phase, "session");
    }
    (buf, host)
}

#[test]
fn two_baseline_failures_in_a_row_still_open_the_window() {
    let (buf, host) = fail_capture_baselines(2);
    host.fail_readback_wait_fence
        .store(false, Ordering::Relaxed);
    assert_eq!(buf.take_sample_slot(true).expect("slot").phase, "capture");
}

#[test]
fn three_baseline_failures_in_a_row_give_the_capture_up() {
    let (buf, host) = fail_capture_baselines(3);
    host.fail_readback_wait_fence
        .store(false, Ordering::Relaxed);
    let submits = count_submits(&host);
    assert_eq!(buf.take_sample_slot(true).expect("slot").phase, "session");
    assert_eq!(count_submits(&host), submits, "no fourth read");
    // Readback itself still works, so the next capture opens.
    assert!(buf.begin_capture_sampling().is_some());
    assert_eq!(buf.take_sample_slot(true).expect("slot").phase, "capture");
}

#[test]
fn a_capture_empties_the_miss_sample_rings_so_it_gets_its_own() {
    use crate::rt_control::{FVA_MISS_KIND_NONZERO_READ_MISS, FvaMissSample, FvaSamplePath};

    let host = MockBvhTelemetryHost::new_with_global_barriers(true);
    let buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host) as Arc<dyn HostGpu>);
    assert!(buf.ensure_bda(true).is_some());
    let counter_buf = host.last_counter_buf.lock().unwrap().expect("counter");

    let digest = [0x5Cu8; 32];
    crate::rt_control::register_shader_tag(digest);
    let tag = 0x5C5C_5C5C;
    // What a shader's first read miss leaves behind: a cursor, one slot and a total.
    let mut block = [0u8; BVH_TELEMETRY_BUFFER_BYTES as usize];
    let mut put = |offset: usize, value: u32| {
        block[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    };
    put(64, 9);
    let rings = FvaSamplePath::Fssm.rings(crate::rt_control::fva_sample_bucket(tag));
    put(rings.read_cursor as usize, 1);
    let slot = rings.read_base as usize;
    put(slot, 0x40);
    put(
        slot + 8,
        FvaMissSample::pack_kind_site_access(FVA_MISS_KIND_NONZERO_READ_MISS, 300, 4),
    );
    put(slot + 12, tag);
    let gpu_writes = || {
        let dyn_host: &dyn HostGpu = host.as_ref();
        let upload = dyn_host
            .create_buffer(
                &BufferDesc::new(
                    BVH_TELEMETRY_BUFFER_BYTES,
                    gantry_host_api::resource::BufferUsage {
                        copy_source: true,
                        ..Default::default()
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("upload");
        let mut mapped = dyn_host
            .map_buffer(upload, 0, BVH_TELEMETRY_BUFFER_BYTES)
            .expect("map");
        mapped.write(0, &block).expect("write");
        dyn_host.unmap_buffer(mapped);
        let cmd = dyn_host
            .create_command_list(CommandListKind::Compute)
            .expect("cmd");
        dyn_host.begin_command_list(cmd).expect("begin");
        dyn_host
            .copy_buffer(
                cmd,
                &BufferCopy {
                    src: gantry_host_api::command::BufferRange::new(
                        upload,
                        0,
                        BVH_TELEMETRY_BUFFER_BYTES,
                    ),
                    dst_buffer: counter_buf,
                    dst_offset: 0,
                },
            )
            .expect("copy");
        dyn_host.end_command_list(cmd).expect("end");
        dyn_host.submit(&SubmitDesc::new(&[cmd])).expect("submit");
    };

    gpu_writes();
    let line = buf.begin_capture_sampling().expect("baseline");
    let named = format!(
        "nonzero_read_miss:4:null+0x40:tag=5c5c5c5c:pso_hash={}:site=300",
        "5c".repeat(8)
    );
    assert!(line.contains(&named), "{line}");

    let after = buf.readback().expect("readback");
    assert!(after.fva_miss_samples_slice().is_empty(), "rings emptied");
    assert_eq!(after.fva_all_read_misses, 9, "counters are kept");

    // The same miss again is a new sample of the capture.
    gpu_writes();
    let slot = buf.take_sample_slot(true).expect("capture slot");
    assert!(slot.sample(&[]).contains(&named));
    let sample = buf.readback().expect("readback").fva_miss_samples[0];
    assert_eq!(
        (sample.shader_tag, sample.site, sample.access_bytes),
        (tag, 300, 4)
    );
}

#[test]
fn shader_tags_resolve_to_the_pso_hash_and_report_collisions() {
    let mut digest = [0xE1u8; 32];
    assert_eq!(
        crate::rt_control::resolve_shader_tag(0xE1E1_E1E1),
        "unknown"
    );
    crate::rt_control::register_shader_tag(digest);
    crate::rt_control::register_shader_tag(digest);
    assert_eq!(
        crate::rt_control::resolve_shader_tag(0xE1E1_E1E1),
        "e1".repeat(8)
    );
    digest[31] = 0;
    crate::rt_control::register_shader_tag(digest);
    assert_eq!(
        crate::rt_control::resolve_shader_tag(0xE1E1_E1E1),
        "ambiguous"
    );
}
