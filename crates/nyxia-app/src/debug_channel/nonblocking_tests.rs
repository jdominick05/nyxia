//! Regression tests for read-only/non-blocking debug-channel queries, `null` busy reporting,
//! and bounded `DebugChannelServer::stop()`.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::query::{QueryHeapDesc, QueryRange};
use gantry_host_api::resource::{BufferDesc, GpuAddress, TextureDesc, TextureViewDesc};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuResult,
    GraphicsPipelineId, HostGpu, MappedRange, QueryHeapId, RootSignatureId, SwapchainId, TextureId,
    TextureViewId,
};
use nyxia_d3d12::SessionHostGpu;
use nyxia_os::test_wait::{BoundedGate, DEFAULT_TIMEOUT};
use nyxia_os::{bind_local_ipc, connect_local_ipc};
use serde_json::json;

use super::protocol::{
    MAX_RESPONSE_BYTES, PROTOCOL_VERSION, ResponseEnvelope, read_framed_payload, write_raw_frame,
};
use super::server::{DebugChannelServer, DebugChannelTimings, ReservedDebugChannel};
use super::session::{
    BootProbeDebugState, CounterSections, CounterValue, CountersResult, DebugDataProvider,
    DebugSessionView, PingResult, RunStateResult,
};

static NEXT_NB_CHAN_ID: AtomicU64 = AtomicU64::new(1);

fn unique_channel(tag: &str) -> String {
    let seq = NEXT_NB_CHAN_ID.fetch_add(1, Ordering::Relaxed);
    format!("nxd-nb-{}-{tag}-{seq}", std::process::id())
}

/// Counting `HostGpu` wrapper around `MockHost` with timestamp queries enabled so `SessionHostGpu`
/// initializes `GpuTimer` and records pending unsignalled submissions.
struct CountingTimestampHost {
    inner: MockHost,
    features: Features,
    next_query_heap: AtomicU32,
    submit_calls: AtomicU64,
    signal_only_submits: AtomicU64,
    map_buffer_calls: AtomicU64,
}

impl CountingTimestampHost {
    fn new() -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.timestamps = true;
        features.timestamp_frequency = 1_000_000_000;
        Self {
            inner,
            features,
            next_query_heap: AtomicU32::new(1),
            submit_calls: AtomicU64::new(0),
            signal_only_submits: AtomicU64::new(0),
            map_buffer_calls: AtomicU64::new(0),
        }
    }
}

impl HostGpu for CountingTimestampHost {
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
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        self.inner.destroy_buffer(buffer);
    }
    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        self.inner.buffer_address(buffer)
    }
    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.map_buffer_calls.fetch_add(1, Ordering::AcqRel);
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, view: TextureViewId) {
        self.inner.destroy_texture_view(view);
    }
    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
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
    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(pipeline);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(list)
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(list)
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(list)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(list, barriers)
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
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)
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
    fn create_query_heap(&self, _desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        let id = self.next_query_heap.fetch_add(1, Ordering::Relaxed);
        Ok(QueryHeapId::new(id, 1))
    }
    fn destroy_query_heap(&self, _heap: QueryHeapId) {}
    fn reset_queries(&self, _list: CommandListId, _range: QueryRange) -> GpuResult<()> {
        Ok(())
    }
    fn write_timestamp(
        &self,
        _list: CommandListId,
        _heap: QueryHeapId,
        _index: u32,
    ) -> GpuResult<()> {
        Ok(())
    }
    fn resolve_queries(
        &self,
        _list: CommandListId,
        _range: QueryRange,
        _destination: GpuAddress,
    ) -> GpuResult<()> {
        Ok(())
    }
    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: FenceId) {
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        self.inner.fence_value(fence)
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.submit_calls.fetch_add(1, Ordering::AcqRel);
        if desc.command_lists.is_empty() {
            self.signal_only_submits.fetch_add(1, Ordering::AcqRel);
        }
        self.inner.submit(desc)
    }
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: SwapchainId) {
        self.inner.destroy_swapchain(swapchain);
    }
    fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
}

struct FrameCostDisableGuard;

impl Drop for FrameCostDisableGuard {
    fn drop(&mut self) {
        nyxia_d3d12::frame_cost::configure(0, false);
    }
}

/// Set in the test process that runs the body of the test below.
const OWN_PROCESS: &str = "NYXIA_TEST_FRAME_COST_OWN_PROCESS";

/// Frame costs and their GPU timers belong to the whole process, and any other test here that
/// takes a snapshot would signal the timers of this one. So it runs in a process of its own.
#[test]
fn debug_session_view_counters_never_submits_or_maps_when_gpu_frame_times_enabled() {
    if std::env::var_os(OWN_PROCESS).is_none() {
        let output = std::process::Command::new(std::env::current_exe().expect("test program"))
            .args([
                "--exact",
                "debug_channel::nonblocking_tests::debug_session_view_counters_never_submits_or_maps_when_gpu_frame_times_enabled",
                "--nocapture",
            ])
            .env(OWN_PROCESS, "1")
            .output()
            .expect("start the test program");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    nyxia_d3d12::frame_cost::configure(1_000, true);
    let _disable = FrameCostDisableGuard;

    let raw = Arc::new(CountingTimestampHost::new());
    let session_host = Arc::new(SessionHostGpu::new(Arc::clone(&raw) as Arc<dyn HostGpu>));
    let list = session_host
        .create_command_list(CommandListKind::Compute)
        .expect("create command list");
    session_host.begin_command_list(list).expect("begin");
    session_host.end_command_list(list).expect("end");
    session_host
        .submit(&SubmitDesc::new(&[list]))
        .expect("submit timed work");

    let bp = BootProbeDebugState::new(Instant::now());
    bp.attach_host(&session_host);
    let view = DebugSessionView::from_boot_probe(bp);

    let submits_before = raw.submit_calls.load(Ordering::Acquire);
    let signal_before = raw.signal_only_submits.load(Ordering::Acquire);
    let maps_before = raw.map_buffer_calls.load(Ordering::Acquire);

    let result = view.counters(CounterSections::default_sections());
    assert!(
        matches!(result.frame_cost, CounterValue::Present(_)),
        "expected frame_cost section to be present when frame_cost is enabled"
    );
    assert_eq!(
        raw.submit_calls.load(Ordering::Acquire),
        submits_before,
        "DebugSessionView::counters() must never submit to the host GPU"
    );
    assert_eq!(
        raw.signal_only_submits.load(Ordering::Acquire),
        signal_before,
        "DebugSessionView::counters() must never emit a GPU-timer signal-only submit"
    );
    assert_eq!(
        raw.map_buffer_calls.load(Ordering::Acquire),
        maps_before,
        "DebugSessionView::counters() must never map timestamp readback buffers"
    );

    // Contrast: calling full `frame_cost::snapshot()` DOES harvest and emit a signal-only submit,
    // proving the session had live unsignalled `GpuTimer` work that would have triggered Finding 1.
    let _ = nyxia_d3d12::frame_cost::snapshot();
    assert_eq!(
        raw.signal_only_submits.load(Ordering::Acquire),
        signal_before + 1,
        "expected full frame_cost::snapshot() to emit the signal-only submit"
    );

    session_host.destroy_command_list(list);
    session_host.shutdown();
}

#[test]
fn a_name_that_another_session_holds_is_refused_before_a_launch() {
    let name = format!("nyxia-test-held-{}", std::process::id());
    let held = ReservedDebugChannel::bind(&name).expect("free name");
    assert_eq!(held.name(), name);
    assert!(ReservedDebugChannel::bind(&name).is_err());
    drop(held);
    ReservedDebugChannel::bind(&name).expect("free again");
}

struct ContendedCountersProvider;

impl DebugDataProvider for ContendedCountersProvider {
    fn ping(&self) -> PingResult {
        PingResult {
            protocol_version: PROTOCOL_VERSION,
            pid: 1,
            uptime_ms: 1,
            session_mode: "launch".to_string(),
            methods: vec![
                "ping".to_string(),
                "run_state".to_string(),
                "counters".to_string(),
            ],
        }
    }

    fn run_state(&self) -> RunStateResult {
        RunStateResult {
            state: "running".to_string(),
            session_mode: "launch".to_string(),
            sampled_at_ms: 1,
            frame_count: 1,
            ms_since_last_present: Some(4),
            device_lost: false,
            pipelines_compiling: None,
            shaders_translating: None,
            demand_compile_in_flight: false,
            faulted: false,
            fault_exception: None,
            fault_exception_code: None,
            exit_code: None,
            worker_fault_count: None,
        }
    }

    fn counters(&self, sections: CounterSections) -> CountersResult {
        let mut unavailable_reasons = BTreeMap::new();
        let frame_cost = if sections.frame_cost {
            unavailable_reasons.insert(
                "frame_cost".to_string(),
                "busy: frame_cost session lock held".to_string(),
            );
            CounterValue::Null
        } else {
            CounterValue::Omitted
        };
        let memory = if sections.memory {
            unavailable_reasons.insert(
                "memory".to_string(),
                "busy: buffer_reaper lock held".to_string(),
            );
            CounterValue::Null
        } else {
            CounterValue::Omitted
        };
        CountersResult {
            sampled_at_ms: 10,
            frame_count: 3,
            frame_cost,
            memory,
            unavailable_reasons,
            ..CountersResult::default()
        }
    }
}

#[test]
fn counters_contended_sections_serialize_as_null_with_unavailable_reasons() {
    let channel = unique_channel("null-reasons");
    let listener = bind_local_ipc(&channel).expect("bind local ipc");
    let mut server = DebugChannelServer::start_with_listener(
        channel.clone(),
        Arc::from(listener),
        Arc::new(ContendedCountersProvider),
        DebugChannelTimings::default(),
    )
    .expect("start server");

    let client = connect_local_ipc(&channel).expect("connect client");
    let req = serde_json::to_vec(&json!({
        "id": 7,
        "method": "counters",
        "params": {"sections": ["frame_cost", "memory"]}
    }))
    .unwrap();
    write_raw_frame(client.as_ref(), &req, DEFAULT_TIMEOUT).expect("write request");
    let raw = read_framed_payload(client.as_ref(), MAX_RESPONSE_BYTES, DEFAULT_TIMEOUT)
        .expect("read response");
    let env: ResponseEnvelope = serde_json::from_slice(&raw).expect("parse envelope");
    assert!(env.ok);
    let obj = env.result.expect("counters result");

    // Unrequested section stays omitted; requested contended sections are explicit JSON `null`.
    assert!(obj.get("gpu").is_none());
    assert_eq!(obj.get("frame_cost"), Some(&serde_json::Value::Null));
    assert_eq!(obj.get("memory"), Some(&serde_json::Value::Null));
    assert_eq!(
        obj["unavailable_reasons"]["frame_cost"],
        json!("busy: frame_cost session lock held")
    );
    assert_eq!(
        obj["unavailable_reasons"]["memory"],
        json!("busy: buffer_reaper lock held")
    );

    // Round-trip deserialization distinguishes Omitted vs Null.
    let parsed: CountersResult = serde_json::from_value(obj).expect("parse CountersResult");
    assert_eq!(parsed.gpu, CounterValue::Omitted);
    assert_eq!(parsed.frame_cost, CounterValue::Null);
    assert_eq!(parsed.memory, CounterValue::Null);
    assert_eq!(parsed.unavailable_reasons.len(), 2);

    drop(client);
    server.stop();
}

struct BlockingCountersProvider {
    entered: Arc<BoundedGate>,
    release: Arc<BoundedGate>,
}

impl DebugDataProvider for BlockingCountersProvider {
    fn ping(&self) -> PingResult {
        ContendedCountersProvider.ping()
    }

    fn run_state(&self) -> RunStateResult {
        ContendedCountersProvider.run_state()
    }

    fn counters(&self, _sections: CounterSections) -> CountersResult {
        self.entered.release();
        let _ = self.release.wait_timeout(Duration::from_secs(5));
        CountersResult::default()
    }
}

#[test]
fn stop_returns_within_timeout_while_provider_is_answering_request() {
    let channel = unique_channel("stop-blocked");
    let listener = bind_local_ipc(&channel).expect("bind local ipc");
    let entered = BoundedGate::new();
    let release = BoundedGate::new();
    let _release_guard = release.release_guard();

    let timings = DebugChannelTimings {
        stop_join_timeout: Duration::from_millis(80),
        ..DebugChannelTimings::default()
    };
    let mut server = DebugChannelServer::start_with_listener(
        channel.clone(),
        Arc::from(listener),
        Arc::new(BlockingCountersProvider {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
        timings,
    )
    .expect("start server");

    let client = connect_local_ipc(&channel).expect("connect client");
    let req = serde_json::to_vec(&json!({"id": 1, "method": "counters"})).unwrap();
    write_raw_frame(client.as_ref(), &req, DEFAULT_TIMEOUT).expect("write counters request");

    entered.wait("worker thread entered provider.counters()");

    // `release` is still NOT signalled: `server.stop()` must return within `stop_join_timeout`
    // rather than hanging indefinitely in `handle.join()`.
    let stopped = BoundedGate::new();
    let stopped_bg = Arc::clone(&stopped);
    let stop_thread = thread::spawn(move || {
        server.stop();
        stopped_bg.release();
    });
    assert!(
        stopped.wait_timeout(Duration::from_secs(1)),
        "DebugChannelServer::stop() hung waiting on an in-flight provider call"
    );
    stop_thread.join().expect("stop thread should join");

    // Unblock the detached test worker so it exits cleanly before the test returns.
    release.release();
    drop(client);
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod unix_stop_race_tests {
    use std::io;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Duration;

    use nyxia_os::test_wait::{BoundedGate, DEFAULT_TIMEOUT};
    use nyxia_os::{
        LocalIpcListener, LocalIpcStream, OsError, OsResult, bind_local_ipc, connect_local_ipc,
    };
    use serde_json::json;

    use super::{
        BlockingCountersProvider, ContendedCountersProvider, DebugChannelServer,
        DebugChannelTimings, MAX_RESPONSE_BYTES, PROTOCOL_VERSION, ReservedDebugChannel,
        ResponseEnvelope, read_framed_payload, unique_channel, write_raw_frame,
    };

    struct DropNotifyListener {
        inner: Option<Box<dyn LocalIpcListener>>,
        endpoint: String,
        dropped: Arc<BoundedGate>,
    }

    impl DropNotifyListener {
        fn new(inner: Box<dyn LocalIpcListener>, dropped: Arc<BoundedGate>) -> Self {
            let endpoint = inner.endpoint().to_string();
            Self {
                inner: Some(inner),
                endpoint,
                dropped,
            }
        }
    }

    impl LocalIpcListener for DropNotifyListener {
        fn endpoint(&self) -> &str {
            &self.endpoint
        }

        fn accept(&self, timeout: Option<Duration>) -> OsResult<Option<Box<dyn LocalIpcStream>>> {
            self.inner
                .as_ref()
                .expect("listener stays live until Drop")
                .accept(timeout)
        }

        fn close(&self) {
            if let Some(inner) = self.inner.as_ref() {
                inner.close();
            }
        }
    }

    impl Drop for DropNotifyListener {
        fn drop(&mut self) {
            // Drop the OS listener strictly before releasing `dropped` so tests synchronize on
            // the detached thread's full cleanup without waiting for real time.
            drop(self.inner.take());
            self.dropped.release();
        }
    }

    struct LockFileCleanup(PathBuf);

    impl Drop for LockFileCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn assert_ping_ok(channel: &str, id: u64) {
        let client = connect_local_ipc(channel).expect("connect client to active debug server");
        let req = serde_json::to_vec(&json!({"id": id, "method": "ping"})).unwrap();
        write_raw_frame(client.as_ref(), &req, DEFAULT_TIMEOUT).expect("write ping");
        let raw = read_framed_payload(client.as_ref(), MAX_RESPONSE_BYTES, DEFAULT_TIMEOUT)
            .expect("read ping response");
        let env: ResponseEnvelope = serde_json::from_slice(&raw).expect("parse ping envelope");
        assert!(env.ok, "expected ok ping response, got {env:?}");
        assert_eq!(env.protocol_version, PROTOCOL_VERSION);
        assert_eq!(env.id, json!(id));
    }

    fn start_stuck_server(
        channel: &str,
    ) -> (
        DebugChannelServer,
        Box<dyn LocalIpcStream>,
        PathBuf,
        Arc<BoundedGate>,
        Arc<BoundedGate>,
    ) {
        let listener = bind_local_ipc(channel).expect("bind initial debug listener");
        let lock_path = PathBuf::from(listener.endpoint()).with_extension("lock");
        let entered = BoundedGate::new();
        let release = BoundedGate::new();
        let listener_dropped = BoundedGate::new();
        let wrapped = Arc::new(DropNotifyListener::new(
            listener,
            Arc::clone(&listener_dropped),
        ));

        let timings = DebugChannelTimings {
            // Zero join timeout detaches the stuck worker immediately without waiting for real
            // time.
            stop_join_timeout: Duration::ZERO,
            ..DebugChannelTimings::default()
        };
        let server = DebugChannelServer::start_with_listener(
            channel.to_string(),
            wrapped as Arc<dyn LocalIpcListener>,
            Arc::new(BlockingCountersProvider {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
            }),
            timings,
        )
        .expect("start stuck debug server");

        let client = connect_local_ipc(channel).expect("connect client to stuck server");
        let req = serde_json::to_vec(&json!({"id": 1, "method": "counters"})).unwrap();
        write_raw_frame(client.as_ref(), &req, DEFAULT_TIMEOUT).expect("write counters request");
        entered.wait("worker thread entered blocking provider");

        (server, client, lock_path, release, listener_dropped)
    }

    #[test]
    fn unix_stopped_channel_with_stuck_worker_refuses_clients_and_rebinds_before_worker_exits() {
        let channel = unique_channel("stop-ord1");
        let (mut server1, client1, lock_path, release, listener1_dropped) =
            start_stuck_server(&channel);
        let _cleanup_lock = LockFileCleanup(lock_path);
        let _release_guard = release.release_guard();

        server1.stop();
        drop(server1);
        assert!(
            !listener1_dropped.is_released(),
            "detached worker must still hold the old listener while stuck in the provider"
        );

        let err = connect_local_ipc(&channel)
            .err()
            .expect("new clients must be refused immediately after stop()");
        assert!(
            matches!(err, OsError::Io(ref io_err) if io_err.kind() == io::ErrorKind::NotFound),
            "expected NotFound after stop(), got {err:?}"
        );

        // Order 1: a new session reserves and starts on the same name BEFORE the detached worker
        // finishes and drops the old listener.
        let reserved = ReservedDebugChannel::bind(&channel)
            .expect("new session must take the channel name while old worker is detached");
        let mut server2 =
            DebugChannelServer::start_reserved(reserved, Arc::new(ContendedCountersProvider))
                .expect("start replacement debug server");
        assert_ping_ok(&channel, 10);

        // Now let the detached worker exit and drop the old listener; the replacement server must
        // stay reachable.
        release.release();
        drop(client1);
        listener1_dropped.wait("detached worker dropped old listener");

        assert_ping_ok(&channel, 11);
        server2.stop();
    }

    #[test]
    fn unix_stopped_channel_with_stuck_worker_exits_before_rebind() {
        let channel = unique_channel("stop-ord2");
        let (mut server1, client1, lock_path, release, listener1_dropped) =
            start_stuck_server(&channel);
        let _cleanup_lock = LockFileCleanup(lock_path);
        let _release_guard = release.release_guard();

        server1.stop();
        drop(server1);
        assert!(
            !listener1_dropped.is_released(),
            "detached worker must still hold the old listener while stuck in the provider"
        );

        let err = connect_local_ipc(&channel)
            .err()
            .expect("new clients must be refused immediately after stop()");
        assert!(
            matches!(err, OsError::Io(ref io_err) if io_err.kind() == io::ErrorKind::NotFound),
            "expected NotFound after stop(), got {err:?}"
        );

        // Order 2: the detached worker finishes and drops the old listener BEFORE the new session
        // binds the name.
        release.release();
        drop(client1);
        listener1_dropped.wait("detached worker dropped old listener");

        let err_after_drop = connect_local_ipc(&channel)
            .err()
            .expect("clients must remain refused after detached worker drops");
        assert!(
            matches!(
                err_after_drop,
                OsError::Io(ref io_err) if io_err.kind() == io::ErrorKind::NotFound
            ),
            "expected NotFound after detached worker dropped, got {err_after_drop:?}"
        );

        let reserved = ReservedDebugChannel::bind(&channel)
            .expect("new session must bind cleanly after detached worker exited");
        let mut server2 =
            DebugChannelServer::start_reserved(reserved, Arc::new(ContendedCountersProvider))
                .expect("start replacement debug server");
        assert_ping_ok(&channel, 20);
        server2.stop();
    }
}
