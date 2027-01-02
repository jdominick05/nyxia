mod signal_order;
mod value_sync_tests;

use super::{
    QUEUE_DIAG_ERROR_TEXT_MAX_CHARS, QUEUE_SUBMIT_TRACE_CAP, QUEUE_SUBMIT_WARN_CAP,
    QueueDiagDecision, QueueDiagOperation, QueueDiagOutcome, QueueDiagStage,
    XBOX_QUEUE_EXT_BASE_SLOT, XBOX_QUEUE_EXT_SLOT_COUNT, claim_queue_diag_slot,
    claim_queue_trace_slot, ext_slot_index, format_ext_slot_trace, format_gpu_error,
    format_queue_submit_diag, mark_first_hit, sanitize_diag_text,
};
use crate::types::D3D12_COMMAND_QUEUE_DESC;
use gantry_host_api::GpuError;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

#[test]
fn format_ext_slot_trace_renders_boundary_slots() {
    let line = format_ext_slot_trace(19, 0x1000usize as *mut c_void, 0x11, 0x22, 0x33);
    assert_eq!(
        line,
        "[nyxia-d3d12] ID3D12CommandQueue.ext_slot[19] (this=0x1000, a1=0x11, a2=0x22, a3=0x33) -> hr=0x80004001 (E_NOTIMPL)"
    );

    let line = format_ext_slot_trace(
        50,
        std::ptr::null_mut(),
        usize::MAX,
        0,
        0x7FFF_FFFF_FFFF_FFFF,
    );
    assert_eq!(
        line,
        "[nyxia-d3d12] ID3D12CommandQueue.ext_slot[50] (this=0x0, a1=0xffffffffffffffff, a2=0x0, a3=0x7fffffffffffffff) -> hr=0x80004001 (E_NOTIMPL)"
    );
}

#[test]
fn mark_first_hit_sets_each_bit_once_and_rejects_out_of_range() {
    let mask = AtomicU64::new(0);
    for index in 0..XBOX_QUEUE_EXT_SLOT_COUNT {
        assert!(mark_first_hit(&mask, index), "index {index} first hit");
        assert!(!mark_first_hit(&mask, index), "index {index} repeat hit");
    }
    assert_eq!(mask.load(Ordering::Relaxed), u64::from(u32::MAX));
    assert!(!mark_first_hit(&mask, XBOX_QUEUE_EXT_SLOT_COUNT));
    assert!(!mark_first_hit(&mask, 64));
    assert!(!mark_first_hit(&mask, usize::MAX));
}

#[test]
fn ext_slot_index_classifies_discovery_boundaries() {
    assert_eq!(ext_slot_index(0), None);
    assert_eq!(ext_slot_index(18), None);
    assert_eq!(ext_slot_index(XBOX_QUEUE_EXT_BASE_SLOT), Some(0));
    assert_eq!(ext_slot_index(50), Some(31));
    assert_eq!(ext_slot_index(51), None);
    assert_eq!(ext_slot_index(u32::MAX), None);
}

fn submit_diag_test_desc() -> D3D12_COMMAND_QUEUE_DESC {
    D3D12_COMMAND_QUEUE_DESC {
        ty: 2,
        priority: 7,
        flags: 0x40,
        node_mask: 0x5,
    }
}

#[test]
fn format_queue_submit_diag_renders_failures_and_successes() {
    let desc = submit_diag_test_desc();

    let execute = format_queue_submit_diag(
        QueueDiagOperation::ExecuteCommandLists,
        QueueDiagStage::Submit,
        desc,
        2,
        3,
        None,
        Some(true),
        QueueDiagOutcome::Failed(&GpuError::Unsupported("synthetic submit")),
    );
    assert_eq!(
        execute,
        "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, command_lists=2, segments=3, resubmitted=true, error=Unsupported(\"synthetic submit\") (unsupported: synthetic submit)"
    );
    assert!(!execute.contains("fence_value"));
    assert!(!execute.contains('\n'));

    let execute_first = format_queue_submit_diag(
        QueueDiagOperation::ExecuteCommandLists,
        QueueDiagStage::Submit,
        desc,
        2,
        3,
        None,
        Some(false),
        QueueDiagOutcome::Failed(&GpuError::Unsupported("synthetic submit")),
    );
    assert_eq!(
        execute_first,
        "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, command_lists=2, segments=3, resubmitted=false, error=Unsupported(\"synthetic submit\") (unsupported: synthetic submit)"
    );

    let flush = format_queue_submit_diag(
        QueueDiagOperation::ExecuteCommandLists,
        QueueDiagStage::FlushUploads,
        desc,
        2,
        0,
        None,
        None,
        QueueDiagOutcome::Failed(&GpuError::DeviceLost),
    );
    assert_eq!(
        flush,
        "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists flush_uploads failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, command_lists=2, segments=0, error=DeviceLost (device lost)"
    );

    let signal = format_queue_submit_diag(
        QueueDiagOperation::Signal,
        QueueDiagStage::Submit,
        desc,
        1,
        1,
        Some(7),
        None,
        QueueDiagOutcome::Failed(&GpuError::OutOfMemory),
    );
    assert_eq!(
        signal,
        "[nyxia-d3d12] ID3D12CommandQueue::Signal submit failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, fence_value=7, command_lists=1, segments=1, error=OutOfMemory (out of memory)"
    );

    let wait = format_queue_submit_diag(
        QueueDiagOperation::Wait,
        QueueDiagStage::CreateCommandList,
        desc,
        0,
        0,
        Some(9),
        None,
        QueueDiagOutcome::Failed(&GpuError::DeviceLost),
    );
    assert_eq!(
        wait,
        "[nyxia-d3d12] ID3D12CommandQueue::Wait create_command_list failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, fence_value=9, command_lists=0, segments=0, error=DeviceLost (device lost)"
    );

    for (stage, label) in [
        (QueueDiagStage::BeginCommandList, "begin_command_list"),
        (QueueDiagStage::EndCommandList, "end_command_list"),
        (QueueDiagStage::Submit, "submit"),
    ] {
        let line = format_queue_submit_diag(
            QueueDiagOperation::Signal,
            stage,
            desc,
            1,
            1,
            Some(7),
            None,
            QueueDiagOutcome::Failed(&GpuError::OutOfMemory),
        );
        assert!(
            line.contains(&format!(
                "ID3D12CommandQueue::Signal {label} failed: queue={{type=2, priority=7, flags=0x40, node_mask=0x5}}, fence_value=7, command_lists=1, segments=1, error=OutOfMemory (out of memory)"
            )),
            "unexpected signal stage line: {line}"
        );
        let line = format_queue_submit_diag(
            QueueDiagOperation::Wait,
            stage,
            desc,
            1,
            1,
            Some(9),
            None,
            QueueDiagOutcome::Failed(&GpuError::DeviceLost),
        );
        assert!(
            line.contains(&format!(
                "ID3D12CommandQueue::Wait {label} failed: queue={{type=2, priority=7, flags=0x40, node_mask=0x5}}, fence_value=9, command_lists=1, segments=1, error=DeviceLost (device lost)"
            )),
            "unexpected wait stage line: {line}"
        );
    }

    let execute_ok = format_queue_submit_diag(
        QueueDiagOperation::ExecuteCommandLists,
        QueueDiagStage::Submit,
        desc,
        1,
        1,
        None,
        None,
        QueueDiagOutcome::Ok,
    );
    assert_eq!(
        execute_ok,
        "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit ok: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, command_lists=1, segments=1"
    );
    assert!(!execute_ok.contains("error="));
    assert!(!execute_ok.contains("fence_value"));

    let signal_ok = format_queue_submit_diag(
        QueueDiagOperation::Signal,
        QueueDiagStage::Submit,
        desc,
        1,
        1,
        Some(7),
        None,
        QueueDiagOutcome::Ok,
    );
    assert_eq!(
        signal_ok,
        "[nyxia-d3d12] ID3D12CommandQueue::Signal submit ok: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, fence_value=7, command_lists=1, segments=1"
    );
    assert!(!signal_ok.contains("error="));
}

#[test]
fn sanitize_diag_text_escapes_controls_and_bounds_chars() {
    let raw = "line1\nline2\r\t\u{0007}end";
    let clean = sanitize_diag_text(raw, QUEUE_DIAG_ERROR_TEXT_MAX_CHARS);
    assert_eq!(clean, "line1\\nline2\\r\\t\\u{0007}end");
    assert!(!clean.contains('\n'));
    assert!(!clean.contains('\r'));
    assert_eq!(clean.lines().count(), 1);

    let line = format_queue_submit_diag(
        QueueDiagOperation::ExecuteCommandLists,
        QueueDiagStage::Submit,
        submit_diag_test_desc(),
        1,
        1,
        None,
        None,
        QueueDiagOutcome::Failed(&GpuError::Unsupported(raw)),
    );
    assert!(!line.contains('\n'));
    assert!(!line.contains('\r'));
    assert_eq!(line.lines().count(), 1);
    assert!(line.contains("Unsupported(\"line1\\nline2\\r\\t\\u{7}end\")"));
    assert!(line.contains("(unsupported: line1\\nline2\\r\\t\\u{0007}end)"));

    let long_reason: &'static str = Box::leak(
        "漢"
            .repeat(QUEUE_DIAG_ERROR_TEXT_MAX_CHARS + 25)
            .into_boxed_str(),
    );
    let bounded = sanitize_diag_text(long_reason, QUEUE_DIAG_ERROR_TEXT_MAX_CHARS);
    assert_eq!(bounded.chars().count(), QUEUE_DIAG_ERROR_TEXT_MAX_CHARS + 3);
    assert!(bounded.ends_with("..."));
    assert!(
        bounded
            .strip_suffix("...")
            .is_some_and(|body| body.chars().count() == QUEUE_DIAG_ERROR_TEXT_MAX_CHARS)
    );

    let exact = "a".repeat(QUEUE_DIAG_ERROR_TEXT_MAX_CHARS);
    assert_eq!(
        sanitize_diag_text(&exact, QUEUE_DIAG_ERROR_TEXT_MAX_CHARS),
        exact
    );
    assert!(!sanitize_diag_text(&exact, QUEUE_DIAG_ERROR_TEXT_MAX_CHARS).ends_with("..."));

    let long_line = format_queue_submit_diag(
        QueueDiagOperation::Signal,
        QueueDiagStage::Submit,
        submit_diag_test_desc(),
        1,
        1,
        Some(7),
        None,
        QueueDiagOutcome::Failed(&GpuError::Unsupported(long_reason)),
    );
    assert_eq!(long_line.lines().count(), 1);
    assert!(!long_line.contains('\n'));
    assert_eq!(long_line.matches("...").count(), 2);
    assert!(long_line.ends_with("...)"));

    assert_eq!(
        format_gpu_error(&GpuError::InvalidArgument("synthetic arg")),
        "InvalidArgument(\"synthetic arg\") (invalid argument: synthetic arg)"
    );
}

#[test]
fn claim_queue_diag_slot_is_bounded_and_saturating() {
    let counter = AtomicU32::new(0);
    for _ in 0..QUEUE_SUBMIT_WARN_CAP {
        assert_eq!(
            claim_queue_diag_slot(&counter, QUEUE_SUBMIT_WARN_CAP),
            QueueDiagDecision::Emit
        );
    }
    assert_eq!(
        claim_queue_diag_slot(&counter, QUEUE_SUBMIT_WARN_CAP),
        QueueDiagDecision::SuppressedNotice
    );
    for _ in 0..4 {
        assert_eq!(
            claim_queue_diag_slot(&counter, QUEUE_SUBMIT_WARN_CAP),
            QueueDiagDecision::Drop
        );
    }
    assert_eq!(counter.load(Ordering::Relaxed), QUEUE_SUBMIT_WARN_CAP + 5);

    let saturated = AtomicU32::new(u32::MAX);
    assert_eq!(
        claim_queue_diag_slot(&saturated, QUEUE_SUBMIT_WARN_CAP),
        QueueDiagDecision::Drop
    );
    assert_eq!(saturated.load(Ordering::Relaxed), u32::MAX);

    let near_saturated = AtomicU32::new(u32::MAX - 1);
    assert_eq!(
        claim_queue_diag_slot(&near_saturated, QUEUE_SUBMIT_WARN_CAP),
        QueueDiagDecision::Drop
    );
    assert_eq!(near_saturated.load(Ordering::Relaxed), u32::MAX);
    assert_eq!(
        claim_queue_diag_slot(&near_saturated, QUEUE_SUBMIT_WARN_CAP),
        QueueDiagDecision::Drop
    );
    assert_eq!(near_saturated.load(Ordering::Relaxed), u32::MAX);

    let zero_cap = AtomicU32::new(0);
    assert_eq!(
        claim_queue_diag_slot(&zero_cap, 0),
        QueueDiagDecision::SuppressedNotice
    );
    assert_eq!(claim_queue_diag_slot(&zero_cap, 0), QueueDiagDecision::Drop);
}

#[test]
fn claim_queue_diag_slot_concurrent_claims_are_linearizable() {
    let counter = AtomicU32::new(0);
    let emits = AtomicUsize::new(0);
    let notices = AtomicUsize::new(0);
    let drops = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for _ in 0..50 {
                    match claim_queue_diag_slot(&counter, QUEUE_SUBMIT_WARN_CAP) {
                        QueueDiagDecision::Emit => {
                            emits.fetch_add(1, Ordering::Relaxed);
                        }
                        QueueDiagDecision::SuppressedNotice => {
                            notices.fetch_add(1, Ordering::Relaxed);
                        }
                        QueueDiagDecision::Drop => {
                            drops.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });
    assert_eq!(
        emits.load(Ordering::Relaxed),
        QUEUE_SUBMIT_WARN_CAP as usize
    );
    assert_eq!(notices.load(Ordering::Relaxed), 1);
    assert_eq!(
        drops.load(Ordering::Relaxed),
        8 * 50 - (QUEUE_SUBMIT_WARN_CAP as usize + 1)
    );
    assert_eq!(counter.load(Ordering::Relaxed), 8 * 50);
}

#[test]
fn claim_queue_trace_slot_respects_enabled_and_cap() {
    let disabled = AtomicU32::new(0);
    for _ in 0..5 {
        assert!(!claim_queue_trace_slot(
            &disabled,
            false,
            QUEUE_SUBMIT_TRACE_CAP
        ));
    }
    assert_eq!(disabled.load(Ordering::Relaxed), 0);

    let counter = AtomicU32::new(0);
    for _ in 0..4 {
        assert!(claim_queue_trace_slot(&counter, true, 4));
    }
    for _ in 0..3 {
        assert!(!claim_queue_trace_slot(&counter, true, 4));
    }
    assert_eq!(counter.load(Ordering::Relaxed), 7);

    let saturated = AtomicU32::new(u32::MAX);
    assert!(!claim_queue_trace_slot(
        &saturated,
        true,
        QUEUE_SUBMIT_TRACE_CAP
    ));
    assert_eq!(saturated.load(Ordering::Relaxed), u32::MAX);

    let near_saturated = AtomicU32::new(u32::MAX - 1);
    assert!(!claim_queue_trace_slot(
        &near_saturated,
        true,
        QUEUE_SUBMIT_TRACE_CAP
    ));
    assert_eq!(near_saturated.load(Ordering::Relaxed), u32::MAX);
    assert!(!claim_queue_trace_slot(
        &near_saturated,
        true,
        QUEUE_SUBMIT_TRACE_CAP
    ));
    assert_eq!(near_saturated.load(Ordering::Relaxed), u32::MAX);
}

struct StrictOneShotHost {
    inner: gantry_host_api::mock::MockHost,
    submitted: std::sync::Mutex<std::collections::HashSet<gantry_host_api::CommandListId>>,
    submit_batches: std::sync::Mutex<Vec<Vec<gantry_host_api::CommandListId>>>,
    live_lists: std::sync::Mutex<std::collections::HashSet<gantry_host_api::CommandListId>>,
    ops: std::sync::Mutex<
        std::collections::HashMap<gantry_host_api::CommandListId, Vec<&'static str>>,
    >,
    created_count: AtomicUsize,
    wait_idle_calls: AtomicUsize,
    fail_next_begin: std::sync::atomic::AtomicBool,
    fail_next_submit: std::sync::atomic::AtomicBool,
}

impl StrictOneShotHost {
    fn new() -> Self {
        Self {
            inner: gantry_host_api::mock::MockHost::new(),
            submitted: std::sync::Mutex::new(std::collections::HashSet::new()),
            submit_batches: std::sync::Mutex::new(Vec::new()),
            live_lists: std::sync::Mutex::new(std::collections::HashSet::new()),
            ops: std::sync::Mutex::new(std::collections::HashMap::new()),
            created_count: AtomicUsize::new(0),
            wait_idle_calls: AtomicUsize::new(0),
            fail_next_begin: std::sync::atomic::AtomicBool::new(false),
            fail_next_submit: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn record(&self, list: gantry_host_api::CommandListId, op: &'static str) {
        self.ops
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry(list)
            .or_default()
            .push(op);
    }

    fn ops_for(&self, list: gantry_host_api::CommandListId) -> Vec<&'static str> {
        self.ops
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&list)
            .cloned()
            .unwrap_or_default()
    }

    fn batches(&self) -> Vec<Vec<gantry_host_api::CommandListId>> {
        self.submit_batches
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    fn live_count(&self) -> usize {
        self.live_lists
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .len()
    }
}

impl gantry_host_api::HostGpu for StrictOneShotHost {
    fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &gantry_host_api::device::Features {
        self.inner.features()
    }
    fn create_buffer(
        &self,
        desc: &gantry_host_api::resource::BufferDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, buffer: gantry_host_api::BufferId) {
        self.inner.destroy_buffer(buffer);
    }
    fn buffer_desc(
        &self,
        buffer: gantry_host_api::BufferId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(
        &self,
        buffer: gantry_host_api::BufferId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::GpuAddress> {
        self.inner.buffer_address(buffer)
    }
    fn map_buffer(
        &self,
        buffer: gantry_host_api::BufferId,
        offset: u64,
        size: u64,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::MappedRange<'_>> {
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: gantry_host_api::TextureId) {
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(
        &self,
        texture: gantry_host_api::TextureId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(
        &self,
        desc: &gantry_host_api::resource::TextureViewDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, view: gantry_host_api::TextureViewId) {
        self.inner.destroy_texture_view(view);
    }
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: gantry_host_api::DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: gantry_host_api::DescriptorHeapId,
        first: u32,
        descriptors: &[gantry_host_api::descriptor::Descriptor],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(
        &self,
        desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn create_graphics_pipeline_ex(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDescEx<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
        self.inner.create_graphics_pipeline_ex(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: gantry_host_api::GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, pipeline: gantry_host_api::ComputePipelineId) {
        self.inner.destroy_compute_pipeline(pipeline);
    }
    fn create_command_list(
        &self,
        kind: gantry_host_api::command::CommandListKind,
    ) -> gantry_host_api::GpuResult<gantry_host_api::CommandListId> {
        let id = self.inner.create_command_list(kind)?;
        self.created_count.fetch_add(1, Ordering::Relaxed);
        self.live_lists
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(id);
        Ok(id)
    }
    fn destroy_command_list(&self, list: gantry_host_api::CommandListId) {
        self.live_lists
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&list);
        self.submitted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&list);
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        if self.fail_next_begin.swap(false, Ordering::AcqRel) {
            return Err(GpuError::InvalidArgument("injected begin failure"));
        }
        self.ops
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&list);
        self.submitted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&list);
        self.inner.begin_command_list(list)
    }
    fn end_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.end_command_list(list)
    }
    fn reset_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.ops
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&list);
        self.submitted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&list);
        self.inner.reset_command_list(list)
    }
    fn barriers(
        &self,
        list: gantry_host_api::CommandListId,
        barriers: &[gantry_host_api::command::Barrier],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.barriers(list, barriers)?;
        self.record(list, "barriers");
        Ok(())
    }
    fn copy_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_buffer(list, copy)?;
        self.record(list, "copy_buffer");
        Ok(())
    }
    fn copy_texture(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::TextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_texture(list, copy)?;
        self.record(list, "copy_texture");
        Ok(())
    }
    fn copy_buffer_to_texture(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)?;
        self.record(list, "copy_buffer_to_texture");
        Ok(())
    }
    fn copy_texture_to_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)?;
        self.record(list, "copy_texture_to_buffer");
        Ok(())
    }
    fn clear_render_target(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        color: [f32; 4],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.clear_render_target(list, view, color)?;
        self.record(list, "clear_render_target");
        Ok(())
    }
    fn clear_depth_stencil(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)?;
        self.record(list, "clear_depth_stencil");
        Ok(())
    }
    fn begin_render_pass(
        &self,
        list: gantry_host_api::CommandListId,
        desc: &gantry_host_api::command::RenderPassDesc<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.begin_render_pass(list, desc)?;
        self.record(list, "begin_render_pass");
        Ok(())
    }
    fn end_render_pass(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.end_render_pass(list)?;
        self.record(list, "end_render_pass");
        Ok(())
    }
    fn set_viewports(
        &self,
        list: gantry_host_api::CommandListId,
        viewports: &[gantry_host_api::command::Viewport],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_viewports(list, viewports)?;
        self.record(list, "set_viewports");
        Ok(())
    }
    fn set_scissors(
        &self,
        list: gantry_host_api::CommandListId,
        scissors: &[gantry_host_api::command::ScissorRect],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_scissors(list, scissors)?;
        self.record(list, "set_scissors");
        Ok(())
    }
    fn bind_graphics_pipeline(
        &self,
        list: gantry_host_api::CommandListId,
        pipeline: gantry_host_api::GraphicsPipelineId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)?;
        self.record(list, "bind_graphics_pipeline");
        Ok(())
    }
    fn bind_compute_pipeline(
        &self,
        list: gantry_host_api::CommandListId,
        pipeline: gantry_host_api::ComputePipelineId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)?;
        self.record(list, "bind_compute_pipeline");
        Ok(())
    }
    fn set_root_constants(
        &self,
        list: gantry_host_api::CommandListId,
        constants: gantry_host_api::command::RootConstants<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_root_constants(list, constants)?;
        self.record(list, "set_root_constants");
        Ok(())
    }
    fn set_root_descriptor(
        &self,
        list: gantry_host_api::CommandListId,
        descriptor: gantry_host_api::command::RootDescriptor,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)?;
        self.record(list, "set_root_descriptor");
        Ok(())
    }
    fn set_descriptor_table(
        &self,
        list: gantry_host_api::CommandListId,
        table: gantry_host_api::command::DescriptorTable<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_descriptor_table(list, table)?;
        self.record(list, "set_descriptor_table");
        Ok(())
    }
    fn set_vertex_buffers(
        &self,
        list: gantry_host_api::CommandListId,
        first_slot: u32,
        views: &[gantry_host_api::command::VertexBufferView],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)?;
        self.record(list, "set_vertex_buffers");
        Ok(())
    }
    fn set_index_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::command::IndexBufferView,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_index_buffer(list, view)?;
        self.record(list, "set_index_buffer");
        Ok(())
    }
    fn draw(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DrawArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.draw(list, args)?;
        self.record(list, "draw");
        Ok(())
    }
    fn draw_indexed(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DrawIndexedArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.draw_indexed(list, args)?;
        self.record(list, "draw_indexed");
        Ok(())
    }
    fn dispatch(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DispatchArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.dispatch(list, args)?;
        self.record(list, "dispatch");
        Ok(())
    }
    fn create_fence(
        &self,
        initial_value: u64,
    ) -> gantry_host_api::GpuResult<gantry_host_api::FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: gantry_host_api::FenceId) {
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: gantry_host_api::FenceId) -> gantry_host_api::GpuResult<u64> {
        self.inner.fence_value(fence)
    }
    fn submit(
        &self,
        desc: &gantry_host_api::command::SubmitDesc<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        if self.fail_next_submit.swap(false, Ordering::AcqRel) {
            return Err(GpuError::InvalidArgument("injected submit failure"));
        }
        // Enforce VkHost's one-time-submit rule: submitting any already-submitted handle
        // fails the entire submission with `InvalidArgument("command list is not closed")`.
        let mut submitted = self.submitted.lock().unwrap_or_else(|p| p.into_inner());
        let mut seen_in_batch = std::collections::HashSet::new();
        for &id in desc.command_lists {
            if submitted.contains(&id) || !seen_in_batch.insert(id) {
                return Err(GpuError::InvalidArgument("command list is not closed"));
            }
        }
        self.inner.submit(desc)?;
        submitted.extend(desc.command_lists.iter().copied());
        self.submit_batches
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(desc.command_lists.to_vec());
        Ok(())
    }
    fn wait_fence(
        &self,
        fence: gantry_host_api::FenceId,
        value: u64,
        timeout_ns: Option<u64>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> gantry_host_api::GpuResult<()> {
        self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
        self.inner.destroy_swapchain(swapchain);
    }
    fn swapchain_info(
        &self,
        swapchain: gantry_host_api::SwapchainId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        timeout_ns: Option<u64>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
}

struct SampleGraphicsResources {
    _rt_res: crate::com::ComPtr<crate::resource::ID3D12Resource>,
    _rtv_heap: crate::com::ComPtr<crate::heap::ID3D12DescriptorHeap>,
    _pso: crate::com::ComPtr<crate::pipeline::ID3D12PipelineState>,
}

fn record_sample_graphics_commands(
    host: &std::sync::Arc<StrictOneShotHost>,
    descriptors: &std::sync::Arc<crate::heap::DescriptorRegistry>,
    upload_tracker: &crate::resource::UploadTracker,
    cl: &crate::com::ComPtr<crate::cmdlist::ID3D12GraphicsCommandList>,
) -> SampleGraphicsResources {
    use gantry_host_api::HostGpu as _;
    let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
    let format = gantry_host_api::resource::Format::R8G8B8A8Unorm;
    let rt_tex = host
        .create_texture(&gantry_host_api::resource::TextureDesc::texture_2d(
            16,
            16,
            format,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
        ))
        .expect("rt tex");
    let rt_res = crate::resource::new_resource(
        std::sync::Arc::clone(&host_dyn),
        crate::resource::ResourceHandle::Texture { id: rt_tex, format },
        crate::types::D3D12_RESOURCE_DESC {
            dimension: crate::types::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: crate::types::DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: crate::types::DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: crate::types::D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: crate::types::D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        },
        crate::types::D3D12_HEAP_PROPERTIES {
            ty: crate::types::D3D12_HEAP_TYPE_DEFAULT,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        },
        crate::types::D3D12_HEAP_FLAG_NONE,
        gantry_host_api::resource::MemoryClass::Device,
        0,
        upload_tracker,
    );
    let rt_view = host
        .create_texture_view(&gantry_host_api::resource::TextureViewDesc::level_zero(
            rt_tex, format,
        ))
        .expect("rt view");
    let (rtv_storage, _) = crate::heap::try_alloc_descriptor_heap_storage(1).expect("storage");
    let rtv_heap = crate::heap::new_descriptor_heap(
        std::sync::Arc::clone(&host_dyn),
        std::sync::Arc::clone(descriptors),
        crate::types::D3D12_DESCRIPTOR_HEAP_DESC {
            ty: crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: 0,
            node_mask: 0,
        },
        None,
        crate::heap::HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(rtv_storage)),
        vec![crate::heap::CpuDescriptorSlot::Rtv {
            view: rt_view,
            texture: rt_tex,
            format,
            width: 16,
            height: 16,
            mip: 0,
        }],
    )
    .expect("rtv heap");
    let rtv_cpu = crate::types::D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: rtv_heap.state.entry.cpu_base(),
    };
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let pso = crate::pipeline::new_graphics_pipeline(
        host_dyn,
        crate::pipeline::GraphicsPipelineTemplate::new(
            rs_id,
            std::sync::Arc::new(vec![0u32; 1]),
            std::sync::Arc::new(vec![0u32; 1]),
            Vec::new(),
            Vec::new(),
            vec![gantry_host_api::pipeline::RenderTargetState::new(format)],
            None,
            gantry_host_api::pipeline::DepthState::default(),
            gantry_host_api::pipeline::RasterState::default(),
            1,
            gantry_host_api::pipeline::PrimitiveTopology::TriangleList,
            None,
            None,
            crate::pipeline::GraphicsVariantCache::new(),
            None,
        ),
    );
    let barrier = crate::types::D3D12_RESOURCE_BARRIER {
        ty: crate::types::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        flags: 0,
        u: crate::types::D3D12_RESOURCE_BARRIER_UNION {
            transition: crate::types::D3D12_RESOURCE_TRANSITION_BARRIER {
                resource: rt_res.as_void_ptr(),
                subresource: crate::types::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: crate::types::D3D12_RESOURCE_STATE_COMMON,
                state_after: crate::types::D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
        },
    };
    let clear = [0.1f32, 0.2, 0.3, 1.0];
    let vtbl = unsafe { &*cl.vtbl };
    unsafe {
        (vtbl.resource_barrier)(cl.as_void_ptr(), 1, &barrier);
        (vtbl.clear_render_target_view)(cl.as_void_ptr(), rtv_cpu, &clear, 0, std::ptr::null());
        (vtbl.set_pipeline_state)(cl.as_void_ptr(), pso.as_void_ptr());
        (vtbl.om_set_render_targets)(cl.as_void_ptr(), 1, &rtv_cpu, 0, std::ptr::null());
        (vtbl.draw_instanced)(cl.as_void_ptr(), 3, 1, 0, 0);
        assert_eq!((vtbl.close)(cl.as_void_ptr()), crate::com::S_OK);
    }
    SampleGraphicsResources {
        _rt_res: rt_res,
        _rtv_heap: rtv_heap,
        _pso: pso,
    }
}

#[test]
fn resubmit_empty_closed_command_list_succeeds_without_double_submit() {
    let host = std::sync::Arc::new(StrictOneShotHost::new());
    let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
    let queue = super::new_command_queue(
        std::sync::Arc::clone(&host_dyn),
        std::sync::Arc::new(crate::resource::UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC::default(),
    );
    let cl = crate::cmdlist::new_command_list(
        host_dyn,
        std::sync::Arc::new(crate::heap::DescriptorRegistry::new()),
        std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create cl");
    let cl_vtbl = unsafe { &*cl.vtbl };
    assert_eq!(
        unsafe { (cl_vtbl.close)(cl.as_void_ptr()) },
        crate::com::S_OK
    );
    assert_eq!(host.created_count.load(Ordering::Relaxed), 1);

    let orig = cl.state.collect_closed_segments().expect("closed")[0];
    let lists = [cl.as_void_ptr()];
    unsafe {
        super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr());
        // Resubmit empty closed command list: materializes a fresh empty one-shot handle
        // so submission/failure semantics are preserved without double-submitting `orig`.
        super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr());
    }
    let batches = host.batches();
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0], vec![orig]);
    assert_eq!(batches[1].len(), 1);
    assert_ne!(batches[1][0], orig);
    assert!(host.ops_for(batches[1][0]).is_empty());
    assert_eq!(host.created_count.load(Ordering::Relaxed), 2);
    drop(cl);
    assert_eq!(host.live_count(), 0);
}

#[test]
fn resubmit_non_empty_command_list_replays_and_reset_restores_direct_path() {
    let host = std::sync::Arc::new(StrictOneShotHost::new());
    let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
    let descriptors = std::sync::Arc::new(crate::heap::DescriptorRegistry::new());
    let upload_tracker = std::sync::Arc::new(crate::resource::UploadTracker::default());
    let queue = super::new_command_queue(
        std::sync::Arc::clone(&host_dyn),
        std::sync::Arc::clone(&upload_tracker),
        D3D12_COMMAND_QUEUE_DESC::default(),
    );
    let cl = crate::cmdlist::new_command_list(
        host_dyn,
        std::sync::Arc::clone(&descriptors),
        std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create cl");
    let _res = record_sample_graphics_commands(&host, &descriptors, &upload_tracker, &cl);
    let orig = cl.state.collect_closed_segments().expect("closed")[0];
    let orig_ops = host.ops_for(orig);
    assert!(orig_ops.contains(&"barriers"));
    assert!(orig_ops.contains(&"clear_render_target"));
    assert!(orig_ops.contains(&"bind_graphics_pipeline"));
    assert!(orig_ops.contains(&"draw"));

    let lists = [cl.as_void_ptr()];
    // First submit uses `orig` directly (zero extra command list creation).
    unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
    assert_eq!(host.created_count.load(Ordering::Relaxed), 1);
    assert_eq!(host.batches().len(), 1);
    assert_eq!(host.batches()[0], vec![orig]);

    // Resubmit creates a fresh one-shot replay list with identical ops and destroys it
    // immediately after `submit` returns so live count stays bounded at 1.
    unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
    assert_eq!(host.created_count.load(Ordering::Relaxed), 2);
    assert_eq!(host.batches().len(), 2);
    let replay1 = host.batches()[1][0];
    assert_ne!(replay1, orig);
    assert_eq!(host.ops_for(replay1), orig_ops);
    assert_eq!(host.live_count(), 1);

    // Reset clears `replay_ops` without forcing `wait_idle` when no scratch buffers exist,
    // and restores the direct path.
    let wait_before = host.wait_idle_calls.load(Ordering::Relaxed);
    let cl_vtbl = unsafe { &*cl.vtbl };
    assert_eq!(
        unsafe { (cl_vtbl.reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut()) },
        crate::com::S_OK
    );
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), wait_before);
    assert_eq!(host.live_count(), 1);
    assert_eq!(
        unsafe { (cl_vtbl.close)(cl.as_void_ptr()) },
        crate::com::S_OK
    );
    unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
    assert_eq!(host.created_count.load(Ordering::Relaxed), 2);
    assert_eq!(host.batches().len(), 3);
    assert_eq!(host.batches()[2], vec![orig]);

    drop(cl);
    assert_eq!(host.live_count(), 0);
}

#[test]
fn duplicate_command_list_in_single_batch_submits_orig_and_replay_and_cleans_on_drop() {
    let host = std::sync::Arc::new(StrictOneShotHost::new());
    let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
    let descriptors = std::sync::Arc::new(crate::heap::DescriptorRegistry::new());
    let upload_tracker = std::sync::Arc::new(crate::resource::UploadTracker::default());
    let queue = super::new_command_queue(
        std::sync::Arc::clone(&host_dyn),
        std::sync::Arc::clone(&upload_tracker),
        D3D12_COMMAND_QUEUE_DESC::default(),
    );
    let cl = crate::cmdlist::new_command_list(
        host_dyn,
        std::sync::Arc::clone(&descriptors),
        std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create cl");
    let _res = record_sample_graphics_commands(&host, &descriptors, &upload_tracker, &cl);
    let orig = cl.state.collect_closed_segments().expect("closed")[0];
    let orig_ops = host.ops_for(orig);

    // Passing [cl, cl] in one ExecuteCommandLists batch submits [orig, replay].
    let lists = [cl.as_void_ptr(), cl.as_void_ptr()];
    unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 2, lists.as_ptr()) };
    assert_eq!(host.batches().len(), 1);
    assert_eq!(host.batches()[0].len(), 2);
    assert_eq!(host.batches()[0][0], orig);
    let replay = host.batches()[0][1];
    assert_ne!(replay, orig);
    assert_eq!(host.ops_for(replay), orig_ops);
    assert_eq!(host.live_count(), 1);

    // Drop without Reset destroys `orig` without forcing `wait_idle` when no scratch
    // buffers are retained.
    let wait_before = host.wait_idle_calls.load(Ordering::Relaxed);
    drop(cl);
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), wait_before);
    assert_eq!(host.live_count(), 0);
}

#[test]
fn aborted_batch_validation_destroys_pending_replay_handles() {
    let host = std::sync::Arc::new(StrictOneShotHost::new());
    let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
    let descriptors = std::sync::Arc::new(crate::heap::DescriptorRegistry::new());
    let upload_tracker = std::sync::Arc::new(crate::resource::UploadTracker::default());
    let queue = super::new_command_queue(
        std::sync::Arc::clone(&host_dyn),
        std::sync::Arc::clone(&upload_tracker),
        D3D12_COMMAND_QUEUE_DESC::default(),
    );
    let cl = crate::cmdlist::new_command_list(
        std::sync::Arc::clone(&host_dyn),
        std::sync::Arc::clone(&descriptors),
        std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create cl");
    let unclosed = crate::cmdlist::new_command_list(
        host_dyn,
        std::sync::Arc::clone(&descriptors),
        std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create unclosed");
    let _res = record_sample_graphics_commands(&host, &descriptors, &upload_tracker, &cl);
    assert_eq!(host.live_count(), 2);

    // [cl, cl, unclosed] materializes a replay for the second `cl`, then rejects on `unclosed`.
    let lists = [cl.as_void_ptr(), cl.as_void_ptr(), unclosed.as_void_ptr()];
    unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 3, lists.as_ptr()) };
    assert!(host.batches().is_empty());
    assert_eq!(
        host.live_count(),
        2,
        "uncommitted replay handle must be destroyed"
    );
    assert!(
        !cl.state
            .collect_closed_segments_with_resubmit()
            .expect("still closed")
            .1,
        "aborted batch must not mark command list submitted"
    );

    drop(cl);
    drop(unclosed);
    assert_eq!(host.live_count(), 0);
}

#[test]
fn resubmit_empty_closed_command_list_1000_times_does_not_leak() {
    let host = std::sync::Arc::new(StrictOneShotHost::new());
    let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
    let queue = super::new_command_queue(
        std::sync::Arc::clone(&host_dyn),
        std::sync::Arc::new(crate::resource::UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC::default(),
    );
    let cl = crate::cmdlist::new_command_list(
        host_dyn,
        std::sync::Arc::new(crate::heap::DescriptorRegistry::new()),
        std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create cl");
    let cl_vtbl = unsafe { &*cl.vtbl };
    assert_eq!(
        unsafe { (cl_vtbl.close)(cl.as_void_ptr()) },
        crate::com::S_OK
    );

    let lists = [cl.as_void_ptr()];
    unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
    for _ in 0..1000 {
        unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        assert_eq!(host.live_count(), 1);
    }
    assert_eq!(host.batches().len(), 1001);
    assert_eq!(host.created_count.load(Ordering::Relaxed), 1001);
    drop(cl);
    assert_eq!(host.live_count(), 0);
}

#[test]
fn resubmit_non_empty_command_list_1000_times_and_failed_submit_do_not_leak() {
    let host = std::sync::Arc::new(StrictOneShotHost::new());
    let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
    let descriptors = std::sync::Arc::new(crate::heap::DescriptorRegistry::new());
    let upload_tracker = std::sync::Arc::new(crate::resource::UploadTracker::default());
    let queue = super::new_command_queue(
        std::sync::Arc::clone(&host_dyn),
        std::sync::Arc::clone(&upload_tracker),
        D3D12_COMMAND_QUEUE_DESC::default(),
    );
    let cl = crate::cmdlist::new_command_list(
        host_dyn,
        std::sync::Arc::clone(&descriptors),
        std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create cl");
    let _res = record_sample_graphics_commands(&host, &descriptors, &upload_tracker, &cl);
    let orig = cl.state.collect_closed_segments().expect("closed")[0];
    let orig_ops = host.ops_for(orig);

    let lists = [cl.as_void_ptr()];
    unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
    for _ in 0..1000 {
        unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        assert_eq!(host.live_count(), 1);
    }
    let batches = host.batches();
    assert_eq!(batches.len(), 1001);
    assert_eq!(batches[0], vec![orig]);
    for batch in &batches[1..] {
        assert_eq!(batch.len(), 1);
        assert_ne!(batch[0], orig);
        assert_eq!(host.ops_for(batch[0]), orig_ops);
    }

    // Submit failure on a resubmitted batch still destroys the replay handle immediately.
    host.fail_next_submit.store(true, Ordering::Release);
    unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
    assert_eq!(host.live_count(), 1);
    assert_eq!(host.batches().len(), 1001);

    drop(cl);
    assert_eq!(host.live_count(), 0);
}

#[test]
fn queue_sync_cmd_pool_reuses_bounds_discards_failed_and_drops_cleanly() {
    use gantry_host_api::HostGpu as _;

    let host = std::sync::Arc::new(StrictOneShotHost::new());
    let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
    let queue = super::new_command_queue(
        std::sync::Arc::clone(&host_dyn),
        std::sync::Arc::new(crate::resource::UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC::default(),
    );
    let fence_id = host.create_fence(0).expect("fence");
    let fence = crate::fence::new_fence(std::sync::Arc::clone(&host_dyn), fence_id, 0, None);

    // 100 sequential Signal/Wait calls submit pure fence ops with empty command_lists and
    // create zero dummy command lists.
    for i in 1..=50u64 {
        assert_eq!(
            unsafe { super::queue_signal(queue.as_void_ptr(), fence.as_void_ptr(), i) },
            crate::com::S_OK
        );
        assert_eq!(
            unsafe { super::queue_wait(queue.as_void_ptr(), fence.as_void_ptr(), i) },
            crate::com::S_OK
        );
    }
    assert_eq!(host.created_count.load(Ordering::Relaxed), 0);
    assert_eq!(host.live_count(), 0);
    assert_eq!(host.fence_value(fence_id).expect("fence value"), 50);
    assert_eq!(host.batches().len(), 100);
    assert!(
        host.batches().iter().all(|b| b.is_empty()),
        "pure fence Signal/Wait must submit empty command_lists"
    );

    // Submit failures on pure fence Signal/Wait return E_FAIL without allocating command lists.
    host.fail_next_submit.store(true, Ordering::Release);
    assert_eq!(
        unsafe { super::queue_signal(queue.as_void_ptr(), fence.as_void_ptr(), 51) },
        crate::com::E_FAIL
    );
    assert_eq!(host.created_count.load(Ordering::Relaxed), 0);
    assert_eq!(host.live_count(), 0);
    assert_eq!(
        unsafe { super::queue_signal(queue.as_void_ptr(), fence.as_void_ptr(), 52) },
        crate::com::S_OK
    );
    assert_eq!(host.created_count.load(Ordering::Relaxed), 0);
    assert_eq!(host.live_count(), 0);
    assert_eq!(host.fence_value(fence_id).expect("fence value"), 52);

    host.fail_next_submit.store(true, Ordering::Release);
    assert_eq!(
        unsafe { super::queue_wait(queue.as_void_ptr(), fence.as_void_ptr(), 52) },
        crate::com::E_FAIL
    );
    assert_eq!(host.created_count.load(Ordering::Relaxed), 0);
    assert_eq!(host.live_count(), 0);
    assert_eq!(
        unsafe { super::queue_wait(queue.as_void_ptr(), fence.as_void_ptr(), 52) },
        crate::com::S_OK
    );
    assert_eq!(host.created_count.load(Ordering::Relaxed), 0);
    assert_eq!(host.live_count(), 0);

    // Concurrent Signal/Wait calls across threads never allocate dummy command lists.
    let queue_addr = queue.as_void_ptr() as usize;
    let fence_addr = fence.as_void_ptr() as usize;
    std::thread::scope(|scope| {
        for t in 0..4usize {
            scope.spawn(move || {
                let q = queue_addr as *mut c_void;
                let f = fence_addr as *mut c_void;
                for i in 0..25u64 {
                    let v = 100 + (t as u64) * 100 + i;
                    assert_eq!(unsafe { super::queue_signal(q, f, v) }, crate::com::S_OK);
                    assert_eq!(unsafe { super::queue_wait(q, f, v) }, crate::com::S_OK);
                }
            });
        }
    });
    assert_eq!(host.created_count.load(Ordering::Relaxed), 0);
    assert_eq!(host.live_count(), 0);

    // Direct sync_cmd_pool acquisitions (used for value-sync GlobalBarrier::FULL lists) keep at
    // most MAX_POOLED_SYNC_CMDLISTS idle handles.
    let mut held = Vec::new();
    for _ in 0..(super::MAX_POOLED_SYNC_CMDLISTS + 2) {
        held.push(queue.state.acquire_sync_cmdlist().expect("acquire"));
    }
    assert_eq!(host.live_count(), super::MAX_POOLED_SYNC_CMDLISTS + 2);
    for cmd in held {
        queue.state.release_sync_cmdlist(cmd, true);
    }
    assert_eq!(host.live_count(), super::MAX_POOLED_SYNC_CMDLISTS);

    // Dropping the queue destroys all remaining pooled handles.
    drop(fence);
    drop(queue);
    assert_eq!(host.live_count(), 0);
}

#[test]
fn bop_writes_require_live_writable_pin_and_fail_closed_without_pinner() {
    use super::*;
    use crate::exports::GuestMemoryPin;

    struct ReadableOnlyPinner;
    impl GuestMemoryPinner for ReadableOnlyPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            None
        }
    }

    struct TrackingWritablePin(Arc<AtomicUsize>);
    impl GuestMemoryPin for TrackingWritablePin {}
    impl Drop for TrackingWritablePin {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Release);
        }
    }

    struct TrackingWritablePinner {
        allowed: (usize, usize),
        active: Arc<AtomicUsize>,
        calls: AtomicUsize,
    }
    impl GuestMemoryPinner for TrackingWritablePinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            None
        }
        fn pin_writable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let end = addr.checked_add(size)?;
            if addr >= self.allowed.0 && end <= self.allowed.1 {
                self.active.fetch_add(1, Ordering::AcqRel);
                Some(Box::new(TrackingWritablePin(Arc::clone(&self.active))))
            } else {
                None
            }
        }
    }

    let target = Box::new(AtomicU32::new(0x1111_2222));
    let addr = (&*target as *const AtomicU32) as usize;

    // Default `pin_writable` fails closed.
    let ro_pinner: Arc<dyn GuestMemoryPinner> = Arc::new(ReadableOnlyPinner);
    assert!(ro_pinner.pin_writable(addr, 4).is_none());

    // Missing pinner fails closed.
    execute_bop_writes(&[QueuedBopWrite {
        write: PendingBottomOfPipeWrite::U32 {
            address: addr as u64,
            value: 0xDEAD_BEEF,
        },
        pinner: None,
        bop_gen: 0,
        scheduler: None,
    }]);
    assert_eq!(target.load(Ordering::Acquire), 0x1111_2222);

    // Readable-only pinner (`pin_writable == None`) fails closed.
    execute_bop_writes(&[QueuedBopWrite {
        write: PendingBottomOfPipeWrite::U32 {
            address: addr as u64,
            value: 0xDEAD_BEEF,
        },
        pinner: Some(ro_pinner),
        bop_gen: 0,
        scheduler: None,
    }]);
    assert_eq!(target.load(Ordering::Acquire), 0x1111_2222);

    // Writable pinner acquires and releases a live pin around the atomic store.
    let active = Arc::new(AtomicUsize::new(0));
    let pinner = Arc::new(TrackingWritablePinner {
        allowed: (addr, addr + 4),
        active: Arc::clone(&active),
        calls: AtomicUsize::new(0),
    });
    let pinner_dyn: Arc<dyn GuestMemoryPinner> = pinner.clone();
    execute_bop_writes(&[QueuedBopWrite {
        write: PendingBottomOfPipeWrite::U32 {
            address: addr as u64,
            value: 0x55AA_33CC,
        },
        pinner: Some(Arc::clone(&pinner_dyn)),
        bop_gen: 0,
        scheduler: None,
    }]);
    assert_eq!(target.load(Ordering::Acquire), 0x55AA_33CC);
    assert_eq!(pinner.calls.load(Ordering::Relaxed), 1);
    assert_eq!(active.load(Ordering::Acquire), 0);

    // Out-of-range write fails closed.
    execute_bop_writes(&[QueuedBopWrite {
        write: PendingBottomOfPipeWrite::U32 {
            address: (addr + 4) as u64,
            value: 0x9999_9999,
        },
        pinner: Some(pinner_dyn),
        bop_gen: 0,
        scheduler: None,
    }]);
    assert_eq!(target.load(Ordering::Acquire), 0x55AA_33CC);
}

#[test]
fn bop_writes_wait_for_fence_replay_cancel_fail_closed_and_drop() {
    use super::*;
    use crate::cmdlist::{BufferAddressRegistry, UmaAutoImporter, new_xbox_command_list_with_uma};
    use crate::com::E_INVALIDARG;
    use crate::heap::DescriptorRegistry;
    use crate::resource::UploadTracker;
    use crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT;
    use std::collections::HashMap;
    use std::sync::Condvar;
    use std::time::Duration;

    struct GatedFenceHost {
        inner: gantry_host_api::mock::MockHost,
        create_fence_calls: AtomicU64,
        destroy_fence_calls: AtomicU64,
        gate: (Mutex<(bool, bool)>, Condvar), // (released, fail_wait)
    }
    impl GatedFenceHost {
        fn new() -> Self {
            Self {
                inner: gantry_host_api::mock::MockHost::new(),
                create_fence_calls: AtomicU64::new(0),
                destroy_fence_calls: AtomicU64::new(0),
                gate: (Mutex::new((false, false)), Condvar::new()),
            }
        }
        fn release_all(&self) {
            let (lock, cvar) = &self.gate;
            let mut g = lock.lock().unwrap();
            g.0 = true;
            cvar.notify_all();
        }
        fn fail_all(&self) {
            let (lock, cvar) = &self.gate;
            let mut g = lock.lock().unwrap();
            g.1 = true;
            cvar.notify_all();
        }
    }
    impl HostGpu for GatedFenceHost {
        fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &gantry_host_api::device::Features {
            self.inner.features()
        }
        fn create_buffer(
            &self,
            desc: &gantry_host_api::resource::BufferDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, id: gantry_host_api::BufferId) {
            self.inner.destroy_buffer(id);
        }
        fn buffer_desc(
            &self,
            id: gantry_host_api::BufferId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::BufferDesc> {
            self.inner.buffer_desc(id)
        }
        fn buffer_address(
            &self,
            id: gantry_host_api::BufferId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::GpuAddress> {
            self.inner.buffer_address(id)
        }
        fn map_buffer(
            &self,
            id: gantry_host_api::BufferId,
            offset: u64,
            size: u64,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::MappedRange<'_>> {
            self.inner.map_buffer(id, offset, size)
        }
        fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(
            &self,
            desc: &gantry_host_api::resource::TextureDesc,
        ) -> gantry_host_api::GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, id: TextureId) {
            self.inner.destroy_texture(id);
        }
        fn texture_desc(
            &self,
            id: TextureId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::TextureDesc> {
            self.inner.texture_desc(id)
        }
        fn create_texture_view(
            &self,
            desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, id: gantry_host_api::TextureViewId) {
            self.inner.destroy_texture_view(id);
        }
        fn create_descriptor_heap(
            &self,
            desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, id: gantry_host_api::DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(id);
        }
        fn write_descriptors(
            &self,
            heap: gantry_host_api::DescriptorHeapId,
            first: u32,
            descriptors: &[gantry_host_api::descriptor::Descriptor],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
            self.inner.destroy_root_signature(id);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, id: gantry_host_api::GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(id);
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, id: gantry_host_api::ComputePipelineId) {
            self.inner.destroy_compute_pipeline(id);
        }
        fn create_command_list(
            &self,
            kind: gantry_host_api::command::CommandListKind,
        ) -> gantry_host_api::GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(
            &self,
            list: CommandListId,
            barriers: &[gantry_host_api::command::Barrier],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::BufferCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::TextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: gantry_host_api::TextureViewId,
            color: [f32; 4],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: gantry_host_api::TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &gantry_host_api::command::RenderPassDesc<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(
            &self,
            list: CommandListId,
            vps: &[gantry_host_api::command::Viewport],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_viewports(list, vps)
        }
        fn set_scissors(
            &self,
            list: CommandListId,
            scs: &[gantry_host_api::command::ScissorRect],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_scissors(list, scs)
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            p: gantry_host_api::GraphicsPipelineId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, p)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            p: gantry_host_api::ComputePipelineId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.bind_compute_pipeline(list, p)
        }
        fn set_root_constants(
            &self,
            list: CommandListId,
            constants: gantry_host_api::command::RootConstants<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: CommandListId,
            descriptor: gantry_host_api::command::RootDescriptor,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: gantry_host_api::command::DescriptorTable<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first: u32,
            views: &[gantry_host_api::command::VertexBufferView],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_vertex_buffers(list, first, views)
        }
        fn set_index_buffer(
            &self,
            list: CommandListId,
            view: gantry_host_api::command::IndexBufferView,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(
            &self,
            list: CommandListId,
            args: gantry_host_api::command::DrawArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(
            &self,
            list: CommandListId,
            args: gantry_host_api::command::DrawIndexedArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(
            &self,
            list: CommandListId,
            args: gantry_host_api::command::DispatchArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial: u64) -> gantry_host_api::GpuResult<FenceId> {
            self.create_fence_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.create_fence(initial)
        }
        fn destroy_fence(&self, id: FenceId) {
            self.destroy_fence_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.destroy_fence(id);
        }
        fn fence_value(&self, id: FenceId) -> gantry_host_api::GpuResult<u64> {
            self.inner.fence_value(id)
        }
        fn wait_fence(
            &self,
            id: FenceId,
            value: u64,
            timeout_ns: Option<u64>,
        ) -> gantry_host_api::GpuResult<()> {
            let (lock, cvar) = &self.gate;
            let mut g = lock.lock().unwrap();
            match timeout_ns {
                Some(ns) => {
                    let deadline = Instant::now() + Duration::from_nanos(ns);
                    while !g.0 && !g.1 {
                        let now = Instant::now();
                        if now >= deadline {
                            return Err(GpuError::Timeout);
                        }
                        let (next, res) = cvar.wait_timeout(g, deadline - now).unwrap();
                        g = next;
                        if res.timed_out() && !g.0 && !g.1 {
                            return Err(GpuError::Timeout);
                        }
                    }
                }
                None => {
                    while !g.0 && !g.1 {
                        g = cvar.wait(g).unwrap();
                    }
                }
            }
            if g.1 {
                return Err(GpuError::DeviceLost);
            }
            drop(g);
            self.inner.wait_fence(id, value, timeout_ns)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> gantry_host_api::GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_idle(&self) -> gantry_host_api::GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(
            &self,
            desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, id: gantry_host_api::SwapchainId) {
            self.inner.destroy_swapchain(id);
        }
        fn swapchain_info(
            &self,
            id: gantry_host_api::SwapchainId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.swapchain_info(id)
        }
        fn resize_swapchain(
            &self,
            id: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.resize_swapchain(id, width, height)
        }
        fn acquire_next_image(
            &self,
            id: gantry_host_api::SwapchainId,
            timeout_ns: Option<u64>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            self.inner.acquire_next_image(id, timeout_ns)
        }
        fn present(
            &self,
            id: gantry_host_api::SwapchainId,
            image: gantry_host_api::swapchain::AcquiredImage,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::PresentResult> {
            self.inner.present(id, image)
        }
    }

    type SlotFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);

    let val32 = Box::new(AtomicU32::new(0));
    let val64 = Box::new(AtomicU64::new(0));
    let ro32 = Box::new(AtomicU32::new(0xAAAA_AAAA));
    let addr32 = (&*val32 as *const AtomicU32) as usize;
    let addr64 = (&*val64 as *const AtomicU64) as usize;
    let ro_addr = (&*ro32 as *const AtomicU32) as usize;
    let uncomm_addr = ro_addr.wrapping_add(0x4000_0000) & !7usize;

    struct TestPin;
    impl crate::exports::GuestMemoryPin for TestPin {}
    struct TestWritablePinner {
        addr32: usize,
        addr64: usize,
    }
    impl GuestMemoryPinner for TestWritablePinner {
        fn pin_readable(
            &self,
            _addr: usize,
            _size: usize,
        ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
            None
        }
        fn pin_writable(
            &self,
            addr: usize,
            size: usize,
        ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
            if (addr == self.addr32 && size == 4) || (addr == self.addr64 && size == 8) {
                Some(Box::new(TestPin))
            } else {
                None
            }
        }
    }
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(TestWritablePinner { addr32, addr64 });

    let host_impl = Arc::new(GatedFenceHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let uma = Arc::new(UmaAutoImporter::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        None,
        Some(pinner),
        true,
    ));
    let queue = new_command_queue_for_origin(
        Arc::clone(&host),
        Arc::new(UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Xbox,
    );
    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(Arc::clone(&uma)),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let cl_ptr = cl.as_void_ptr();
    let vtbl = unsafe { *(cl_ptr as *const *const usize) };
    let slot71: SlotFn = unsafe { std::mem::transmute(*vtbl.add(71)) };
    let slot72: SlotFn = unsafe { std::mem::transmute(*vtbl.add(72)) };
    let slot73: SlotFn = unsafe { std::mem::transmute(*vtbl.add(73)) };
    let slot74: SlotFn = unsafe { std::mem::transmute(*vtbl.add(74)) };
    let close_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> HRESULT) =
        unsafe { std::mem::transmute(*vtbl.add(9)) };
    let reset_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT
    ) = unsafe { std::mem::transmute(*vtbl.add(10)) };

    // Validation: null/unaligned rejected.
    assert_eq!(
        unsafe { slot71(std::ptr::null_mut(), addr32, 1, 0) },
        E_INVALIDARG
    );
    assert_eq!(unsafe { slot71(cl_ptr, 0, 1, 0) }, E_INVALIDARG);
    assert_eq!(unsafe { slot71(cl_ptr, addr32 + 1, 1, 0) }, E_INVALIDARG);
    assert_eq!(unsafe { slot72(cl_ptr, addr64 + 4, 1, 0) }, E_INVALIDARG);
    assert_eq!(unsafe { slot73(cl_ptr, addr32 + 1, 1, 0) }, E_INVALIDARG);
    assert_eq!(unsafe { slot74(cl_ptr, addr64 + 4, 1, 0) }, E_INVALIDARG);

    // No fence created for empty submissions.
    assert_eq!(unsafe { close_fn(cl_ptr) }, S_OK);
    let list_arr = [cl_ptr];
    unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, list_arr.as_ptr()) };
    assert_eq!(host_impl.create_fence_calls.load(Ordering::Relaxed), 0);

    // Record writable 32/64 writes, read-only & uncommitted writes, and waits.
    assert_eq!(
        unsafe { reset_fn(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert_eq!(unsafe { slot71(cl_ptr, addr32, 0x1122_3344, 0) }, S_OK);
    assert_eq!(
        unsafe { slot72(cl_ptr, addr64, 0x0123_4567_89AB_CDEF, 0) },
        S_OK
    );
    assert_eq!(unsafe { slot71(cl_ptr, ro_addr, 0xDEAD_BEEF, 0) }, S_OK);
    assert_eq!(unsafe { slot71(cl_ptr, uncomm_addr, 0xDEAD_BEEF, 0) }, S_OK);
    assert_eq!(unsafe { slot73(cl_ptr, addr32, 0x1122_3344, 0) }, S_OK);
    assert_eq!(
        unsafe { slot74(cl_ptr, addr64, 0x0123_4567_89AB_CDEF, 0) },
        S_OK
    );
    assert_eq!(unsafe { close_fn(cl_ptr) }, S_OK);
    // Writing to a closed command list is rejected.
    assert_eq!(unsafe { slot71(cl_ptr, addr32, 99, 0) }, E_INVALIDARG);

    // Submit while fence gate is closed -> guest memory must NOT change yet.
    unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, list_arr.as_ptr()) };
    std::thread::sleep(Duration::from_millis(25));
    assert_eq!(val32.load(Ordering::Acquire), 0);
    assert_eq!(val64.load(Ordering::Acquire), 0);
    assert_eq!(ro32.load(Ordering::Acquire), 0xAAAA_AAAA);
    assert_eq!(host_impl.create_fence_calls.load(Ordering::Relaxed), 1);

    // Release fence gate -> writes appear strictly after completion.
    host_impl.release_all();
    let wait_for = |pred: &dyn Fn() -> bool| {
        for _ in 0..200 {
            if pred() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        false
    };
    assert!(wait_for(&|| {
        val32.load(Ordering::Acquire) == 0x1122_3344
            && val64.load(Ordering::Acquire) == 0x0123_4567_89AB_CDEF
    }));
    assert_eq!(ro32.load(Ordering::Acquire), 0xAAAA_AAAA);

    // Resubmission replays the writes and reuses the single shared fence.
    val32.store(0, Ordering::Release);
    val64.store(0, Ordering::Release);
    unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, list_arr.as_ptr()) };
    assert!(wait_for(&|| {
        val32.load(Ordering::Acquire) == 0x1122_3344
            && val64.load(Ordering::Acquire) == 0x0123_4567_89AB_CDEF
    }));
    assert_eq!(host_impl.create_fence_calls.load(Ordering::Relaxed), 1);

    // Reset cancels previously recorded writes.
    val32.store(0, Ordering::Release);
    val64.store(0, Ordering::Release);
    assert_eq!(
        unsafe { reset_fn(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert_eq!(unsafe { slot71(cl_ptr, addr32, 0x5555_6666, 0) }, S_OK);
    assert_eq!(
        unsafe { reset_fn(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert_eq!(unsafe { close_fn(cl_ptr) }, S_OK);
    unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, list_arr.as_ptr()) };
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(val32.load(Ordering::Acquire), 0);

    // Drop cancels unsubmitted writes.
    drop(cl);
    drop(queue);
    assert_eq!(host_impl.destroy_fence_calls.load(Ordering::Relaxed), 1);

    // DeviceLost during wait_fence aborts pending writes and drops cleanly without destroying
    // the unconfirmed fence.
    let lost_host_impl = Arc::new(GatedFenceHost::new());
    lost_host_impl.fail_all();
    let lost_host: Arc<dyn HostGpu> = lost_host_impl.clone();
    let lost_queue = new_command_queue_for_origin(
        Arc::clone(&lost_host),
        Arc::new(UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Xbox,
    );
    let lost_cl = new_xbox_command_list_with_uma(
        Arc::clone(&lost_host),
        Arc::new(DescriptorRegistry::new()),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(Arc::clone(&uma)),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("lost cl");
    let lost_cl_ptr = lost_cl.as_void_ptr();
    val32.store(0, Ordering::Release);
    assert_eq!(unsafe { slot71(lost_cl_ptr, addr32, 0x9999_8888, 0) }, S_OK);
    assert_eq!(unsafe { close_fn(lost_cl_ptr) }, S_OK);
    let lost_arr = [lost_cl_ptr];
    unsafe { queue_execute_command_lists(lost_queue.as_void_ptr(), 1, lost_arr.as_ptr()) };
    drop(lost_cl);
    drop(lost_queue);
    assert_eq!(val32.load(Ordering::Acquire), 0);
    assert_eq!(lost_host_impl.create_fence_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        lost_host_impl.destroy_fence_calls.load(Ordering::Relaxed),
        0
    );

    // Stuck fence (never signaled) aborts promptly on queue drop via bounded poll timeout
    // without hanging, writing guest memory, or destroying the unconfirmed fence.
    let stuck_host_impl = Arc::new(GatedFenceHost::new());
    let stuck_host: Arc<dyn HostGpu> = stuck_host_impl.clone();
    let stuck_queue = new_command_queue_for_origin(
        Arc::clone(&stuck_host),
        Arc::new(UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Xbox,
    );
    let stuck_cl = new_xbox_command_list_with_uma(
        Arc::clone(&stuck_host),
        Arc::new(DescriptorRegistry::new()),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(Arc::clone(&uma)),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("stuck cl");
    let stuck_cl_ptr = stuck_cl.as_void_ptr();
    val32.store(0, Ordering::Release);
    assert_eq!(
        unsafe { slot71(stuck_cl_ptr, addr32, 0x7777_6666, 0) },
        S_OK
    );
    assert_eq!(unsafe { close_fn(stuck_cl_ptr) }, S_OK);
    let stuck_arr = [stuck_cl_ptr];
    unsafe { queue_execute_command_lists(stuck_queue.as_void_ptr(), 1, stuck_arr.as_ptr()) };
    let drop_start = Instant::now();
    drop(stuck_cl);
    drop(stuck_queue);
    assert!(drop_start.elapsed() < Duration::from_secs(2));
    assert_eq!(val32.load(Ordering::Acquire), 0);
    assert_eq!(
        stuck_host_impl.create_fence_calls.load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        stuck_host_impl.destroy_fence_calls.load(Ordering::Relaxed),
        0
    );
}

#[test]
fn present_x_trace_formatting_and_multiplane_sampling() {
    use super::*;
    // Formatting with both planes present vs absent.
    let line_both = format_present_x_trace(500, 2, 77, 1, Some(10), Some(20), S_OK);
    assert_eq!(
        line_both,
        "[nyxia-d3d12] ID3D12CommandQueue::PresentX (call=500, plane_count=2, token=77, resource_count=1, plane0_tex=10, plane1_tex=20) -> hr=0x00000000 (S_OK)"
    );
    let line_none = format_present_x_trace(0, 1, 1, 1, None, None, E_INVALIDARG);
    assert_eq!(
        line_none,
        "[nyxia-d3d12] ID3D12CommandQueue::PresentX (call=0, plane_count=1, token=1, resource_count=1, plane0_tex=none, plane1_tex=none) -> hr=0x80070057 (E_INVALIDARG)"
    );

    // Sampling: 0..16, 500..=504, 1000..=1004, 2000..=2004 (16 + 5 + 5 + 5 = 31).
    let ord = AtomicU64::new(0);
    let mp = AtomicU32::new(0);
    let mut sampled = Vec::new();
    for _ in 0..2100 {
        if let Some(c) = should_emit_present_x_trace(&ord, &mp, 1) {
            sampled.push(c);
        }
    }
    assert_eq!(sampled.len(), 31);
    assert!(sampled.contains(&0));
    assert!(sampled.contains(&15));
    assert!(!sampled.contains(&16));
    assert!(sampled.contains(&500));
    assert!(sampled.contains(&504));
    assert!(sampled.contains(&1000));
    assert!(sampled.contains(&1004));
    assert!(sampled.contains(&2000));
    assert!(sampled.contains(&2004));

    // Multiplane switch after call 2100 is never starved, capped at 8 calls.
    let mut mp_calls = Vec::new();
    for _ in 0..20 {
        if let Some(c) = should_emit_present_x_trace(&ord, &mp, 2) {
            mp_calls.push(c);
        }
    }
    assert_eq!(mp_calls.len(), QUEUE_PRESENT_X_MULTIPLANE_CAP as usize);
    assert_eq!(mp_calls[0], 2100);
    assert_eq!(mp_calls[7], 2107);

    // Safe pointer helper rejects null, misaligned, and unregistered pointers.
    assert_eq!(live_resource_texture_id(std::ptr::null_mut()), None);
    assert_eq!(live_resource_texture_id(0x13 as *mut c_void), None);
    let fake_plane = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
        resource_count: 1,
        pp_resources: std::ptr::null(),
        ..Default::default()
    };
    assert_eq!(unsafe { plane_resource0_texture_id(&fake_plane) }, None);
    let misaligned_pp = 0x13 as *const *mut c_void;
    let fake_plane2 = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
        resource_count: 1,
        pp_resources: misaligned_pp,
        ..Default::default()
    };
    assert_eq!(unsafe { plane_resource0_texture_id(&fake_plane2) }, None);
}

#[test]
fn diag_rtv_readback_probe_stats_skips_and_clean_teardown() {
    use super::*;
    use gantry_host_api::resource::{MemoryClass, ResourceState, TextureDesc, TextureUsage};

    assert_eq!(
        compute_rgba8_pixel_stats(&[0, 0, 0, 0, 10, 200, 30, 128, 0, 0, 0, 255]),
        (200, 255, 2)
    );
    assert_eq!(compute_rgba8_pixel_stats(&[0, 0, 0, 0]), (0, 0, 0));

    struct ProbeHost {
        inner: gantry_host_api::mock::MockHost,
        create_buf: AtomicU64,
        destroy_buf: AtomicU64,
        create_cmd: AtomicU64,
        destroy_cmd: AtomicU64,
        create_fence: AtomicU64,
        destroy_fence: AtomicU64,
        barriers: Mutex<Vec<(ResourceState, ResourceState)>>,
    }
    impl ProbeHost {
        fn new() -> Self {
            Self {
                inner: gantry_host_api::mock::MockHost::new(),
                create_buf: AtomicU64::new(0),
                destroy_buf: AtomicU64::new(0),
                create_cmd: AtomicU64::new(0),
                destroy_cmd: AtomicU64::new(0),
                create_fence: AtomicU64::new(0),
                destroy_fence: AtomicU64::new(0),
                barriers: Mutex::new(Vec::new()),
            }
        }
    }
    impl HostGpu for ProbeHost {
        fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &gantry_host_api::device::Features {
            self.inner.features()
        }
        fn create_buffer(
            &self,
            desc: &gantry_host_api::resource::BufferDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
            self.create_buf.fetch_add(1, Ordering::Relaxed);
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, id: gantry_host_api::BufferId) {
            self.destroy_buf.fetch_add(1, Ordering::Relaxed);
            self.inner.destroy_buffer(id);
        }
        fn buffer_desc(
            &self,
            id: gantry_host_api::BufferId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::BufferDesc> {
            self.inner.buffer_desc(id)
        }
        fn buffer_address(
            &self,
            id: gantry_host_api::BufferId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::GpuAddress> {
            self.inner.buffer_address(id)
        }
        fn map_buffer(
            &self,
            id: gantry_host_api::BufferId,
            offset: u64,
            size: u64,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::MappedRange<'_>> {
            self.inner.map_buffer(id, offset, size)
        }
        fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> gantry_host_api::GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, id: TextureId) {
            self.inner.destroy_texture(id);
        }
        fn texture_desc(&self, id: TextureId) -> gantry_host_api::GpuResult<TextureDesc> {
            self.inner.texture_desc(id)
        }
        fn create_texture_view(
            &self,
            desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, id: gantry_host_api::TextureViewId) {
            self.inner.destroy_texture_view(id);
        }
        fn create_descriptor_heap(
            &self,
            desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, id: gantry_host_api::DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(id);
        }
        fn write_descriptors(
            &self,
            heap: gantry_host_api::DescriptorHeapId,
            first: u32,
            descriptors: &[gantry_host_api::descriptor::Descriptor],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
            self.inner.destroy_root_signature(id);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, id: gantry_host_api::GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(id);
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, id: gantry_host_api::ComputePipelineId) {
            self.inner.destroy_compute_pipeline(id);
        }
        fn create_command_list(
            &self,
            kind: gantry_host_api::command::CommandListKind,
        ) -> gantry_host_api::GpuResult<CommandListId> {
            self.create_cmd.fetch_add(1, Ordering::Relaxed);
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.destroy_cmd.fetch_add(1, Ordering::Relaxed);
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(
            &self,
            list: CommandListId,
            barriers: &[gantry_host_api::command::Barrier],
        ) -> gantry_host_api::GpuResult<()> {
            let mut log = self.barriers.lock().unwrap();
            for b in barriers {
                if matches!(
                    b.target,
                    gantry_host_api::command::BarrierTarget::Texture { .. }
                ) {
                    log.push((b.before, b.after));
                }
            }
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::BufferCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::TextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: gantry_host_api::TextureViewId,
            color: [f32; 4],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: gantry_host_api::TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &gantry_host_api::command::RenderPassDesc<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(
            &self,
            list: CommandListId,
            vps: &[gantry_host_api::command::Viewport],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_viewports(list, vps)
        }
        fn set_scissors(
            &self,
            list: CommandListId,
            scs: &[gantry_host_api::command::ScissorRect],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_scissors(list, scs)
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            p: gantry_host_api::GraphicsPipelineId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, p)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            p: gantry_host_api::ComputePipelineId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.bind_compute_pipeline(list, p)
        }
        fn set_root_constants(
            &self,
            list: CommandListId,
            constants: gantry_host_api::command::RootConstants<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: CommandListId,
            descriptor: gantry_host_api::command::RootDescriptor,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: gantry_host_api::command::DescriptorTable<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first: u32,
            views: &[gantry_host_api::command::VertexBufferView],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_vertex_buffers(list, first, views)
        }
        fn set_index_buffer(
            &self,
            list: CommandListId,
            view: gantry_host_api::command::IndexBufferView,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(
            &self,
            list: CommandListId,
            args: gantry_host_api::command::DrawArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(
            &self,
            list: CommandListId,
            args: gantry_host_api::command::DrawIndexedArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(
            &self,
            list: CommandListId,
            args: gantry_host_api::command::DispatchArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, value: u64) -> gantry_host_api::GpuResult<FenceId> {
            self.create_fence.fetch_add(1, Ordering::Relaxed);
            self.inner.create_fence(value)
        }
        fn destroy_fence(&self, id: FenceId) {
            self.destroy_fence.fetch_add(1, Ordering::Relaxed);
            self.inner.destroy_fence(id);
        }
        fn fence_value(&self, id: FenceId) -> gantry_host_api::GpuResult<u64> {
            self.inner.fence_value(id)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> gantry_host_api::GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_fence(
            &self,
            id: FenceId,
            value: u64,
            timeout_ns: Option<u64>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.wait_fence(id, value, timeout_ns)
        }
        fn wait_idle(&self) -> gantry_host_api::GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(
            &self,
            desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(
            &self,
            swapchain: gantry_host_api::SwapchainId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            timeout_ns: Option<u64>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            image: gantry_host_api::swapchain::AcquiredImage,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    let probe_host = Arc::new(ProbeHost::new());
    let host_dyn: Arc<dyn HostGpu> = probe_host.clone();
    let tracker = UploadTracker::default();
    let queue = new_command_queue(
        Arc::clone(&host_dyn),
        Arc::new(UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC::default(),
    );
    let tex_desc = TextureDesc::texture_2d(
        2,
        2,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            render_target: true,
            copy_source: true,
            sampled: true,
            ..Default::default()
        },
    )
    .starting_in(ResourceState::ShaderResource);
    let offscreen_id = host_dyn.create_texture(&tex_desc).expect("offscreen");
    let presented_id = host_dyn.create_texture(&tex_desc).expect("presented");
    let rtv_desc = crate::types::D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width: 2,
        height: 2,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: crate::types::DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: crate::types::DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        ..Default::default()
    };
    let offscreen = crate::resource::new_resource(
        Arc::clone(&host_dyn),
        ResourceHandle::Texture {
            id: offscreen_id,
            format: Format::R8G8B8A8Unorm,
        },
        rtv_desc,
        crate::types::D3D12_HEAP_PROPERTIES::default(),
        0,
        MemoryClass::Device,
        0,
        &tracker,
    );
    offscreen
        .state
        .inner
        .set_tracked_texture_state(ResourceState::ShaderResource);

    *queue.state.last_drawn_rtv0.lock().unwrap() = Some(Arc::downgrade(&offscreen.state.inner));

    // Wrong frame -> skipped without setting fired flag.
    let fired = AtomicBool::new(false);
    let mut emitted = Vec::new();
    queue
        .state
        .maybe_probe_offscreen_rtv_with(&fired, 499, presented_id, |l| emitted.push(l));
    assert!(emitted.is_empty());
    assert!(!fired.load(Ordering::Acquire));

    // Same texture as presented -> skipped cleanly.
    let same_fired = AtomicBool::new(false);
    queue
        .state
        .maybe_probe_offscreen_rtv_with(&same_fired, 500, offscreen_id, |l| emitted.push(l));
    assert!(emitted.is_empty());
    assert!(same_fired.load(Ordering::Acquire));

    // Dead Weak -> skipped cleanly.
    let dead_res = crate::resource::new_resource(
        Arc::clone(&host_dyn),
        ResourceHandle::Texture {
            id: presented_id,
            format: Format::R8G8B8A8Unorm,
        },
        rtv_desc,
        crate::types::D3D12_HEAP_PROPERTIES::default(),
        0,
        MemoryClass::Device,
        0,
        &tracker,
    );
    let dead_weak = Arc::downgrade(&dead_res.state.inner);
    drop(dead_res);
    assert!(dead_weak.upgrade().is_none());
    *queue.state.last_drawn_rtv0.lock().unwrap() = Some(dead_weak);
    let dead_fired = AtomicBool::new(false);
    queue
        .state
        .maybe_probe_offscreen_rtv_with(&dead_fired, 500, offscreen_id, |l| emitted.push(l));
    assert!(emitted.is_empty());

    // Live offscreen texture at frame 500 -> emits once, uses tracked state, tears down cleanly.
    *queue.state.last_drawn_rtv0.lock().unwrap() = Some(Arc::downgrade(&offscreen.state.inner));
    queue
        .state
        .maybe_probe_offscreen_rtv_with(&fired, 500, presented_id, |l| emitted.push(l));
    assert_eq!(emitted.len(), 1);
    assert!(emitted[0].starts_with("[nyxia-d3d12] diag_rtv_readback frame=500 "));
    assert!(emitted[0].contains("dims=2x2 fmt=R8G8B8A8Unorm state=ShaderResource "));
    assert_eq!(
        *probe_host.barriers.lock().unwrap(),
        vec![
            (ResourceState::ShaderResource, ResourceState::CopySource),
            (ResourceState::CopySource, ResourceState::ShaderResource),
        ]
    );
    assert_eq!(
        probe_host.create_buf.load(Ordering::Relaxed),
        probe_host.destroy_buf.load(Ordering::Relaxed)
    );
    assert_eq!(
        probe_host.create_cmd.load(Ordering::Relaxed),
        probe_host.destroy_cmd.load(Ordering::Relaxed)
    );
    assert_eq!(
        probe_host.create_fence.load(Ordering::Relaxed),
        probe_host.destroy_fence.load(Ordering::Relaxed)
    );
    assert_eq!(probe_host.create_buf.load(Ordering::Relaxed), 1);

    // Second call at frame 500 is blocked by the one-shot flag.
    queue
        .state
        .maybe_probe_offscreen_rtv_with(&fired, 500, presented_id, |l| emitted.push(l));
    assert_eq!(emitted.len(), 1);

    // Undefined state is promoted to Common after probe.
    offscreen
        .state
        .inner
        .set_tracked_texture_state(ResourceState::Undefined);
    let undef_fired = AtomicBool::new(false);
    probe_host.barriers.lock().unwrap().clear();
    queue
        .state
        .maybe_probe_offscreen_rtv_with(&undef_fired, 500, presented_id, |l| emitted.push(l));
    assert_eq!(emitted.len(), 2);
    assert!(emitted[1].contains("state=Undefined "));
    assert_eq!(
        *probe_host.barriers.lock().unwrap(),
        vec![
            (ResourceState::Undefined, ResourceState::CopySource),
            (ResourceState::CopySource, ResourceState::Common),
        ]
    );
    assert_eq!(
        offscreen.state.inner.current_texture_state(),
        ResourceState::Common
    );
}

#[test]
fn scratch_buffer_reaper_retires_nonblockingly_and_handles_resubmit_multiqueue_drop_and_b4g4r4a4() {
    use super::*;
    use crate::cmdlist::{BufferAddressRegistry, new_command_list};
    use crate::heap::DescriptorRegistry;
    use crate::resource::UploadTracker;
    use crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT;
    use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
    use std::collections::HashMap;
    use std::time::Duration;

    // Hold the shared milestone test lock because this test submits via
    // `queue_execute_command_lists`, which increments process-wide submission counters.
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    struct ControlledTimelineHost {
        inner: gantry_host_api::mock::MockHost,
        fence_values: Mutex<HashMap<FenceId, u64>>,
        create_fence_calls: AtomicU64,
        destroy_fence_calls: AtomicU64,
        destroyed_fences: Mutex<Vec<FenceId>>,
        destroyed_buffers: Mutex<Vec<BufferId>>,
        wait_idle_calls: AtomicU64,
        fail_wait_idle: AtomicBool,
        fail_wait_fence: AtomicBool,
        stuck_fence: AtomicBool,
        transient_timeouts_remaining: AtomicU32,
        last_submit_signals: Mutex<Vec<(FenceId, u64)>>,
    }

    impl ControlledTimelineHost {
        fn new() -> Self {
            Self {
                inner: gantry_host_api::mock::MockHost::new(),
                fence_values: Mutex::new(HashMap::new()),
                create_fence_calls: AtomicU64::new(0),
                destroy_fence_calls: AtomicU64::new(0),
                destroyed_fences: Mutex::new(Vec::new()),
                destroyed_buffers: Mutex::new(Vec::new()),
                wait_idle_calls: AtomicU64::new(0),
                fail_wait_idle: AtomicBool::new(false),
                fail_wait_fence: AtomicBool::new(false),
                stuck_fence: AtomicBool::new(false),
                transient_timeouts_remaining: AtomicU32::new(0),
                last_submit_signals: Mutex::new(Vec::new()),
            }
        }

        fn advance_all_fences_to(&self, value: u64) {
            let mut map = self.fence_values.lock().unwrap();
            for v in map.values_mut() {
                if *v < value {
                    *v = value;
                }
            }
        }

        fn set_fence_value(&self, id: FenceId, value: u64) {
            self.fence_values.lock().unwrap().insert(id, value);
        }

        fn last_signal(&self) -> Option<(FenceId, u64)> {
            self.last_submit_signals.lock().unwrap().last().copied()
        }
    }

    impl HostGpu for ControlledTimelineHost {
        fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &gantry_host_api::device::Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, id: BufferId) {
            self.destroyed_buffers.lock().unwrap().push(id);
            self.inner.destroy_buffer(id);
        }
        fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(id)
        }
        fn buffer_address(&self, id: BufferId) -> GpuResult<gantry_host_api::resource::GpuAddress> {
            self.inner.buffer_address(id)
        }
        fn map_buffer(
            &self,
            id: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
            self.inner.map_buffer(id, offset, size)
        }
        fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(
            &self,
            desc: &gantry_host_api::resource::TextureDesc,
        ) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, id: TextureId) {
            self.inner.destroy_texture(id);
        }
        fn texture_desc(&self, id: TextureId) -> GpuResult<gantry_host_api::resource::TextureDesc> {
            self.inner.texture_desc(id)
        }
        fn create_texture_view(
            &self,
            desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> GpuResult<gantry_host_api::TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, id: gantry_host_api::TextureViewId) {
            self.inner.destroy_texture_view(id);
        }
        fn create_descriptor_heap(
            &self,
            desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
        ) -> GpuResult<gantry_host_api::DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, id: gantry_host_api::DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(id);
        }
        fn write_descriptors(
            &self,
            heap: gantry_host_api::DescriptorHeapId,
            first: u32,
            descriptors: &[gantry_host_api::descriptor::Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
        ) -> GpuResult<gantry_host_api::RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
            self.inner.destroy_root_signature(id);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
        ) -> GpuResult<gantry_host_api::GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, id: gantry_host_api::GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(id);
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> GpuResult<gantry_host_api::ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, id: gantry_host_api::ComputePipelineId) {
            self.inner.destroy_compute_pipeline(id);
        }
        fn create_command_list(
            &self,
            kind: gantry_host_api::command::CommandListKind,
        ) -> GpuResult<CommandListId> {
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
        fn barriers(
            &self,
            list: CommandListId,
            barriers: &[gantry_host_api::command::Barrier],
        ) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::BufferCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::TextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: gantry_host_api::TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: gantry_host_api::TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &gantry_host_api::command::RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(
            &self,
            list: CommandListId,
            vps: &[gantry_host_api::command::Viewport],
        ) -> GpuResult<()> {
            self.inner.set_viewports(list, vps)
        }
        fn set_scissors(
            &self,
            list: CommandListId,
            scs: &[gantry_host_api::command::ScissorRect],
        ) -> GpuResult<()> {
            self.inner.set_scissors(list, scs)
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            p: gantry_host_api::GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, p)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            p: gantry_host_api::ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(list, p)
        }
        fn set_root_constants(
            &self,
            list: CommandListId,
            constants: gantry_host_api::command::RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: CommandListId,
            descriptor: gantry_host_api::command::RootDescriptor,
        ) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: gantry_host_api::command::DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first: u32,
            views: &[gantry_host_api::command::VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first, views)
        }
        fn set_index_buffer(
            &self,
            list: CommandListId,
            view: gantry_host_api::command::IndexBufferView,
        ) -> GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(
            &self,
            list: CommandListId,
            args: gantry_host_api::command::DrawArgs,
        ) -> GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(
            &self,
            list: CommandListId,
            args: gantry_host_api::command::DrawIndexedArgs,
        ) -> GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(
            &self,
            list: CommandListId,
            args: gantry_host_api::command::DispatchArgs,
        ) -> GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
            self.create_fence_calls.fetch_add(1, Ordering::Relaxed);
            let id = self.inner.create_fence(initial)?;
            self.fence_values.lock().unwrap().insert(id, initial);
            Ok(id)
        }
        fn destroy_fence(&self, id: FenceId) {
            self.destroy_fence_calls.fetch_add(1, Ordering::Relaxed);
            self.destroyed_fences.lock().unwrap().push(id);
            self.fence_values.lock().unwrap().remove(&id);
            self.inner.destroy_fence(id);
        }
        fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
            if self.fail_wait_fence.load(Ordering::Acquire) {
                return Err(GpuError::DeviceLost);
            }
            Ok(*self.fence_values.lock().unwrap().get(&id).unwrap_or(&0))
        }
        fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            if self.fail_wait_fence.load(Ordering::Acquire) {
                return Err(GpuError::DeviceLost);
            }
            let mut prev_timeouts = self.transient_timeouts_remaining.load(Ordering::Acquire);
            while prev_timeouts > 0 {
                match self.transient_timeouts_remaining.compare_exchange_weak(
                    prev_timeouts,
                    prev_timeouts - 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        if let Some(ns) = timeout_ns {
                            std::thread::sleep(Duration::from_nanos(ns));
                        }
                        return Err(GpuError::Timeout);
                    }
                    Err(next) => prev_timeouts = next,
                }
            }
            let cur = *self.fence_values.lock().unwrap().get(&id).unwrap_or(&0);
            if cur >= value {
                return Ok(());
            }
            if self.stuck_fence.load(Ordering::Acquire) || timeout_ns.is_some() {
                if let Some(ns) = timeout_ns {
                    std::thread::sleep(Duration::from_nanos(ns));
                }
                return Err(GpuError::Timeout);
            }
            Err(GpuError::Timeout)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            if let Some(sig) = desc.signal {
                self.last_submit_signals
                    .lock()
                    .unwrap()
                    .push((sig.fence, sig.value));
            }
            self.inner.submit(desc)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
            if self.fail_wait_idle.load(Ordering::Acquire) {
                return Err(GpuError::DeviceLost);
            }
            Ok(())
        }
        fn create_swapchain(
            &self,
            desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> GpuResult<gantry_host_api::SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, id: gantry_host_api::SwapchainId) {
            self.inner.destroy_swapchain(id);
        }
        fn swapchain_info(
            &self,
            id: gantry_host_api::SwapchainId,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.swapchain_info(id)
        }
        fn resize_swapchain(
            &self,
            id: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.resize_swapchain(id, width, height)
        }
        fn acquire_next_image(
            &self,
            id: gantry_host_api::SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            self.inner.acquire_next_image(id, timeout_ns)
        }
        fn present(
            &self,
            id: gantry_host_api::SwapchainId,
            image: gantry_host_api::swapchain::AcquiredImage,
        ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
            self.inner.present(id, image)
        }
    }

    let make_buf = |h: &Arc<dyn HostGpu>| {
        h.create_buffer(
            &BufferDesc::new(
                16,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .unwrap()
    };
    let make_cl = |h: &Arc<dyn HostGpu>| {
        new_command_list(
            Arc::clone(h),
            Arc::new(DescriptorRegistry::new()),
            Arc::new(BufferAddressRegistry::default()),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .unwrap()
    };

    // 1. Single submit + Reset while in flight -> 0 wait_idle, kept alive until ticket
    // completes, destroyed on subsequent plain submit.
    {
        let h_impl = Arc::new(ControlledTimelineHost::new());
        let host: Arc<dyn HostGpu> = h_impl.clone();
        let queue = new_command_queue_for_origin(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Windows,
        );
        let cl = make_cl(&host);
        let plain_cl = make_cl(&host);
        let buf = make_buf(&host);
        cl.state.push_scratch_buffer_for_test(buf);
        assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
        let lists = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        assert_eq!(h_impl.create_fence_calls.load(Ordering::Relaxed), 1);
        assert_eq!(h_impl.last_signal().unwrap().1, 1);

        // Reset while fence is still 0: zero wait_idle, buffer stays alive.
        assert_eq!(
            unsafe {
                ((*cl.vtbl).reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut())
            },
            S_OK
        );
        assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 0);
        assert!(h_impl.destroyed_buffers.lock().unwrap().is_empty());

        // Advance fence to 1 and submit a plain command list -> reaps buf non-blockingly.
        h_impl.advance_all_fences_to(1);
        assert_eq!(
            unsafe { ((*plain_cl.vtbl).close)(plain_cl.as_void_ptr()) },
            S_OK
        );
        let plain_lists = [plain_cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, plain_lists.as_ptr()) };
        assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 0);
        assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);

        drop(cl);
        drop(plain_cl);
        drop(queue);
        assert_eq!(h_impl.destroy_fence_calls.load(Ordering::Relaxed), 1);
    }

    // 2. Resubmission advances ticket to latest submission (kept alive past ticket 1,
    // destroyed only once ticket 2 completes).
    {
        let h_impl = Arc::new(ControlledTimelineHost::new());
        let host: Arc<dyn HostGpu> = h_impl.clone();
        let queue = new_command_queue_for_origin(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Windows,
        );
        let cl = make_cl(&host);
        let plain_cl = make_cl(&host);
        let buf = make_buf(&host);
        cl.state.push_scratch_buffer_for_test(buf);
        assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
        let lists = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        assert_eq!(h_impl.create_fence_calls.load(Ordering::Relaxed), 1);
        assert_eq!(h_impl.last_signal().unwrap().1, 2);

        assert_eq!(
            unsafe {
                ((*cl.vtbl).reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut())
            },
            S_OK
        );
        assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 0);

        h_impl.advance_all_fences_to(1);
        assert_eq!(
            unsafe { ((*plain_cl.vtbl).close)(plain_cl.as_void_ptr()) },
            S_OK
        );
        let plain_lists = [plain_cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, plain_lists.as_ptr()) };
        assert!(
            h_impl.destroyed_buffers.lock().unwrap().is_empty(),
            "buffer must remain alive until latest ticket (2) completes"
        );

        h_impl.advance_all_fences_to(2);
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, plain_lists.as_ptr()) };
        assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);
        drop(cl);
        drop(plain_cl);
        drop(queue);
    }

    // 3. Queue drop before command list drop: late Reset/Drop destroys buffer without
    // touching the already-destroyed fence.
    {
        let h_impl = Arc::new(ControlledTimelineHost::new());
        let host: Arc<dyn HostGpu> = h_impl.clone();
        let queue = new_command_queue_for_origin(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Windows,
        );
        let cl = make_cl(&host);
        let buf = make_buf(&host);
        cl.state.push_scratch_buffer_for_test(buf);
        assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
        let lists = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        h_impl.advance_all_fences_to(1);
        drop(queue);
        assert_eq!(h_impl.destroy_fence_calls.load(Ordering::Relaxed), 1);
        assert!(h_impl.destroyed_buffers.lock().unwrap().is_empty());

        drop(cl);
        assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 0);
        assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);
        assert_eq!(h_impl.destroy_fence_calls.load(Ordering::Relaxed), 1);
    }

    // 4. Multi-queue resubmission waits on earlier queue fence (0 wait_idle) and retires on
    // the last queue's reaper.
    {
        let h_impl = Arc::new(ControlledTimelineHost::new());
        let host: Arc<dyn HostGpu> = h_impl.clone();
        let q1 = new_command_queue_for_origin(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Windows,
        );
        let q2 = new_command_queue_for_origin(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Windows,
        );
        let cl = make_cl(&host);
        let buf = make_buf(&host);
        cl.state.push_scratch_buffer_for_test(buf);
        assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
        let lists = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(q1.as_void_ptr(), 1, lists.as_ptr()) };
        let (f1, t1) = h_impl.last_signal().unwrap();
        unsafe { queue_execute_command_lists(q2.as_void_ptr(), 1, lists.as_ptr()) };
        let (f2, t2) = h_impl.last_signal().unwrap();
        assert_ne!(f1, f2);
        h_impl.set_fence_value(f1, t1);
        assert_eq!(
            unsafe {
                ((*cl.vtbl).reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut())
            },
            S_OK
        );
        assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 0);
        assert!(h_impl.destroyed_buffers.lock().unwrap().is_empty());
        h_impl.set_fence_value(f2, t2);
        drop(cl);
        drop(q2);
        assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);
        drop(q1);
    }

    // 5. CommandQueueState::drop drains and destroys retired buffers on clean completion,
    // and leaves both fence and buffers alive on DeviceLost or stuck fence.
    {
        let h_impl = Arc::new(ControlledTimelineHost::new());
        let host: Arc<dyn HostGpu> = h_impl.clone();
        let queue = new_command_queue_for_origin(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Windows,
        );
        let cl = make_cl(&host);
        let buf = make_buf(&host);
        cl.state.push_scratch_buffer_for_test(buf);
        assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
        let lists = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        drop(cl);
        assert!(h_impl.destroyed_buffers.lock().unwrap().is_empty());
        h_impl.advance_all_fences_to(1);
        drop(queue);
        assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);
        assert_eq!(h_impl.destroy_fence_calls.load(Ordering::Relaxed), 1);
    }
    {
        // Transient slowness (>1 single 50ms poll) retries on Timeout and still drains cleanly.
        let h_impl = Arc::new(ControlledTimelineHost::new());
        h_impl
            .transient_timeouts_remaining
            .store(3, Ordering::Release);
        let host: Arc<dyn HostGpu> = h_impl.clone();
        let queue = new_command_queue_for_origin(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Windows,
        );
        let cl = make_cl(&host);
        let buf = make_buf(&host);
        cl.state.push_scratch_buffer_for_test(buf);
        assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
        let lists = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        drop(cl);
        h_impl.advance_all_fences_to(1);
        drop(queue);
        assert_eq!(
            h_impl.transient_timeouts_remaining.load(Ordering::Acquire),
            0
        );
        assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);
        assert_eq!(h_impl.destroy_fence_calls.load(Ordering::Relaxed), 1);
    }
    {
        let h_impl = Arc::new(ControlledTimelineHost::new());
        h_impl.stuck_fence.store(true, Ordering::Release);
        let host: Arc<dyn HostGpu> = h_impl.clone();
        let queue = new_command_queue_for_origin(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Windows,
        );
        let cl = make_cl(&host);
        let buf = make_buf(&host);
        cl.state.push_scratch_buffer_for_test(buf);
        assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
        let lists = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        drop(cl);
        let t0 = Instant::now();
        drop(queue);
        assert!(t0.elapsed() >= COMPLETION_DROP_TIMEOUT - Duration::from_millis(200));
        assert!(t0.elapsed() < COMPLETION_DROP_TIMEOUT + Duration::from_secs(2));
        assert!(h_impl.destroyed_buffers.lock().unwrap().is_empty());
        assert_eq!(h_impl.destroy_fence_calls.load(Ordering::Relaxed), 0);
    }
    {
        let h_impl = Arc::new(ControlledTimelineHost::new());
        let host: Arc<dyn HostGpu> = h_impl.clone();
        let queue = new_command_queue_for_origin(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Windows,
        );
        let cl = make_cl(&host);
        let buf = make_buf(&host);
        cl.state.push_scratch_buffer_for_test(buf);
        assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
        let lists = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        drop(cl);
        h_impl.fail_wait_fence.store(true, Ordering::Release);
        drop(queue);
        assert!(h_impl.destroyed_buffers.lock().unwrap().is_empty());
        assert_eq!(h_impl.destroy_fence_calls.load(Ordering::Relaxed), 0);
    }

    // 6. Never-submitted Drop destroys immediately with 0 wait_idle; raw-submit fallback
    // calls wait_idle and leaves buffers alive if wait_idle fails.
    {
        let h_impl = Arc::new(ControlledTimelineHost::new());
        let host: Arc<dyn HostGpu> = h_impl.clone();
        let cl = make_cl(&host);
        let buf = make_buf(&host);
        cl.state.push_scratch_buffer_for_test(buf);
        assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
        drop(cl);
        assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 0);
        assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);

        let cl2 = make_cl(&host);
        let buf2 = make_buf(&host);
        cl2.state.push_scratch_buffer_for_test(buf2);
        cl2.state.mark_submitted();
        h_impl.fail_wait_idle.store(true, Ordering::Release);
        assert_eq!(
            unsafe {
                ((*cl2.vtbl).reset)(
                    cl2.as_void_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            },
            E_FAIL
        );
        assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 1);
        assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);
        drop(cl2);
        assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 2);
        assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);
    }

    // 7. B4G4R4A4 readback staging buffer is repacked before destruction when reaped.
    {
        use crate::resource::new_resource;
        use crate::types::{D3D12_HEAP_PROPERTIES, D3D12_RESOURCE_DESC};

        let h_impl = Arc::new(ControlledTimelineHost::new());
        let host: Arc<dyn HostGpu> = h_impl.clone();
        let tracker = Arc::new(UploadTracker::default());
        let queue = new_command_queue_for_origin(
            Arc::clone(&host),
            Arc::clone(&tracker),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Windows,
        );
        let cl = make_cl(&host);
        let staging = make_buf(&host);
        let dst = make_buf(&host);
        let dst_res = new_resource(
            Arc::clone(&host),
            ResourceHandle::Buffer(dst),
            D3D12_RESOURCE_DESC {
                width: 16,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                ..D3D12_RESOURCE_DESC::default()
            },
            D3D12_HEAP_PROPERTIES::default(),
            0,
            MemoryClass::Readback,
            0,
            &tracker,
        );
        {
            let mut m = host.map_buffer(staging, 0, 8).unwrap();
            // Two BGRA8 texels: opaque red and opaque blue.
            m.write(0, &[0x00, 0x00, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0xFF])
                .unwrap();
            host.unmap_buffer(m);
        }
        cl.state.push_scratch_buffer_for_test(staging);
        cl.state.push_b4g4r4a4_readback_for_test(
            staging,
            Arc::clone(&dst_res.state.inner),
            dst,
            2,
            1,
        );
        assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
        let lists = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        drop(cl);
        assert!(h_impl.destroyed_buffers.lock().unwrap().is_empty());

        h_impl.advance_all_fences_to(1);
        drop(queue);
        assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![staging]);
        let mut out = [0u8; 4];
        let mut m = host.map_buffer(dst, 0, 4).unwrap();
        m.read(0, &mut out).unwrap();
        host.unmap_buffer(m);
        assert_eq!(out, [0x00, 0xFF, 0x0F, 0xF0]);
        drop(dst_res);
    }
}

#[test]
fn xbox_queue_slot31_abi_validation_coalescing_and_origin_gating() {
    use super::{
        D3D12XboxPageMappingRange, D3D12XboxPageMappingRegion, XBOX_PAGE_MAPPING_OP_MAP,
        XBOX_PAGE_MAPPING_OP_SKIP, XBOX_PAGE_MAPPING_OP_UNMAP, XBOX_QUEUE_PAGE_SIZE,
        XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX, XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_SLOT,
        discovery_vtbl, discovery_vtbl_xbox, new_command_queue_for_origin,
    };
    use crate::com::{E_FAIL, E_INVALIDARG, E_NOTIMPL, S_OK};
    use crate::device::DeviceOrigin;
    use crate::exports::{XboxPageMappingOp, XboxVirtualMemoryMapper};
    use crate::resource::UploadTracker;
    use gantry_host_api::mock::MockHost;
    use std::mem::{align_of, offset_of, size_of};
    use std::sync::{Arc, Mutex};

    struct RecordingMapper {
        calls: Mutex<Vec<Vec<XboxPageMappingOp>>>,
        return_ok: bool,
    }

    impl XboxVirtualMemoryMapper for RecordingMapper {
        fn apply_page_mappings(&self, ops: &[XboxPageMappingOp]) -> bool {
            self.calls.lock().unwrap().push(ops.to_vec());
            self.return_ok
        }
    }

    // ABI layout and vtable offset assertions.
    assert_eq!(size_of::<D3D12XboxPageMappingRange>(), 12);
    assert_eq!(align_of::<D3D12XboxPageMappingRange>(), 4);
    assert_eq!(size_of::<D3D12XboxPageMappingRegion>(), 24);
    assert_eq!(align_of::<D3D12XboxPageMappingRegion>(), 8);
    assert_eq!(XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_SLOT, 31);
    assert_eq!(XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX, 12);
    assert_eq!(
        offset_of!(super::ID3D12CommandQueueVtbl, xbox_discovery)
            + XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX
                * size_of::<super::XboxQueueDiscoverySlot>(),
        0xF8
    );

    let win_vtbl = discovery_vtbl();
    let xbox_vtbl = discovery_vtbl_xbox();
    assert_ne!(
        win_vtbl.slot_addr(XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX),
        xbox_vtbl.slot_addr(XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX)
    );

    let host: Arc<dyn gantry_host_api::HostGpu> = Arc::new(MockHost::new());
    let tracker = Arc::new(UploadTracker::default());
    let win_q = new_command_queue_for_origin(
        Arc::clone(&host),
        Arc::clone(&tracker),
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Windows,
    );
    let xbox_q = new_command_queue_for_origin(
        Arc::clone(&host),
        Arc::clone(&tracker),
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Xbox,
    );

    let ok_mapper = Arc::new(RecordingMapper {
        calls: Mutex::new(Vec::new()),
        return_ok: true,
    });
    win_q.set_xbox_vm_mapper(Some(
        Arc::clone(&ok_mapper) as Arc<dyn XboxVirtualMemoryMapper>
    ));
    // Windows-origin slot 31 returns E_NOTIMPL and never calls mapper.
    assert_eq!(
        unsafe {
            let slot = (*win_q.vtbl).xbox_discovery.slots
                [XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX];
            (slot.update_page_mappings_x)(
                win_q.as_void_ptr(),
                0,
                std::ptr::null(),
                0x1000_0000,
                8,
                0xDEAD_BEEF,
            )
        },
        E_NOTIMPL
    );
    assert!(ok_mapper.calls.lock().unwrap().is_empty());

    // Invoke Xbox slot 31 through the actual vtable with 6 Win64 args (args 5 & 6 spill to stack).
    let slot31 = unsafe {
        (*xbox_q.vtbl).xbox_discovery.slots[XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX]
            .update_page_mappings_x
    };

    // Inactive queue rejected.
    assert_eq!(
        unsafe { slot31(std::ptr::null_mut(), 0, std::ptr::null(), 0, 0, 0) },
        E_INVALIDARG
    );

    // num_regions == 0 succeeds even without a mapper.
    assert_eq!(
        unsafe { slot31(xbox_q.as_void_ptr(), 0, std::ptr::null(), 0, 0, 0x1234) },
        S_OK
    );

    // Skip-only batch succeeds even without a mapper.
    let skip_ranges = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_SKIP,
        phys_page_index: 99,
        num_pages: 4,
    }];
    let skip_region = [D3D12XboxPageMappingRegion {
        va: 0x2000_0000,
        num_ranges: skip_ranges.len() as u32,
        _pad: 0,
        p_ranges: skip_ranges.as_ptr(),
    }];
    assert_eq!(
        unsafe { slot31(xbox_q.as_void_ptr(), 1, skip_region.as_ptr(), 0, 0, 0) },
        S_OK
    );

    // Non-empty map batch with no mapper returns E_NOTIMPL.
    let map_ranges = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_MAP,
        phys_page_index: 0,
        num_pages: 1,
    }];
    let map_region = [D3D12XboxPageMappingRegion {
        va: 0x2000_0000,
        num_ranges: 1,
        _pad: 0,
        p_ranges: map_ranges.as_ptr(),
    }];
    assert_eq!(
        unsafe {
            slot31(
                xbox_q.as_void_ptr(),
                1,
                map_region.as_ptr(),
                0x3000_0000,
                4,
                0,
            )
        },
        E_NOTIMPL
    );

    // Attach recording mapper.
    xbox_q.set_xbox_vm_mapper(Some(
        Arc::clone(&ok_mapper) as Arc<dyn XboxVirtualMemoryMapper>
    ));

    // Null p_regions with num_regions > 0 -> E_INVALIDARG.
    assert_eq!(
        unsafe { slot31(xbox_q.as_void_ptr(), 1, std::ptr::null(), 0x3000_0000, 4, 0) },
        E_INVALIDARG
    );
    // Misaligned p_regions -> E_INVALIDARG.
    let unaligned_region = (map_region.as_ptr() as usize + 1) as *const D3D12XboxPageMappingRegion;
    assert_eq!(
        unsafe { slot31(xbox_q.as_void_ptr(), 1, unaligned_region, 0x3000_0000, 4, 0) },
        E_INVALIDARG
    );
    // Misaligned destination VA -> E_INVALIDARG.
    let bad_va = [D3D12XboxPageMappingRegion {
        va: 0x2000_1000,
        num_ranges: 1,
        _pad: 0,
        p_ranges: map_ranges.as_ptr(),
    }];
    assert_eq!(
        unsafe { slot31(xbox_q.as_void_ptr(), 1, bad_va.as_ptr(), 0x3000_0000, 4, 0) },
        E_INVALIDARG
    );
    // OOB phys_page_index + num_pages > backing_page_count (proves stack arg 5 arrived).
    let oob_ranges = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_MAP,
        phys_page_index: 3,
        num_pages: 2,
    }];
    let oob_region = [D3D12XboxPageMappingRegion {
        va: 0x2000_0000,
        num_ranges: 1,
        _pad: 0,
        p_ranges: oob_ranges.as_ptr(),
    }];
    assert_eq!(
        unsafe {
            slot31(
                xbox_q.as_void_ptr(),
                1,
                oob_region.as_ptr(),
                0x3000_0000,
                4,
                0,
            )
        },
        E_INVALIDARG
    );
    // Overflowing phys_page_index + num_pages -> E_INVALIDARG.
    let ovf_ranges = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_MAP,
        phys_page_index: u32::MAX,
        num_pages: 1,
    }];
    let ovf_region = [D3D12XboxPageMappingRegion {
        va: 0x2000_0000,
        num_ranges: 1,
        _pad: 0,
        p_ranges: ovf_ranges.as_ptr(),
    }];
    assert_eq!(
        unsafe {
            slot31(
                xbox_q.as_void_ptr(),
                1,
                ovf_region.as_ptr(),
                0x3000_0000,
                u32::MAX,
                0,
            )
        },
        E_INVALIDARG
    );
    // Unknown op in trailing region rejects whole batch without invoking mapper.
    let bad_op_ranges = [D3D12XboxPageMappingRange {
        op: 99,
        phys_page_index: 0,
        num_pages: 1,
    }];
    let mixed_regions = [
        D3D12XboxPageMappingRegion {
            va: 0x2000_0000,
            num_ranges: 1,
            _pad: 0,
            p_ranges: map_ranges.as_ptr(),
        },
        D3D12XboxPageMappingRegion {
            va: 0x2010_0000,
            num_ranges: 1,
            _pad: 0,
            p_ranges: bad_op_ranges.as_ptr(),
        },
    ];
    assert_eq!(
        unsafe {
            slot31(
                xbox_q.as_void_ptr(),
                2,
                mixed_regions.as_ptr(),
                0x3000_0000,
                8,
                0,
            )
        },
        E_INVALIDARG
    );
    assert!(ok_mapper.calls.lock().unwrap().is_empty());

    // Valid batch with coalescing, op=0 cursor skip, and non-zero reserved flags.
    let batch_ranges = [
        D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_MAP,
            phys_page_index: 0,
            num_pages: 2,
        },
        D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_MAP,
            phys_page_index: 2,
            num_pages: 1,
        },
        D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_SKIP,
            phys_page_index: 0,
            num_pages: 1,
        },
        D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_UNMAP,
            phys_page_index: 7,
            num_pages: 1,
        },
        D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_UNMAP,
            phys_page_index: 0,
            num_pages: 1,
        },
    ];
    let batch_region = [D3D12XboxPageMappingRegion {
        va: 0x2000_0000,
        num_ranges: batch_ranges.len() as u32,
        _pad: 0,
        p_ranges: batch_ranges.as_ptr(),
    }];
    assert_eq!(
        unsafe {
            slot31(
                xbox_q.as_void_ptr(),
                1,
                batch_region.as_ptr(),
                0x3000_0000,
                4,
                0xCAFE_BABE,
            )
        },
        S_OK
    );
    let recorded = ok_mapper.calls.lock().unwrap();
    assert_eq!(recorded.len(), 1);
    assert_eq!(
        recorded[0],
        vec![
            XboxPageMappingOp::Map {
                dest_va: 0x2000_0000,
                backing_va: 0x3000_0000,
                byte_len: 3 * XBOX_QUEUE_PAGE_SIZE,
            },
            XboxPageMappingOp::Unmap {
                dest_va: 0x2000_0000 + 4 * XBOX_QUEUE_PAGE_SIZE,
                byte_len: 2 * XBOX_QUEUE_PAGE_SIZE,
            },
        ]
    );
    drop(recorded);

    // Mapper failure returns E_FAIL.
    let fail_mapper = Arc::new(RecordingMapper {
        calls: Mutex::new(Vec::new()),
        return_ok: false,
    });
    xbox_q.set_xbox_vm_mapper(Some(
        Arc::clone(&fail_mapper) as Arc<dyn XboxVirtualMemoryMapper>
    ));
    assert_eq!(
        unsafe {
            slot31(
                xbox_q.as_void_ptr(),
                1,
                map_region.as_ptr(),
                0x3000_0000,
                4,
                0,
            )
        },
        E_FAIL
    );
    assert_eq!(
        fail_mapper.calls.lock().unwrap().len(),
        1,
        "non-pin Failed outcome must fail closed on attempt 0 without retrying"
    );
}

#[test]
fn xbox_queue_slot31_overlapping_pin_retries_transient_and_fails_closed_on_permanent() {
    use super::{
        D3D12XboxPageMappingRange, D3D12XboxPageMappingRegion, XBOX_PAGE_MAPPING_OP_UNMAP,
        XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX, new_command_queue_for_origin,
    };
    use crate::com::{E_FAIL, S_OK};
    use crate::device::DeviceOrigin;
    use crate::exports::{XboxPageMappingOp, XboxPageMappingOutcome, XboxVirtualMemoryMapper};
    use crate::resource::UploadTracker;
    use gantry_host_api::mock::MockHost;
    use std::sync::{Arc, Mutex};

    struct PinSequenceMapper {
        pin_rejections_before_ok: Option<usize>,
        attempts: Mutex<Vec<bool>>,
    }

    impl XboxVirtualMemoryMapper for PinSequenceMapper {
        fn apply_page_mappings(&self, _ops: &[XboxPageMappingOp]) -> bool {
            false
        }

        fn apply_page_mappings_attempt(
            &self,
            _ops: &[XboxPageMappingOp],
            is_final_attempt: bool,
        ) -> XboxPageMappingOutcome {
            let mut attempts = self.attempts.lock().unwrap();
            let idx = attempts.len();
            attempts.push(is_final_attempt);
            match self.pin_rejections_before_ok {
                Some(n) if idx >= n => XboxPageMappingOutcome::Applied,
                _ => XboxPageMappingOutcome::OverlappingPin,
            }
        }
    }

    let host: Arc<dyn gantry_host_api::HostGpu> = Arc::new(MockHost::new());
    let tracker = Arc::new(UploadTracker::default());
    let xbox_q = new_command_queue_for_origin(
        host,
        tracker,
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Xbox,
    );
    let slot31 = unsafe {
        (*xbox_q.vtbl).xbox_discovery.slots[XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX]
            .update_page_mappings_x
    };
    let unmap_ranges = [D3D12XboxPageMappingRange {
        op: XBOX_PAGE_MAPPING_OP_UNMAP,
        phys_page_index: 0,
        num_pages: 1,
    }];
    let unmap_region = [D3D12XboxPageMappingRegion {
        va: 0x2000_0000,
        num_ranges: 1,
        _pad: 0,
        p_ranges: unmap_ranges.as_ptr(),
    }];

    // 1. Transient overlapping_pin clears after 3 rejections -> retries and succeeds with S_OK.
    let transient = Arc::new(PinSequenceMapper {
        pin_rejections_before_ok: Some(3),
        attempts: Mutex::new(Vec::new()),
    });
    xbox_q.set_xbox_vm_mapper(Some(
        Arc::clone(&transient) as Arc<dyn XboxVirtualMemoryMapper>
    ));
    assert_eq!(
        unsafe { slot31(xbox_q.as_void_ptr(), 1, unmap_region.as_ptr(), 0, 0, 0) },
        S_OK
    );
    assert_eq!(
        transient.attempts.lock().unwrap().as_slice(),
        &[false, false, false, false]
    );

    // 2. Permanent overlapping_pin exhausts bounded retries, marks only the final attempt, and
    //    fails closed with E_FAIL.
    let permanent = Arc::new(PinSequenceMapper {
        pin_rejections_before_ok: None,
        attempts: Mutex::new(Vec::new()),
    });
    xbox_q.set_xbox_vm_mapper(Some(
        Arc::clone(&permanent) as Arc<dyn XboxVirtualMemoryMapper>
    ));
    assert_eq!(
        unsafe { slot31(xbox_q.as_void_ptr(), 1, unmap_region.as_ptr(), 0, 0, 0) },
        E_FAIL
    );
    let attempts = permanent.attempts.lock().unwrap();
    assert!(
        attempts.len() > 1 && attempts.len() <= 100,
        "expected bounded retries, got {}",
        attempts.len()
    );
    assert_eq!(attempts.last().copied(), Some(true));
    assert!(attempts[..attempts.len() - 1].iter().all(|&f| !f));
}

#[test]
fn execute_command_lists_runs_deferred_xbox_copymem_overlap_resubmit_and_fail_closed() {
    use crate::cmdlist::{BufferAddressRegistry, UmaAutoImporter, new_xbox_command_list_with_uma};
    use crate::com::S_OK;
    use crate::exports::{
        GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, VirtualAllocationQueryCallback,
    };
    use crate::heap::DescriptorRegistry;
    use crate::queue::queue_execute_command_lists;
    use crate::resource::UploadTracker;
    use crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT;
    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;
    use std::collections::HashMap;
    use std::sync::{Arc, RwLock};

    struct DummyPin;
    impl GuestMemoryPin for DummyPin {}

    struct CommittedRegionPinner {
        base: usize,
        len: usize,
        writable: bool,
    }
    impl GuestMemoryPinner for CommittedRegionPinner {
        fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            let end = addr.checked_add(size)?;
            if addr >= self.base && end <= self.base + self.len {
                Some(Box::new(DummyPin))
            } else {
                None
            }
        }
        fn pin_writable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            let end = addr.checked_add(size)?;
            if self.writable && addr >= self.base && end <= self.base + self.len {
                Some(Box::new(DummyPin))
            } else {
                None
            }
        }
    }

    let mut mem = vec![0u8; 4096];
    for (i, b) in mem[..64].iter_mut().enumerate() {
        *b = (i as u8).wrapping_add(1);
    }
    let base = mem.as_mut_ptr() as usize;
    let mem_len = mem.len();
    let query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if addr >= base && addr < base + mem_len {
            Some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: mem_len,
                region_base: base,
                region_size: mem_len,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        } else {
            None
        }
    });
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(CommittedRegionPinner {
        base,
        len: mem_len,
        writable: true,
    });

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let descriptors = Arc::new(DescriptorRegistry::default());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let tracker = Arc::new(UploadTracker::default());
    let uma = Arc::new(UmaAutoImporter::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Some(Arc::clone(&query)),
        Some(Arc::clone(&pinner)),
        true,
    ));

    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(uma),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let queue = super::new_command_queue_for_origin_with_descriptors(
        Arc::clone(&host),
        tracker,
        descriptors,
        D3D12_COMMAND_QUEUE_DESC::default(),
        crate::device::DeviceOrigin::Xbox,
    );

    type CopyMemFn = unsafe extern "win64" fn(*mut c_void, u64, u64, u64, u32) -> i32;
    type BopWriteFn = unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32;
    let vtbl_words = unsafe { *(cl.as_void_ptr() as *const *const usize) };
    let copymem: CopyMemFn = unsafe { std::mem::transmute(*vtbl_words.add(62)) };
    let slot71: BopWriteFn = unsafe { std::mem::transmute(*vtbl_words.add(71)) };
    let sentinel_addr = base + 256;

    // Overlapping forward shift: [0..48] -> [16..64], plus an uncommitted copy that must fail
    // closed without faulting or mutating memory, followed by a BOP write sentinel proving
    // completion-worker execution order (UMA copy runs BEFORE BOP write).
    assert_eq!(
        unsafe { copymem(cl.as_void_ptr(), (base + 16) as u64, base as u64, 48, 0) },
        S_OK
    );
    assert_eq!(
        unsafe {
            copymem(
                cl.as_void_ptr(),
                (base + 128) as u64,
                0x7FFF_0000_1000,
                16,
                0,
            )
        },
        S_OK
    );
    assert_eq!(
        unsafe { slot71(cl.as_void_ptr(), sentinel_addr, 1, 0) },
        S_OK
    );
    assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);

    let wait_sentinel = |expected: u32| {
        for _ in 0..400 {
            // SAFETY: `sentinel_addr` is aligned, inside live `mem`, and written atomically by
            // `execute_bop_writes` on the completion worker.
            let val = unsafe {
                std::sync::atomic::AtomicU32::from_ptr(sentinel_addr as *mut u32)
                    .load(std::sync::atomic::Ordering::Acquire)
            };
            if val == expected {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        false
    };

    let list_ptrs = [cl.as_void_ptr()];
    unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, list_ptrs.as_ptr()) };
    assert!(wait_sentinel(1));
    let expected: Vec<u8> = (1u8..=48).collect();
    assert_eq!(&mem[16..64], expected.as_slice());
    assert!(mem[128..144].iter().all(|&b| b == 0));

    // Mutate [16..64] and reset sentinel to 0, then resubmit: deferred copy replays cleanly.
    unsafe {
        std::sync::atomic::AtomicU32::from_ptr(sentinel_addr as *mut u32)
            .store(0, std::sync::atomic::Ordering::Release);
    }
    mem[16..64].fill(0xEE);
    mem[..16].copy_from_slice(&[0x55; 16]);
    let mut expected_replay = vec![0x55u8; 16];
    expected_replay.extend_from_slice(&[0xEEu8; 32]);
    unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, list_ptrs.as_ptr()) };
    assert!(wait_sentinel(1));
    assert_eq!(&mem[16..64], expected_replay.as_slice());
}

#[test]
fn execute_command_lists_materializes_all_query_types_and_resubmits() {
    use crate::cmdlist::{BufferAddressRegistry, new_command_list};
    use crate::com::S_OK;
    use crate::heap::DescriptorRegistry;
    use crate::query_heap::{
        D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION,
        D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0,
        D3D12_QUERY_TYPE_TIMESTAMP, new_query_heap,
    };
    use crate::queue::queue_execute_command_lists;
    use crate::resource::{ResourceHandle, UploadTracker, new_resource};
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC, D3D12_QUERY_HEAP_TYPE_OCCLUSION,
        D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_HEAP_TYPE_SO_STATISTICS,
        D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_RESOURCE_DESC,
    };
    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
    use std::sync::Arc;

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            crate::device::d3d12_create_device(
                &host,
                0,
                &crate::com::IID_ID3D12DEVICE,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let dev =
        unsafe { crate::com::ComPtr::from_raw_owned(dev_ptr as *mut crate::device::ID3D12Device) };

    let occ_heap = new_query_heap(
        dev.clone(),
        D3D12_QUERY_HEAP_DESC {
            ty: D3D12_QUERY_HEAP_TYPE_OCCLUSION,
            count: 4,
            node_mask: 0,
        },
    );
    let ts_heap = new_query_heap(
        dev.clone(),
        D3D12_QUERY_HEAP_DESC {
            ty: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            count: 4,
            node_mask: 0,
        },
    );
    let ps_heap = new_query_heap(
        dev.clone(),
        D3D12_QUERY_HEAP_DESC {
            ty: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
            count: 2,
            node_mask: 0,
        },
    );
    let so_heap = new_query_heap(
        dev,
        D3D12_QUERY_HEAP_DESC {
            ty: D3D12_QUERY_HEAP_TYPE_SO_STATISTICS,
            count: 2,
            node_mask: 0,
        },
    );

    let buf_size = 256u64;
    let buf_id = host
        .create_buffer(
            &BufferDesc::new(
                buf_size,
                BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::default()
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .unwrap();
    // Pre-fill destination buffer with 0xAA to prove exact byte writes (no underwrite/overwrite).
    {
        let mut mapped = host.map_buffer(buf_id, 0, buf_size).unwrap();
        mapped.write(0, &vec![0xAAu8; buf_size as usize]).unwrap();
        host.unmap_buffer(mapped);
    }

    let tracker = Arc::new(UploadTracker::default());
    let dst_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(buf_id),
        D3D12_RESOURCE_DESC::buffer(buf_size, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Readback,
        0,
        &tracker,
    );
    let descriptors = Arc::new(DescriptorRegistry::default());
    let cl = new_command_list(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cmdlist");
    let queue = super::new_command_queue_for_origin_with_descriptors(
        Arc::clone(&host),
        tracker,
        descriptors,
        D3D12_COMMAND_QUEUE_DESC::default(),
        crate::device::DeviceOrigin::Windows,
    );

    // Layout inside dst_res:
    //   [0..8)    : OCCLUSION (1_000_000u64)
    //   [8..16)   : BINARY_OCCLUSION (1u64)
    //   [16..32)  : TIMESTAMP x 2 (strictly increasing u64 ticks)
    //   [32..120) : PIPELINE_STATISTICS (88 zeroed bytes)
    //   [120..136): SO_STATISTICS (16 zeroed bytes)
    //   [136..256): untouched sentinel 0xAA
    unsafe {
        ((*cl.vtbl).resolve_query_data)(
            cl.as_void_ptr(),
            occ_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_OCCLUSION,
            0,
            1,
            dst_res.as_void_ptr(),
            0,
        );
        ((*cl.vtbl).resolve_query_data)(
            cl.as_void_ptr(),
            occ_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            1,
            1,
            dst_res.as_void_ptr(),
            8,
        );
        ((*cl.vtbl).resolve_query_data)(
            cl.as_void_ptr(),
            ts_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_TIMESTAMP,
            0,
            2,
            dst_res.as_void_ptr(),
            16,
        );
        ((*cl.vtbl).resolve_query_data)(
            cl.as_void_ptr(),
            ps_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            0,
            1,
            dst_res.as_void_ptr(),
            32,
        );
        ((*cl.vtbl).resolve_query_data)(
            cl.as_void_ptr(),
            so_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0,
            0,
            1,
            dst_res.as_void_ptr(),
            120,
        );
        assert_eq!(((*cl.vtbl).close)(cl.as_void_ptr()), S_OK);
    }

    let read_buf = || {
        let mut out = vec![0u8; buf_size as usize];
        let mut mapped = host.map_buffer(buf_id, 0, buf_size).unwrap();
        mapped.read(0, &mut out).unwrap();
        host.unmap_buffer(mapped);
        out
    };

    let wait_cpu_work_idle = || {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let pending = {
                let guard = queue
                    .state
                    .timeline
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                guard.as_ref().and_then(|tl| tl.reaper.pending_cpu_work())
            };
            if pending == Some(0) {
                return true;
            }
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    };
    let list_ptrs = [cl.as_void_ptr()];
    unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, list_ptrs.as_ptr()) };
    // Wait for the background completion worker to finish `execute_query_resolves`
    // before mapping `buf_id` on the test thread; polling `host.map_buffer`
    // concurrently races with `write_readback_bytes` on `MockHost`'s single
    // active mapping slot and can also observe torn `t2`/`t3` writes.
    assert!(
        wait_cpu_work_idle(),
        "first query resolve submission did not finish in time"
    );
    let first = read_buf();
    assert_eq!(
        u64::from_le_bytes(first[0..8].try_into().unwrap()),
        1_000_000
    );
    assert_eq!(u64::from_le_bytes(first[8..16].try_into().unwrap()), 1);
    let t0 = u64::from_le_bytes(first[16..24].try_into().unwrap());
    let t1 = u64::from_le_bytes(first[24..32].try_into().unwrap());
    assert!(t0 >= 1);
    assert!(t1 > t0);
    assert!(first[32..120].iter().all(|&b| b == 0));
    assert!(first[120..136].iter().all(|&b| b == 0));
    assert!(first[136..256].iter().all(|&b| b == 0xAA));

    // Resubmitting advances timestamp ticks monotonically.
    unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, list_ptrs.as_ptr()) };
    assert!(
        wait_cpu_work_idle(),
        "second query resolve submission did not finish in time"
    );
    let second = read_buf();
    let t2 = u64::from_le_bytes(second[16..24].try_into().unwrap());
    let t3 = u64::from_le_bytes(second[24..32].try_into().unwrap());
    assert!(t2 > t1);
    assert!(t3 > t2);
}

#[test]
fn execute_query_resolves_mirrors_guest_va_when_host_map_fails() {
    use super::completion::{QueuedQueryResolve, execute_query_resolves};
    use crate::cmdlist::PendingQueryResolve;
    use crate::exports::{
        GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, VirtualAllocationQueryCallback,
    };
    use crate::query_heap::D3D12_QUERY_TYPE_OCCLUSION;
    use crate::resource::{ResourceHandle, UploadTracker, new_resource};
    use crate::types::{
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    };
    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
    use std::sync::Arc;

    struct DummyPin;
    impl GuestMemoryPin for DummyPin {}
    struct WritablePin {
        base: usize,
        len: usize,
    }
    impl GuestMemoryPinner for WritablePin {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            None
        }
        fn pin_writable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            let end = addr.checked_add(size)?;
            if addr >= self.base && end <= self.base + self.len {
                Some(Box::new(DummyPin))
            } else {
                None
            }
        }
    }

    let mut guest_mem = vec![0xAAu8; 64];
    let base = guest_mem.as_mut_ptr() as usize;
    let len = guest_mem.len();
    let query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if addr >= base && addr < base + len {
            Some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: len,
                region_base: base,
                region_size: len,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        } else {
            None
        }
    });
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(WritablePin { base, len });

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    // `MemoryClass::Device` buffer is unmappable on host (`map_buffer` fails), verifying that
    // `execute_query_resolves` still mirrors the resolved bytes to the verified Xbox guest VA.
    let buf_id = host
        .create_buffer(
            &BufferDesc::new(
                64,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::default()
                },
            )
            .in_memory(MemoryClass::Device),
        )
        .unwrap();
    let tracker = UploadTracker::default();
    let dst_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(buf_id),
        D3D12_RESOURCE_DESC::buffer(64, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        base as u64,
        &tracker,
    );
    execute_query_resolves(&[QueuedQueryResolve {
        resolve: PendingQueryResolve {
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            entry_size: 8,
            num_queries: 1,
            dst_res: Arc::clone(&dst_res.state.inner),
            dst_offset: 8,
            is_xbox: true,
        },
        query: Some(query),
        pinner: Some(pinner),
        shadow_arena: None,
    }]);
    assert!(guest_mem[0..8].iter().all(|&b| b == 0xAA));
    assert_eq!(
        u64::from_le_bytes(guest_mem[8..16].try_into().unwrap()),
        1_000_000
    );
    assert!(guest_mem[16..64].iter().all(|&b| b == 0xAA));
}

#[test]
fn chunked_execute_command_lists_chains_fences_handles_errors_and_drops_cleanly() {
    use super::chunks::{SUBMIT_CHUNK_MAX_SEGMENTS, SUBMIT_CHUNK_SIZE};
    use super::new_command_queue;
    use super::submit::queue_execute_command_lists;
    use crate::cmdlist::{BufferAddressRegistry, COMPUTE_SEGMENT_MAX_DISPATCHES, new_command_list};
    use crate::heap::DescriptorRegistry;
    use crate::pipeline::new_compute_pipeline;
    use crate::resource::UploadTracker;
    use crate::root_sig::{NyrsRootSignature, new_root_signature};
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    };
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
    use gantry_host_api::pipeline::{
        ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc, ShaderCode, ShaderDesc,
        ShaderStage,
    };
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, GpuAddress, MappedRange, TextureDesc, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuResult,
        GraphicsPipelineId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
    };
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct RecordedSubmit {
        lists: Vec<CommandListId>,
        wait: Option<(FenceId, u64)>,
        signal: Option<(FenceId, u64)>,
    }

    struct ChunkSubmitHost {
        inner: MockHost,
        submits: Mutex<Vec<RecordedSubmit>>,
        waits: Mutex<Vec<(FenceId, u64)>>,
        created_fences: Mutex<Vec<FenceId>>,
        destroyed_fences: Mutex<Vec<FenceId>>,
        destroyed_cmdlists: Mutex<Vec<CommandListId>>,
        fail_submit_at_call: Mutex<Option<usize>>,
        submit_call_counter: AtomicUsize,
        fail_wait_fence: AtomicBool,
    }

    impl ChunkSubmitHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                submits: Mutex::new(Vec::new()),
                waits: Mutex::new(Vec::new()),
                created_fences: Mutex::new(Vec::new()),
                destroyed_fences: Mutex::new(Vec::new()),
                destroyed_cmdlists: Mutex::new(Vec::new()),
                fail_submit_at_call: Mutex::new(None),
                submit_call_counter: AtomicUsize::new(0),
                fail_wait_fence: AtomicBool::new(false),
            }
        }

        fn take_submits(&self) -> Vec<RecordedSubmit> {
            std::mem::take(&mut *self.submits.lock().unwrap())
        }

        fn take_waits(&self) -> Vec<(FenceId, u64)> {
            std::mem::take(&mut *self.waits.lock().unwrap())
        }
    }

    impl HostGpu for ChunkSubmitHost {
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
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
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
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, root: RootSignatureId) {
            self.inner.destroy_root_signature(root);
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
            self.destroyed_cmdlists.lock().unwrap().push(list);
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
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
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
        fn set_root_constants(&self, list: CommandListId, rc: RootConstants<'_>) -> GpuResult<()> {
            self.inner.set_root_constants(list, rc)
        }
        fn set_root_descriptor(&self, list: CommandListId, rd: RootDescriptor) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, rd)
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
            first: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first, views)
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
        fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
            let id = self.inner.create_fence(initial)?;
            self.created_fences.lock().unwrap().push(id);
            Ok(id)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.destroyed_fences.lock().unwrap().push(fence);
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.waits.lock().unwrap().push((fence, value));
            if self.fail_wait_fence.load(Ordering::Acquire) {
                return Err(GpuError::DeviceLost);
            }
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            let call_idx = self.submit_call_counter.fetch_add(1, Ordering::AcqRel);
            self.submits.lock().unwrap().push(RecordedSubmit {
                lists: desc.command_lists.to_vec(),
                wait: desc.wait.map(|w| (w.fence, w.value)),
                signal: desc.signal.map(|s| (s.fence, s.value)),
            });
            if *self.fail_submit_at_call.lock().unwrap() == Some(call_idx) {
                return Err(GpuError::DeviceLost);
            }
            self.inner.submit(desc)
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
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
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

    let make_closed_cl = |host: &Arc<dyn HostGpu>| {
        let cl = new_command_list(
            Arc::clone(host),
            Arc::new(DescriptorRegistry::default()),
            Arc::new(BufferAddressRegistry::default()),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("cl");
        let vtbl = unsafe { &*cl.vtbl };
        assert_eq!(unsafe { (vtbl.close)(cl.as_void_ptr()) }, crate::com::S_OK);
        cl
    };

    // 1. Normal batch (`<= SUBMIT_CHUNK_MAX_SEGMENTS` = 64): single-submit fast path, zero chain
    //    fence created.
    {
        let host_impl = Arc::new(ChunkSubmitHost::new());
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let queue = new_command_queue(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let cls: Vec<_> = (0..SUBMIT_CHUNK_MAX_SEGMENTS)
            .map(|_| make_closed_cl(&host))
            .collect();
        let ptrs: Vec<*mut c_void> = cls.iter().map(|c| c.as_void_ptr()).collect();
        unsafe {
            queue_execute_command_lists(queue.as_void_ptr(), ptrs.len() as u32, ptrs.as_ptr())
        };

        let submits = host_impl.take_submits();
        assert_eq!(submits.len(), 1);
        assert_eq!(submits[0].lists.len(), SUBMIT_CHUNK_MAX_SEGMENTS);
        assert_eq!(submits[0].wait, None);
        assert_eq!(submits[0].signal, None);
        assert!(host_impl.created_fences.lock().unwrap().is_empty());
        assert!(host_impl.take_waits().is_empty());
    }

    // 2. Oversized non-timeline batch (`65` segments -> chunks of `32, 32, 1`): chained via
    //    `chunk_chain_fence`, zero CPU `wait_fence` during submit, and `Drop` waits up to
    //    `last_submitted` (3) before destroying `chunk_chain_fence`.
    {
        let host_impl = Arc::new(ChunkSubmitHost::new());
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let queue = new_command_queue(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let cls: Vec<_> = (0..(SUBMIT_CHUNK_MAX_SEGMENTS + 1))
            .map(|_| make_closed_cl(&host))
            .collect();
        let ptrs: Vec<*mut c_void> = cls.iter().map(|c| c.as_void_ptr()).collect();
        unsafe {
            queue_execute_command_lists(queue.as_void_ptr(), ptrs.len() as u32, ptrs.as_ptr())
        };

        assert!(
            host_impl.take_waits().is_empty(),
            "zero CPU waits during submit"
        );
        let submits = host_impl.take_submits();
        assert_eq!(submits.len(), 3);
        let created = host_impl.created_fences.lock().unwrap().clone();
        assert_eq!(created.len(), 1);
        let chain_fence = created[0];
        assert_eq!(submits[0].lists.len(), SUBMIT_CHUNK_SIZE);
        assert_eq!(submits[0].wait, None);
        assert_eq!(submits[0].signal, Some((chain_fence, 1)));
        assert_eq!(submits[1].lists.len(), SUBMIT_CHUNK_SIZE);
        assert_eq!(submits[1].wait, Some((chain_fence, 1)));
        assert_eq!(submits[1].signal, Some((chain_fence, 2)));
        assert_eq!(submits[2].lists.len(), 1);
        assert_eq!(submits[2].wait, Some((chain_fence, 2)));
        assert_eq!(submits[2].signal, Some((chain_fence, 3)));

        drop(queue);
        let drop_waits = host_impl.take_waits();
        assert!(
            drop_waits.contains(&(chain_fence, 3)),
            "Drop must wait on chain_fence=3 before destroying it: {drop_waits:?}"
        );
        assert_eq!(
            host_impl.destroyed_fences.lock().unwrap().as_slice(),
            &[chain_fence]
        );
    }

    // 3. Oversized timeline batch (scratch buffer -> needs_timeline == true): final chunk attaches
    //    `(reaper_fence, ticket)` ONLY, intermediate chunks chain via `chain_fence`, and Drop
    //    waits on both fences before destroying them.
    {
        let host_impl = Arc::new(ChunkSubmitHost::new());
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let queue = new_command_queue(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let cls: Vec<_> = (0..(SUBMIT_CHUNK_MAX_SEGMENTS + 1))
            .map(|_| make_closed_cl(&host))
            .collect();
        let scratch = host
            .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING))
            .expect("scratch");
        cls[0].state.push_scratch_buffer_for_test(scratch);
        let ptrs: Vec<*mut c_void> = cls.iter().map(|c| c.as_void_ptr()).collect();
        unsafe {
            queue_execute_command_lists(queue.as_void_ptr(), ptrs.len() as u32, ptrs.as_ptr())
        };

        assert!(
            host_impl.take_waits().is_empty(),
            "zero CPU waits during submit"
        );
        let submits = host_impl.take_submits();
        assert_eq!(submits.len(), 3);
        let created = host_impl.created_fences.lock().unwrap().clone();
        assert_eq!(created.len(), 2);
        let reaper_fence = created[0];
        let chain_fence = created[1];
        assert_eq!(submits[0].wait, None);
        assert_eq!(submits[0].signal, Some((chain_fence, 1)));
        assert_eq!(submits[1].wait, Some((chain_fence, 1)));
        assert_eq!(submits[1].signal, Some((chain_fence, 2)));
        assert_eq!(submits[2].wait, Some((chain_fence, 2)));
        assert_eq!(submits[2].signal, Some((reaper_fence, 1)));

        drop(queue);
        let drop_waits = host_impl.take_waits();
        assert!(drop_waits.contains(&(reaper_fence, 1)));
        assert!(drop_waits.contains(&(chain_fence, 2)));
        let destroyed = host_impl.destroyed_fences.lock().unwrap().clone();
        assert!(destroyed.contains(&reaper_fence));
        assert!(destroyed.contains(&chain_fence));
    }

    // 4. Split compute command list (`has_split_compute_segments == true` with 2 segments):
    //    submits 1 segment per chunk on BOTH first submit and closed resubmission, destroying
    //    one-shot replay command lists cleanly.
    {
        let host_impl = Arc::new(ChunkSubmitHost::new());
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let queue = new_command_queue(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let rs_meta = NyrsRootSignature {
            parameters: Vec::new(),
            static_samplers: Vec::new(),
        };
        let rs_id = crate::root_sig_host::create_on_host(&rs_meta, &*host).expect("rs");
        let rs_com = new_root_signature(Arc::clone(&host), rs_id, Vec::new(), Vec::new());
        let cs_id = host
            .create_compute_pipeline(&ComputePipelineDesc::new(
                rs_id,
                ShaderDesc::new(
                    ShaderStage::Compute,
                    ShaderCode::Spirv(&[0x0723_0203]),
                    "main",
                ),
            ))
            .expect("cs");
        let cs_pso = new_compute_pipeline(Arc::clone(&host), cs_id);
        let cl = new_command_list(
            Arc::clone(&host),
            Arc::new(DescriptorRegistry::default()),
            Arc::new(BufferAddressRegistry::default()),
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            cs_pso.as_void_ptr(),
        )
        .expect("compute cl");
        let vtbl = unsafe { &*cl.vtbl };
        unsafe {
            (vtbl.set_compute_root_signature)(cl.as_void_ptr(), rs_com.as_void_ptr());
            for _ in 0..(COMPUTE_SEGMENT_MAX_DISPATCHES + 1) {
                (vtbl.dispatch)(cl.as_void_ptr(), 1, 1, 1);
            }
            assert_eq!((vtbl.close)(cl.as_void_ptr()), crate::com::S_OK);
        }
        assert!(cl.state.has_split_compute_segments());
        let orig_segs = cl.state.collect_closed_segments().unwrap();
        assert_eq!(orig_segs.len(), 2);

        let ptrs = [cl.as_void_ptr()];
        // First submission: 2 chunks of 1 segment each.
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr()) };
        let first_submits = host_impl.take_submits();
        assert_eq!(first_submits.len(), 2);
        assert_eq!(first_submits[0].lists, vec![orig_segs[0]]);
        assert_eq!(first_submits[1].lists, vec![orig_segs[1]]);
        let chain_fence = host_impl.created_fences.lock().unwrap()[0];
        assert_eq!(first_submits[0].wait, None);
        assert_eq!(first_submits[0].signal, Some((chain_fence, 1)));
        assert_eq!(first_submits[1].wait, Some((chain_fence, 1)));
        assert_eq!(first_submits[1].signal, Some((chain_fence, 2)));

        // Second submission (resubmit): replays 2 fresh handles as 2 chunks of 1 segment each and
        // destroys both replay handles immediately after submission.
        host_impl.destroyed_cmdlists.lock().unwrap().clear();
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr()) };
        let replay_submits = host_impl.take_submits();
        assert_eq!(replay_submits.len(), 2);
        assert_eq!(replay_submits[0].lists.len(), 1);
        assert_eq!(replay_submits[1].lists.len(), 1);
        assert_ne!(replay_submits[0].lists[0], orig_segs[0]);
        assert_ne!(replay_submits[1].lists[0], orig_segs[1]);
        assert_eq!(replay_submits[0].wait, None);
        assert_eq!(replay_submits[0].signal, Some((chain_fence, 3)));
        assert_eq!(replay_submits[1].wait, Some((chain_fence, 3)));
        assert_eq!(replay_submits[1].signal, Some((chain_fence, 4)));
        let destroyed_replays = host_impl.destroyed_cmdlists.lock().unwrap().clone();
        assert!(destroyed_replays.contains(&replay_submits[0].lists[0]));
        assert!(destroyed_replays.contains(&replay_submits[1].lists[0]));
    }

    // 5. Mid-batch chunk error on chunk 1 of a 3-chunk timeline batch: stops immediately without
    //    submitting chunk 2, does not advance `chain.last_submitted` past `1`, does not record or
    //    signal the reaper fence, destroys all pending replay handles, and fails closed on Drop
    //    when `wait_fence` fails.
    {
        let host_impl = Arc::new(ChunkSubmitHost::new());
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let queue = new_command_queue(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let cls: Vec<_> = (0..(SUBMIT_CHUNK_MAX_SEGMENTS + 1))
            .map(|_| make_closed_cl(&host))
            .collect();
        let scratch = host
            .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING))
            .expect("scratch");
        cls[0].state.push_scratch_buffer_for_test(scratch);
        // Mark first CL already submitted so replay handles are materialized and verified destroyed
        // on mid-batch error.
        cls[0].state.mark_submitted();

        *host_impl.fail_submit_at_call.lock().unwrap() = Some(1);
        let ptrs: Vec<*mut c_void> = cls.iter().map(|c| c.as_void_ptr()).collect();
        unsafe {
            queue_execute_command_lists(queue.as_void_ptr(), ptrs.len() as u32, ptrs.as_ptr())
        };

        let submits = host_impl.take_submits();
        assert_eq!(
            submits.len(),
            2,
            "must stop after chunk 1 fails (never submit chunk 2)"
        );
        let created = host_impl.created_fences.lock().unwrap().clone();
        assert_eq!(created.len(), 2);
        let reaper_fence = created[0];
        let chain_fence = created[1];
        assert_eq!(submits[0].wait, None);
        assert_eq!(submits[0].signal, Some((chain_fence, 1)));
        assert_eq!(submits[1].wait, Some((chain_fence, 1)));
        assert_eq!(submits[1].signal, Some((chain_fence, 2)));

        // Reaper fence was never signalled or recorded; chain.last_submitted stayed at 1.
        assert_eq!(host.fence_value(reaper_fence).unwrap(), 0);
        assert_eq!(host.fence_value(chain_fence).unwrap(), 1);
        assert_eq!(
            queue
                .state
                .chunk_chain_fence
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .last_submitted,
            1
        );
        assert_eq!(
            queue
                .state
                .timeline
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .reaper
                .last_submitted_ticket(),
            0
        );
        // Replay handle from `cls[0]` (chunk 0) was destroyed cleanly.
        assert!(
            host_impl
                .destroyed_cmdlists
                .lock()
                .unwrap()
                .contains(&submits[0].lists[0])
        );

        // Fail `wait_fence` during Drop: `chunk_chain_fence` must fail closed and skip destroy.
        host_impl.fail_wait_fence.store(true, Ordering::Release);
        drop(queue);
        let drop_waits = host_impl.take_waits();
        assert!(drop_waits.contains(&(chain_fence, 1)));
        assert!(
            !host_impl
                .destroyed_fences
                .lock()
                .unwrap()
                .contains(&chain_fence),
            "must not destroy chain_fence when wait_fence fails on Drop"
        );
    }
}

#[test]
fn diag_psb_uma_gpu_faults_tracks_uncompleted_tickets_only() {
    use crate::queue::ScratchBufferReaper;
    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;
    use std::sync::Arc;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());

    // 1. Shutdown abort / timeout (`is_gpu_fault = false`) must NOT increment gpu_faults.
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let fence = host.create_fence(0).expect("fence");
        let reaper = ScratchBufferReaper::new(Arc::clone(&host), fence);
        reaper.record_diag_psb_uma_ticket(1);
        reaper.mark_failed_with_reason(false);
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 0);
        host.destroy_fence(fence);
    }

    // 2. Retiring ticket 1 before a later unrelated `DeviceLost` must NOT increment gpu_faults.
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let fence = host.create_fence(0).expect("fence");
        let reaper = ScratchBufferReaper::new(Arc::clone(&host), fence);
        reaper.record_diag_psb_uma_ticket(1);
        reaper.record_submitted(1);
        host.signal_fence(fence, 1).expect("signal");
        assert_eq!(reaper.is_ticket_completed(1), Ok(true));
        reaper.mark_failed_with_reason(true);
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 0);
        host.destroy_fence(fence);
    }

    // 3. Uncompleted ticket experiencing `DeviceLost` (`is_gpu_fault = true`) increments once.
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let fence = host.create_fence(0).expect("fence");
        let reaper = ScratchBufferReaper::new(Arc::clone(&host), fence);
        reaper.record_diag_psb_uma_ticket(2);
        reaper.record_submitted(2);
        reaper.mark_failed_with_reason(true);
        reaper.mark_failed_with_reason(true);
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 1);
        host.destroy_fence(fence);
    }

    // 4. Async `reap_completed` with retired ticket leaves `has_pending() == false`.
    {
        let fence = host.create_fence(0).expect("fence");
        let reaper = ScratchBufferReaper::new(Arc::clone(&host), fence);
        reaper.record_diag_psb_uma_ticket(3);
        assert!(reaper.has_pending());
        host.signal_fence(fence, 3).expect("signal");
        reaper.reap_completed();
        assert!(!reaper.has_pending());
        host.destroy_fence(fence);
    }

    // 5. Recording a ticket into an already-failed (`is_gpu_fault = true`) reaper counts
    //    immediately instead of stranding, and later remove/mark calls do not double-count.
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let fence = host.create_fence(0).expect("fence");
        let reaper = ScratchBufferReaper::new(Arc::clone(&host), fence);
        reaper.mark_failed_with_reason(true);
        reaper.record_diag_psb_uma_ticket(5);
        assert!(!reaper.has_pending());
        assert!(!reaper.remove_diag_psb_uma_ticket(5));
        reaper.mark_failed_with_reason(true);
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 1);
        host.destroy_fence(fence);
    }

    // 6. Recording a ticket into an already-failed (`is_gpu_fault = false`) reaper does not count
    //    a GPU fault, and leaves the ticket queued so a racing `Err(DeviceLost)` submit can still
    //    remove and count it once.
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let fence = host.create_fence(0).expect("fence");
        let reaper = ScratchBufferReaper::new(Arc::clone(&host), fence);
        reaper.mark_failed_with_reason(false);
        reaper.record_diag_psb_uma_ticket(6);
        assert!(reaper.has_pending());
        assert!(reaper.remove_diag_psb_uma_ticket(6));
        assert!(!reaper.has_pending());
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 0);
        host.destroy_fence(fence);
    }

    // 7. `mark_failed_with_reason(true)` re-queries `fence_value` and retires completed tickets
    //    before counting (even when `reap_completed` never ran beforehand).
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let fence = host.create_fence(0).expect("fence");
        let reaper = ScratchBufferReaper::new(Arc::clone(&host), fence);
        reaper.record_diag_psb_uma_ticket(4);
        host.signal_fence(fence, 4).expect("signal");
        reaper.mark_failed_with_reason(true);
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 0);
        host.destroy_fence(fence);
    }

    // 8. Partial completion: ticket 1 completed, ticket 2 uncompleted -> retires 1, counts 1 fault.
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let fence = host.create_fence(0).expect("fence");
        let reaper = ScratchBufferReaper::new(Arc::clone(&host), fence);
        reaper.record_diag_psb_uma_ticket(1);
        reaper.record_diag_psb_uma_ticket(2);
        host.signal_fence(fence, 1).expect("signal");
        reaper.mark_failed_with_reason(true);
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 1);
        host.destroy_fence(fence);
    }

    // 9. Removing an unsubmitted ticket clears pending state and avoids later false faults.
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let fence = host.create_fence(0).expect("fence");
        let reaper = ScratchBufferReaper::new(Arc::clone(&host), fence);
        reaper.record_diag_psb_uma_ticket(7);
        assert!(reaper.remove_diag_psb_uma_ticket(7));
        assert!(!reaper.remove_diag_psb_uma_ticket(7));
        assert!(!reaper.has_pending());
        reaper.mark_failed_with_reason(true);
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 0);
        host.destroy_fence(fence);
    }

    // 10. When `fence_value` fails with `DeviceLost`, `mark_failed_with_reason(true)` counts
    //     remaining uncompleted tickets once and `remove_diag_psb_uma_ticket` returns `false`.
    {
        use gantry_host_api::command::{
            Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
            DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants,
            RootDescriptor, ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
        };
        use gantry_host_api::descriptor::{
            Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
        };
        use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc,
        };
        use gantry_host_api::resource::{
            BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureViewDesc,
        };
        use gantry_host_api::swapchain::{
            AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo,
        };
        use gantry_host_api::{
            BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError,
            GpuResult, GraphicsPipelineId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
        };
        use std::sync::atomic::{AtomicBool, Ordering};

        struct FenceLostHost {
            inner: MockHost,
            fail_fence_value: AtomicBool,
        }
        impl HostGpu for FenceLostHost {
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
            fn map_buffer(
                &self,
                buffer: BufferId,
                offset: u64,
                size: u64,
            ) -> GpuResult<MappedRange<'_>> {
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
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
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
            fn create_root_signature(
                &self,
                desc: &RootSignatureDesc<'_>,
            ) -> GpuResult<RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, root: RootSignatureId) {
                self.inner.destroy_root_signature(root);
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
            fn begin_render_pass(
                &self,
                list: CommandListId,
                desc: &RenderPassDesc<'_>,
            ) -> GpuResult<()> {
                self.inner.begin_render_pass(list, desc)
            }
            fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
                self.inner.end_render_pass(list)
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
                rc: RootConstants<'_>,
            ) -> GpuResult<()> {
                self.inner.set_root_constants(list, rc)
            }
            fn set_root_descriptor(
                &self,
                list: CommandListId,
                rd: RootDescriptor,
            ) -> GpuResult<()> {
                self.inner.set_root_descriptor(list, rd)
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
                first: u32,
                views: &[VertexBufferView],
            ) -> GpuResult<()> {
                self.inner.set_vertex_buffers(list, first, views)
            }
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: IndexBufferView,
            ) -> GpuResult<()> {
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
            fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
                self.inner.create_fence(initial)
            }
            fn destroy_fence(&self, fence: FenceId) {
                self.inner.destroy_fence(fence);
            }
            fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
                if self.fail_fence_value.load(Ordering::Acquire) {
                    return Err(GpuError::DeviceLost);
                }
                self.inner.fence_value(fence)
            }
            fn wait_fence(
                &self,
                fence: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
                self.inner.wait_fence(fence, value, timeout_ns)
            }
            fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
                self.inner.submit(desc)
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
            fn present(
                &self,
                swapchain: SwapchainId,
                image: AcquiredImage,
            ) -> GpuResult<PresentResult> {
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

        let before = crate::trace::snapshot_gpu_execution_milestones();
        let host_impl = Arc::new(FenceLostHost {
            inner: MockHost::new(),
            fail_fence_value: AtomicBool::new(true),
        });
        let host: Arc<dyn HostGpu> = host_impl;
        let fence = host.create_fence(0).expect("fence");
        let reaper = ScratchBufferReaper::new(Arc::clone(&host), fence);
        reaper.record_diag_psb_uma_ticket(9);
        reaper.mark_failed_with_reason(true);
        assert!(!reaper.remove_diag_psb_uma_ticket(9));
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 1);
        host.destroy_fence(fence);
    }
}

#[test]
fn diag_psb_uma_submit_window_races_do_not_under_or_over_count() {
    use super::completion::{QueueTimeline, ScratchBufferReaper};
    use super::new_command_queue;
    use super::submit::queue_execute_command_lists;
    use crate::cmdlist::{BufferAddressRegistry, new_command_list};
    use crate::heap::DescriptorRegistry;
    use crate::resource::UploadTracker;
    use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};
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
    use gantry_host_api::resource::{
        BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
        GraphicsPipelineId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
    };
    use std::ffi::c_void;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};

    type SubmitHook = Box<dyn FnOnce(&MockHost, FenceId, u64) -> GpuResult<()> + Send>;

    struct SubmitWindowRaceHost {
        inner: MockHost,
        hook: Mutex<Option<SubmitHook>>,
    }

    impl HostGpu for SubmitWindowRaceHost {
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
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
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
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, root: RootSignatureId) {
            self.inner.destroy_root_signature(root);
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
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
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
        fn set_root_constants(&self, list: CommandListId, rc: RootConstants<'_>) -> GpuResult<()> {
            self.inner.set_root_constants(list, rc)
        }
        fn set_root_descriptor(&self, list: CommandListId, rd: RootDescriptor) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, rd)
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
            first: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first, views)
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
        fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            if let (Some(sig), Some(hook)) = (desc.signal, self.hook.lock().unwrap().take()) {
                return hook(&self.inner, sig.fence, sig.value);
            }
            self.inner.submit(desc)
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
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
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

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    let setup_queue_and_cl = |host: &Arc<dyn HostGpu>| {
        let queue = new_command_queue(
            Arc::clone(host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let cl = new_command_list(
            Arc::clone(host),
            Arc::new(DescriptorRegistry::default()),
            Arc::new(BufferAddressRegistry::default()),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("cl");
        cl.state.set_diag_psb_uma_admitted_for_test(true);
        let vtbl = unsafe { &*cl.vtbl };
        assert_eq!(unsafe { (vtbl.close)(cl.as_void_ptr()) }, crate::com::S_OK);
        let fence = host.create_fence(0).expect("fence");
        let reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(host), fence));
        *queue.state.timeline.lock().unwrap() = Some(QueueTimeline {
            reaper: Arc::clone(&reaper),
            next_ticket: 1,
            last_worker_ticket: 0,
            worker: None,
        });
        queue.state.has_timeline.store(true, Ordering::Release);
        (queue, cl, reaper)
    };

    // Case A: fence completes and `reap_completed` runs inside `submit()` before returning `Ok`.
    // Because the ticket was recorded BEFORE `submit()`, it is retired cleanly (0 faults later).
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let host_impl = Arc::new(SubmitWindowRaceHost {
            inner: MockHost::new(),
            hook: Mutex::new(None),
        });
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let (queue, cl, reaper) = setup_queue_and_cl(&host);
        let reaper_hook = Arc::clone(&reaper);
        *host_impl.hook.lock().unwrap() = Some(Box::new(move |inner, fence, ticket| {
            inner.signal_fence(fence, ticket)?;
            reaper_hook.reap_completed();
            Ok(())
        }));
        let ptrs: [*mut c_void; 1] = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr()) };
        assert!(!reaper.has_pending());
        reaper.mark_failed_with_reason(true);
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 0);
    }

    // Case B: `mark_failed_with_reason(true)` runs inside `submit()` before returning
    // `Err(DeviceLost)`. Must count ONCE (no double count from submit error path).
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let host_impl = Arc::new(SubmitWindowRaceHost {
            inner: MockHost::new(),
            hook: Mutex::new(None),
        });
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let (queue, cl, reaper) = setup_queue_and_cl(&host);
        let reaper_hook = Arc::clone(&reaper);
        *host_impl.hook.lock().unwrap() = Some(Box::new(move |_inner, _fence, _ticket| {
            reaper_hook.mark_failed_with_reason(true);
            Err(GpuError::DeviceLost)
        }));
        let ptrs: [*mut c_void; 1] = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr()) };
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 1);
    }

    // Case C: fence completes and `reap_completed` retires the ticket before `submit()` returns
    // `Err(DeviceLost)`. Removal returns `false`, so fault count stays 0.
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let host_impl = Arc::new(SubmitWindowRaceHost {
            inner: MockHost::new(),
            hook: Mutex::new(None),
        });
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let (queue, cl, reaper) = setup_queue_and_cl(&host);
        let reaper_hook = Arc::clone(&reaper);
        *host_impl.hook.lock().unwrap() = Some(Box::new(move |inner, fence, ticket| {
            inner.signal_fence(fence, ticket)?;
            reaper_hook.reap_completed();
            Err(GpuError::DeviceLost)
        }));
        let ptrs: [*mut c_void; 1] = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr()) };
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 0);
    }

    // Case D: `submit()` returns `Err(DeviceLost)` with ticket still pending -> removed and
    // counted once.
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let host_impl = Arc::new(SubmitWindowRaceHost {
            inner: MockHost::new(),
            hook: Mutex::new(None),
        });
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let (queue, cl, reaper) = setup_queue_and_cl(&host);
        *host_impl.hook.lock().unwrap() = Some(Box::new(|_inner, _fence, _ticket| {
            Err(GpuError::DeviceLost)
        }));
        let ptrs: [*mut c_void; 1] = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr()) };
        assert!(!reaper.has_pending());
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 1);
    }

    // Case E: non-`DeviceLost` submit error removes the ticket and records 0 faults (even if the
    // reaper later experiences `DeviceLost`).
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let host_impl = Arc::new(SubmitWindowRaceHost {
            inner: MockHost::new(),
            hook: Mutex::new(None),
        });
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let (queue, cl, reaper) = setup_queue_and_cl(&host);
        *host_impl.hook.lock().unwrap() = Some(Box::new(|_inner, _fence, _ticket| {
            Err(GpuError::InvalidHandle)
        }));
        let ptrs: [*mut c_void; 1] = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr()) };
        assert!(!reaper.has_pending());
        reaper.mark_failed_with_reason(true);
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 0);
    }

    // Case F: non-GPU failure (`mark_failed_with_reason(false)`) races inside `submit()` before
    // returning `Err(DeviceLost)`. The ticket stays removable (not swallowed), so the submit error
    // path removes it and counts the fault once.
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let host_impl = Arc::new(SubmitWindowRaceHost {
            inner: MockHost::new(),
            hook: Mutex::new(None),
        });
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let (queue, cl, reaper) = setup_queue_and_cl(&host);
        let reaper_hook = Arc::clone(&reaper);
        *host_impl.hook.lock().unwrap() = Some(Box::new(move |_inner, _fence, _ticket| {
            reaper_hook.mark_failed_with_reason(false);
            Err(GpuError::DeviceLost)
        }));
        let ptrs: [*mut c_void; 1] = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr()) };
        assert!(!reaper.has_pending());
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_gpu_faults, 1);
    }
}

#[cfg(test)]
mod issue_1038_tests {
    use super::super::completion::{QueueTimeline, ScratchBufferReaper};
    use super::super::diag::{
        QueueDiagOperation, QueueDiagOutcome, QueueDiagStage, format_queue_submit_diag,
    };
    use super::super::submit::queue_execute_command_lists;
    use super::super::{new_command_queue, new_command_queue_for_device};
    use crate::cmdlist::{BufferAddressRegistry, new_command_list};
    use crate::device::DeviceOrigin;
    use crate::heap::DescriptorRegistry;
    use crate::resource::UploadTracker;
    use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};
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
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, GpuAddress, MappedRange, MemoryClass, TextureDesc, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
        GraphicsPipelineId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
    };
    use std::ffi::c_void;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};

    #[test]
    fn queue_diag_formats_reaper_failed_and_bvh_validate_wait_stages() {
        let desc = D3D12_COMMAND_QUEUE_DESC {
            ty: 0,
            priority: 0,
            flags: 0,
            node_mask: 1,
        };
        let reaper_line = format_queue_submit_diag(
            QueueDiagOperation::ExecuteCommandLists,
            QueueDiagStage::ReaperFailed,
            desc,
            2,
            3,
            None,
            Some(false),
            QueueDiagOutcome::Failed(&GpuError::DeviceLost),
        );
        assert!(
            reaper_line.contains("ID3D12CommandQueue::ExecuteCommandLists reaper_failed failed:"),
            "unexpected reaper_failed line: {reaper_line}"
        );
        assert!(reaper_line.contains("DeviceLost"));

        let bvh_line = format_queue_submit_diag(
            QueueDiagOperation::ExecuteCommandLists,
            QueueDiagStage::BvhValidateWait,
            desc,
            1,
            1,
            Some(7),
            Some(false),
            QueueDiagOutcome::Failed(&GpuError::DeviceLost),
        );
        assert!(
            bvh_line.contains("ID3D12CommandQueue::ExecuteCommandLists bvh_validate_wait failed:"),
            "unexpected bvh_validate_wait line: {bvh_line}"
        );
        assert!(bvh_line.contains("fence_value=7"));
        assert!(bvh_line.contains("DeviceLost"));
    }

    type SubmitHook = Box<dyn Fn(&MockHost, &SubmitDesc<'_>, usize) -> GpuResult<()> + Send>;

    /// Configurable MockHost wrapper for deterministic #1038 failure-injection tests.
    struct FaultInjectingQueueHost {
        inner: MockHost,
        submit_count: std::sync::atomic::AtomicUsize,
        fail_submit_on_call: Mutex<Option<(usize, GpuError)>>,
        submit_signal_prefix_fences: std::sync::atomic::AtomicBool,
        fail_wait_fence: Mutex<Option<GpuError>>,
        fail_wait_idle: Mutex<Option<GpuError>>,
        wait_fence_calls: Mutex<Vec<(FenceId, u64)>>,
        events: Mutex<Vec<(&'static str, u64)>>,
        destroyed_buffers: Mutex<Vec<BufferId>>,
        copy_buffer_calls: std::sync::atomic::AtomicUsize,
        on_submit_hook: Mutex<Option<SubmitHook>>,
    }

    impl FaultInjectingQueueHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                submit_count: std::sync::atomic::AtomicUsize::new(0),
                fail_submit_on_call: Mutex::new(None),
                submit_signal_prefix_fences: std::sync::atomic::AtomicBool::new(false),
                fail_wait_fence: Mutex::new(None),
                fail_wait_idle: Mutex::new(None),
                wait_fence_calls: Mutex::new(Vec::new()),
                events: Mutex::new(Vec::new()),
                destroyed_buffers: Mutex::new(Vec::new()),
                copy_buffer_calls: std::sync::atomic::AtomicUsize::new(0),
                on_submit_hook: Mutex::new(None),
            }
        }
    }

    impl HostGpu for FaultInjectingQueueHost {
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
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.destroyed_buffers.lock().unwrap().push(buffer);
            self.events.lock().unwrap().push(("destroy_buffer", 0));
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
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
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, root: RootSignatureId) {
            self.inner.destroy_root_signature(root);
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
        fn global_barriers(
            &self,
            list: CommandListId,
            barriers: &[gantry_host_api::execution::GlobalBarrier],
        ) -> GpuResult<()> {
            self.inner.global_barriers(list, barriers)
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
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.copy_buffer_calls.fetch_add(1, Ordering::Relaxed);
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
        fn begin_render_pass(
            &self,
            list: CommandListId,
            pass: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, pass)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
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
        fn set_root_constants(&self, list: CommandListId, rc: RootConstants<'_>) -> GpuResult<()> {
            self.inner.set_root_constants(list, rc)
        }
        fn set_root_descriptor(&self, list: CommandListId, rd: RootDescriptor) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, rd)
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
        fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            if let Some(err) = *self.fail_wait_fence.lock().unwrap() {
                return Err(err);
            }
            self.inner.fence_value(fence)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.wait_fence_calls.lock().unwrap().push((fence, value));
            self.events.lock().unwrap().push(("wait_fence", value));
            if let Some(err) = *self.fail_wait_fence.lock().unwrap() {
                return Err(err);
            }
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            let call_idx = self.submit_count.fetch_add(1, Ordering::AcqRel);
            self.events
                .lock()
                .unwrap()
                .push(("submit", call_idx as u64));
            if let Some((target_idx, err)) = *self.fail_submit_on_call.lock().unwrap()
                && call_idx == target_idx
            {
                return Err(err);
            }
            if let Some(hook) = self.on_submit_hook.lock().unwrap().as_ref() {
                return hook(&self.inner, desc, call_idx);
            }
            let res = self.inner.submit(desc);
            if res.is_ok()
                && self.submit_signal_prefix_fences.load(Ordering::Acquire)
                && let Some(sig) = desc.signal
            {
                let _ = self.inner.signal_fence(sig.fence, sig.value);
            }
            res
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.events.lock().unwrap().push(("wait_idle", 0));
            if let Some(err) = *self.fail_wait_idle.lock().unwrap() {
                return Err(err);
            }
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
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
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

    #[test]
    fn submit_device_lost_marks_reaper_and_device_timeline_failed_and_short_circuits() {
        let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let before = crate::trace::snapshot_gpu_execution_milestones();

        let host_impl = Arc::new(FaultInjectingQueueHost::new());
        *host_impl.fail_submit_on_call.lock().unwrap() = Some((0, GpuError::DeviceLost));
        let host: Arc<dyn HostGpu> = host_impl.clone();

        let device_timeline = Arc::new(crate::resource::DeviceTimeline::new());
        let buf_reaper = Arc::new(crate::resource::DeferredBufferReaper::with_timeline(
            Arc::clone(&device_timeline),
        ));
        let upload_tracker = Arc::new(UploadTracker::with_device_reapers(
            &host,
            None,
            Arc::clone(&device_timeline),
            buf_reaper,
        ));
        let queue = new_command_queue(
            Arc::clone(&host),
            upload_tracker,
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let cl = new_command_list(
            Arc::clone(&host),
            Arc::new(DescriptorRegistry::default()),
            Arc::new(BufferAddressRegistry::default()),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("cl");
        cl.state.set_diag_psb_uma_admitted_for_test(true);
        let vtbl = unsafe { &*cl.vtbl };
        assert_eq!(unsafe { (vtbl.close)(cl.as_void_ptr()) }, crate::com::S_OK);

        let ptrs: [*mut c_void; 1] = [cl.as_void_ptr()];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr()) };

        let reaper = queue
            .state
            .timeline
            .lock()
            .unwrap()
            .as_ref()
            .expect("timeline initialized")
            .reaper
            .clone();
        assert!(
            reaper.is_failed(),
            "reaper must be marked failed on DeviceLost"
        );
        assert!(
            device_timeline.any_queue_failed(),
            "DeviceTimeline must be marked failed on DeviceLost"
        );
        assert_eq!(host_impl.submit_count.load(Ordering::Acquire), 1);
        let delta1 = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta1.diag_psb_uma_gpu_faults, 1);

        // Second submit must short-circuit via `reaper.is_failed()` (`QueueDiagStage::ReaperFailed`)
        // without calling `host.submit` again and without double-counting GPU faults.
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr()) };
        assert_eq!(
            host_impl.submit_count.load(Ordering::Acquire),
            1,
            "failed reaper must short-circuit subsequent ExecuteCommandLists before host.submit"
        );
        let delta2 = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta2.diag_psb_uma_gpu_faults, 1);
    }

    #[test]
    fn chunked_submit_partial_failure_waits_chain_fence_and_fails_closed_on_device_lost() {
        let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());

        // Helper: create a closed command list whose replay materializes a fresh device-local
        // VaTableUpload so dropping `pending_replay_va_uploads` exercises `DeferredBufferReaper`.
        let build_replay_va_fixture = |host: &Arc<dyn HostGpu>| {
            let device_timeline = Arc::new(crate::resource::DeviceTimeline::new());
            let buf_reaper = Arc::new(crate::resource::DeferredBufferReaper::with_timeline(
                Arc::clone(&device_timeline),
            ));
            let buffer_addrs = Arc::new(BufferAddressRegistry::default());
            let va_owner = Arc::new(crate::cmdlist::va_table::GpuVaTableOwner::new(
                Arc::clone(host),
                Arc::clone(&buffer_addrs),
                Arc::clone(&buf_reaper),
            ));
            let slab_buf = host
                .create_buffer(
                    &BufferDesc::new(
                        65536,
                        BufferUsage {
                            shader_read: true,
                            unordered_access: true,
                            copy_source: true,
                            copy_dest: true,
                            ..BufferUsage::NONE
                        },
                    )
                    .in_memory(MemoryClass::Upload),
                )
                .expect("slab");
            let slab_va = 0x4000_0000u64;
            buffer_addrs.insert_uma_slab(slab_va, 65536, slab_buf);
            let dev_buf = host
                .create_buffer(
                    &BufferDesc::new(
                        65536,
                        BufferUsage {
                            shader_read: true,
                            unordered_access: true,
                            copy_source: true,
                            copy_dest: true,
                            ..BufferUsage::NONE
                        },
                    )
                    .in_memory(MemoryClass::Upload),
                )
                .expect("dev");
            let dev_va = 0x4100_0000u64;
            buffer_addrs.insert(dev_va, 65536, dev_buf);
            let upload_tracker = Arc::new(UploadTracker::with_device_reapers(
                host,
                None,
                Arc::clone(&device_timeline),
                Arc::clone(&buf_reaper),
            ));
            let descriptors = Arc::new(DescriptorRegistry::default());
            let queue = new_command_queue_for_device(
                Arc::clone(host),
                upload_tracker,
                Arc::clone(&descriptors),
                D3D12_COMMAND_QUEUE_DESC::default(),
                DeviceOrigin::Xbox,
                None,
                Some(Arc::clone(&buffer_addrs)),
                None,
            );
            let rs_id = host
                .create_root_signature(&RootSignatureDesc::new(&[
                    gantry_host_api::pipeline::RootParameter::Uav {
                        shader_register: 0,
                        register_space: 0,
                    },
                    gantry_host_api::pipeline::RootParameter::Uav {
                        shader_register: 1,
                        register_space: 0,
                    },
                    gantry_host_api::pipeline::RootParameter::Constants {
                        shader_register: 0,
                        register_space: 0,
                        dword_count: 8,
                    },
                ]))
                .expect("rs");
            let root_params = vec![
                crate::root_sig::RootParamMeta::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
                crate::root_sig::RootParamMeta::Uav {
                    shader_register: 1,
                    register_space: 0,
                },
                crate::root_sig::RootParamMeta::Constants {
                    shader_register: 0,
                    register_space: 0,
                    dword_count: 8,
                },
            ];
            let rs = crate::root_sig::new_root_signature(
                Arc::clone(host),
                rs_id,
                root_params.clone(),
                Vec::new(),
            );
            let spirv: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 1, 0];
            let pso_id = host
                .create_compute_pipeline(&ComputePipelineDesc::new(
                    rs_id,
                    gantry_host_api::pipeline::ShaderDesc::new(
                        gantry_host_api::pipeline::ShaderStage::Compute,
                        gantry_host_api::pipeline::ShaderCode::Spirv(&spirv),
                        "main",
                    ),
                ))
                .expect("pso");
            let meta = crate::pipeline::ComputeSpirvMeta {
                uses_va_translated_bda: true,
                va_table_root_param: Some(2),
                uses_unguarded_psb_bitcast: false,
                uses_guarded_mutating_psb_bitcast: true,
                mutating_root_param_mask: (1u64 << 0) | (1u64 << 1),
                mutating_unknown_root: false,
                ..Default::default()
            };
            let pso = crate::pipeline::new_compute_pipeline_with_root_params_and_meta(
                Arc::clone(host),
                pso_id,
                root_params,
                meta,
            );
            let rt_control = Arc::new(crate::rt_control::RtControlState::with_config(
                crate::rt_control::RtControlConfig::default(),
            ));
            rt_control.set_diag_psb_uma_mode(crate::rt_control::DiagPsbUmaMode::ShadowArena);
            let shadow_arena = Arc::new(crate::cmdlist::shadow_arena::ShadowArenaOwner::new(
                Arc::clone(host),
                Arc::clone(&buffer_addrs),
                Arc::clone(&buf_reaper),
            ));
            let handle_reaper = Arc::new(crate::host_handle::DeferredHostHandleReaper::new());
            let cl = crate::cmdlist::new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
                Arc::clone(host),
                descriptors,
                buffer_addrs,
                Arc::new(std::sync::RwLock::new(std::collections::HashMap::new())),
                None,
                None,
                handle_reaper,
                Some(Arc::clone(&device_timeline)),
                Some(Arc::clone(&va_owner)),
                rt_control,
                None,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
            )
            .expect("cl");
            cl.state.set_shadow_arena(shadow_arena);
            unsafe {
                let xvt = &*(cl.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
                // Dispatch 1 binds both params (dev_buf + slab_buf) and records VA-table root consts.
                (xvt.set_compute_root_signature)(cl.as_void_ptr(), rs.as_void_ptr());
                (xvt.set_pipeline_state)(cl.as_void_ptr(), pso.as_void_ptr());
                (xvt.set_compute_root_unordered_access_view)(cl.as_void_ptr(), 0, dev_va);
                (xvt.set_compute_root_unordered_access_view)(cl.as_void_ptr(), 1, dev_va + 256);
                (xvt.dispatch)(cl.as_void_ptr(), 1, 1, 1);
                // ClearState preserves `segment_bound_descriptor_params`, so leaving param 1 unbound
                // forces a split compute segment on Dispatch 2.
                (xvt.clear_state)(cl.as_void_ptr(), std::ptr::null_mut());
                (xvt.set_compute_root_signature)(cl.as_void_ptr(), rs.as_void_ptr());
                (xvt.set_pipeline_state)(cl.as_void_ptr(), pso.as_void_ptr());
                (xvt.set_compute_root_unordered_access_view)(cl.as_void_ptr(), 0, dev_va);
                (xvt.dispatch)(cl.as_void_ptr(), 1, 1, 1);
                assert!(
                    !cl.state.has_split_compute_segments(),
                    "stale_unbound push-constant reset split must not mark a dispatch-budget split"
                );
                // Explicitly mark a dispatch-budget split so `[cl, cl]` below still exercises
                // chunked submission partial-failure handling with `pending_replay_va_uploads`.
                let _ = cl.state.split_compute_segment_for_test();
                assert_eq!(
                    (xvt.close)(cl.as_void_ptr()),
                    crate::com::S_OK,
                    "close failed: op={:?} reason={:?}",
                    cl.state.last_recorded_error_op(),
                    cl.state.last_recorded_error_reason()
                );
            }
            assert!(cl.state.has_split_compute_segments());
            let _ = slab_va;
            (queue, cl, rs, pso, device_timeline, buf_reaper)
        };

        // Sub-case 1: Chunk 0 succeeds (signalling chain_fence=1), chunk 1 fails with non-DeviceLost
        // error, and chain_fence wait returns Ok(()). `wait_fence(chain_fence, 1)` MUST run BEFORE
        // any `destroy_buffer` call on the discarded VaTableUpload buffers.
        {
            let host_impl = Arc::new(FaultInjectingQueueHost::new());
            host_impl
                .submit_signal_prefix_fences
                .store(true, Ordering::Release);
            *host_impl.fail_submit_on_call.lock().unwrap() = Some((1, GpuError::InvalidHandle));
            let host: Arc<dyn HostGpu> = host_impl.clone();
            let (queue, cl, _rs, _pso, device_timeline, _buf_reaper) =
                build_replay_va_fixture(&host);
            // Pass `cl` twice to force replay (producing `pending_replay_va_uploads`) AND split compute
            // chunking (a replayed segment counts as a full one).
            let ptrs: [*mut c_void; 2] = [cl.as_void_ptr(), cl.as_void_ptr()];
            unsafe { queue_execute_command_lists(queue.as_void_ptr(), 2, ptrs.as_ptr()) };

            assert_eq!(host_impl.submit_count.load(Ordering::Acquire), 2);
            let waits = host_impl.wait_fence_calls.lock().unwrap();
            assert!(
                waits.iter().any(|&(_, val)| val == 1),
                "must wait on chain_fence=1 for accepted chunk 0, got {waits:?}"
            );
            let events = host_impl.events.lock().unwrap();
            let wait_pos = events
                .iter()
                .position(|&(ev, val)| ev == "wait_fence" && val == 1)
                .expect("wait_fence event");
            if let Some(destroy_pos) = events.iter().position(|&(ev, _)| ev == "destroy_buffer") {
                assert!(
                    wait_pos < destroy_pos,
                    "chain_fence wait ({wait_pos}) must complete BEFORE destroy_buffer ({destroy_pos}): {events:?}"
                );
            }
            assert!(
                !device_timeline.any_queue_failed(),
                "clean quiesce + non-DeviceLost error must not poison DeviceTimeline"
            );
        }

        // Sub-case 2: Chunk 0 succeeds, chunk 1 fails with InvalidHandle, AND `chain_fence` wait fails
        // with DeviceLost -> MUST fail closed: reaper failed, DeviceTimeline failed, and ZERO
        // `destroy_buffer` calls on retired `VaTableUpload` buffers.
        {
            let host_impl = Arc::new(FaultInjectingQueueHost::new());
            *host_impl.fail_submit_on_call.lock().unwrap() = Some((1, GpuError::InvalidHandle));
            *host_impl.fail_wait_fence.lock().unwrap() = Some(GpuError::DeviceLost);
            let host: Arc<dyn HostGpu> = host_impl.clone();
            let (queue, cl, _rs, _pso, device_timeline, _buf_reaper) =
                build_replay_va_fixture(&host);
            let ptrs: [*mut c_void; 2] = [cl.as_void_ptr(), cl.as_void_ptr()];
            unsafe { queue_execute_command_lists(queue.as_void_ptr(), 2, ptrs.as_ptr()) };

            assert_eq!(host_impl.submit_count.load(Ordering::Acquire), 2);
            assert!(
                host_impl
                    .wait_fence_calls
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|&(_, val)| val == 1)
            );
            let reaper = queue
                .state
                .timeline
                .lock()
                .unwrap()
                .as_ref()
                .expect("timeline initialized")
                .reaper
                .clone();
            assert!(
                reaper.is_failed(),
                "reaper must fail closed when chain wait fails"
            );
            assert!(
                device_timeline.any_queue_failed(),
                "DeviceTimeline must fail closed when chain wait fails"
            );
            assert!(
                host_impl.destroyed_buffers.lock().unwrap().is_empty(),
                "DeferredBufferReaper must NOT destroy retired VaTableUpload buffers when chain wait failed"
            );
        }
    }

    #[test]
    fn bvh_validate_post_submit_wait_fence_device_lost_fails_closed_and_counts_fault() {
        let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let before = crate::trace::snapshot_gpu_execution_milestones();

        let host_impl = Arc::new(FaultInjectingQueueHost::new());
        let host: Arc<dyn HostGpu> = host_impl.clone();

        let device_timeline = Arc::new(crate::resource::DeviceTimeline::new());
        let buf_reaper = Arc::new(crate::resource::DeferredBufferReaper::with_timeline(
            Arc::clone(&device_timeline),
        ));
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let descriptors = Arc::new(DescriptorRegistry::default());
        let handle_reaper = Arc::new(crate::host_handle::DeferredHostHandleReaper::new());
        let rt_control = Arc::new(crate::rt_control::RtControlState::with_config(
            crate::rt_control::RtControlConfig::default(),
        ));
        rt_control.set_diag_psb_uma_mode(crate::rt_control::DiagPsbUmaMode::ShadowArena);
        rt_control.set_diag_validate_enabled(true);
        let shadow_arena = Arc::new(crate::cmdlist::shadow_arena::ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&buf_reaper),
        ));
        let slab_size = 65536u64;
        let slab_va = 0x5100_0000u64;
        let slab_buf = host
            .create_buffer(
                &BufferDesc::new(
                    slab_size,
                    BufferUsage {
                        shader_read: true,
                        unordered_access: true,
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("slab");
        buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);

        let rs_id = host
            .create_root_signature(&RootSignatureDesc::new(&[
                gantry_host_api::pipeline::RootParameter::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
            ]))
            .expect("rs");
        let root_params = vec![crate::root_sig::RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }];
        let rs = crate::root_sig::new_root_signature(
            Arc::clone(&host),
            rs_id,
            root_params.clone(),
            Vec::new(),
        );
        let spirv: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 1, 0];
        let pso_id = host
            .create_compute_pipeline(&ComputePipelineDesc::new(
                rs_id,
                gantry_host_api::pipeline::ShaderDesc::new(
                    gantry_host_api::pipeline::ShaderStage::Compute,
                    gantry_host_api::pipeline::ShaderCode::Spirv(&spirv),
                    "main",
                ),
            ))
            .expect("pso");
        let meta = crate::pipeline::ComputeSpirvMeta {
            uses_unguarded_psb_bitcast: false,
            uses_guarded_mutating_psb_bitcast: true,
            mutating_root_param_mask: 1u64,
            mutating_unknown_root: false,
            ..Default::default()
        };
        let pso = crate::pipeline::new_compute_pipeline_with_root_params_and_meta(
            Arc::clone(&host),
            pso_id,
            root_params,
            meta,
        );

        let upload_tracker = Arc::new(UploadTracker::with_device_reapers(
            &host,
            None,
            Arc::clone(&device_timeline),
            Arc::clone(&buf_reaper),
        ));
        let queue = new_command_queue_for_device(
            Arc::clone(&host),
            upload_tracker,
            Arc::clone(&descriptors),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Xbox,
            None,
            Some(Arc::clone(&buffer_addrs)),
            None,
        );
        let cl = crate::cmdlist::new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
            Arc::clone(&host),
            descriptors,
            buffer_addrs,
            Arc::new(std::sync::RwLock::new(std::collections::HashMap::new())),
            None,
            None,
            handle_reaper,
            Some(Arc::clone(&device_timeline)),
            None,
            Arc::clone(&rt_control),
            None,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("cl");
        cl.state.set_shadow_arena(shadow_arena);
        unsafe {
            let xvt = &*(cl.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
            (xvt.set_compute_root_signature)(cl.as_void_ptr(), rs.as_void_ptr());
            (xvt.set_pipeline_state)(cl.as_void_ptr(), pso.as_void_ptr());
            (xvt.set_compute_root_unordered_access_view)(cl.as_void_ptr(), 0, slab_va + 512);
            (xvt.dispatch)(cl.as_void_ptr(), 1, 1, 1);
            assert_eq!((xvt.close)(cl.as_void_ptr()), crate::com::S_OK);
            // Flush queued `#1095` pre-submit copy before arming `fail_wait_fence` so this test
            // exercises the post-submit BVH-validation `wait_fence` path (#1038, #1046, #1095).
            cl.state
                .shadow_arena()
                .expect("shadow arena")
                .flush_pending_pre_submit_copies(&*host, |copy_cmd, _| {
                    host.destroy_command_list(copy_cmd);
                    Ok(())
                })
                .expect("flush pre-submit");
            *host_impl.fail_wait_fence.lock().unwrap() = Some(GpuError::DeviceLost);
            let ptrs: [*mut c_void; 1] = [cl.as_void_ptr()];
            queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr());
        }

        let reaper = queue
            .state
            .timeline
            .lock()
            .unwrap()
            .as_ref()
            .expect("timeline initialized")
            .reaper
            .clone();
        assert!(
            reaper.is_failed(),
            "post-submit wait_fence DeviceLost must poison reaper"
        );
        assert!(
            device_timeline.any_queue_failed(),
            "post-submit wait_fence DeviceLost must poison DeviceTimeline"
        );
        let val = rt_control.bvh_validation_snapshot();
        assert_eq!(val.subranges_unchecked, 1);
        assert_eq!(val.subranges_checked, 0);
        assert!(
            !host_impl.wait_fence_calls.lock().unwrap().is_empty(),
            "post-submit BVH validation must call wait_fence"
        );
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(
            delta.diag_psb_uma_gpu_faults, 1,
            "post-submit wait_fence DeviceLost must NOT silently swallow diag_psb_uma_gpu_faults"
        );
    }

    #[test]
    fn bvh_validate_pre_submit_wait_idle_device_lost_aborts_without_submit() {
        let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());

        let host_impl = Arc::new(FaultInjectingQueueHost::new());
        *host_impl.fail_wait_idle.lock().unwrap() = Some(GpuError::DeviceLost);
        let host: Arc<dyn HostGpu> = host_impl.clone();

        let device_timeline = Arc::new(crate::resource::DeviceTimeline::new());
        let buf_reaper = Arc::new(crate::resource::DeferredBufferReaper::with_timeline(
            Arc::clone(&device_timeline),
        ));
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let descriptors = Arc::new(DescriptorRegistry::default());
        let handle_reaper = Arc::new(crate::host_handle::DeferredHostHandleReaper::new());
        let rt_control = Arc::new(crate::rt_control::RtControlState::with_config(
            crate::rt_control::RtControlConfig::default(),
        ));
        rt_control.set_diag_psb_uma_mode(crate::rt_control::DiagPsbUmaMode::ShadowArena);
        rt_control.set_diag_validate_enabled(true);
        let shadow_arena = Arc::new(crate::cmdlist::shadow_arena::ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&buf_reaper),
        ));
        let slab_size = 65536u64;
        let slab_va = 0x5200_0000u64;
        let slab_buf = host
            .create_buffer(
                &BufferDesc::new(
                    slab_size,
                    BufferUsage {
                        shader_read: true,
                        unordered_access: true,
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("slab");
        buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);

        let rs_id = host
            .create_root_signature(&RootSignatureDesc::new(&[
                gantry_host_api::pipeline::RootParameter::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
            ]))
            .expect("rs");
        let root_params = vec![crate::root_sig::RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }];
        let rs = crate::root_sig::new_root_signature(
            Arc::clone(&host),
            rs_id,
            root_params.clone(),
            Vec::new(),
        );
        let spirv: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 1, 0];
        let pso_id = host
            .create_compute_pipeline(&ComputePipelineDesc::new(
                rs_id,
                gantry_host_api::pipeline::ShaderDesc::new(
                    gantry_host_api::pipeline::ShaderStage::Compute,
                    gantry_host_api::pipeline::ShaderCode::Spirv(&spirv),
                    "main",
                ),
            ))
            .expect("pso");
        let meta = crate::pipeline::ComputeSpirvMeta {
            uses_unguarded_psb_bitcast: false,
            uses_guarded_mutating_psb_bitcast: true,
            mutating_root_param_mask: 1u64,
            mutating_unknown_root: false,
            ..Default::default()
        };
        let pso = crate::pipeline::new_compute_pipeline_with_root_params_and_meta(
            Arc::clone(&host),
            pso_id,
            root_params,
            meta,
        );

        let upload_tracker = Arc::new(UploadTracker::with_device_reapers(
            &host,
            None,
            Arc::clone(&device_timeline),
            Arc::clone(&buf_reaper),
        ));
        let queue = new_command_queue_for_device(
            Arc::clone(&host),
            upload_tracker,
            Arc::clone(&descriptors),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Xbox,
            None,
            Some(Arc::clone(&buffer_addrs)),
            None,
        );
        // Pre-initialize the queue timeline so we also verify `tl.reaper.mark_failed_with_reason(true)`.
        let fence = host.create_fence(0).expect("fence");
        let reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence));
        device_timeline.register_queue(&reaper);
        *queue.state.timeline.lock().unwrap() = Some(QueueTimeline {
            reaper: Arc::clone(&reaper),
            next_ticket: 1,
            last_worker_ticket: 0,
            worker: None,
        });
        queue.state.has_timeline.store(true, Ordering::Release);

        let cl = crate::cmdlist::new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
            Arc::clone(&host),
            descriptors,
            buffer_addrs,
            Arc::new(std::sync::RwLock::new(std::collections::HashMap::new())),
            None,
            None,
            handle_reaper,
            Some(Arc::clone(&device_timeline)),
            None,
            Arc::clone(&rt_control),
            None,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("cl");
        cl.state.set_shadow_arena(shadow_arena);
        let submits_before_exec;
        unsafe {
            let xvt = &*(cl.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
            (xvt.set_compute_root_signature)(cl.as_void_ptr(), rs.as_void_ptr());
            (xvt.set_pipeline_state)(cl.as_void_ptr(), pso.as_void_ptr());
            (xvt.set_compute_root_unordered_access_view)(cl.as_void_ptr(), 0, slab_va + 512);
            (xvt.dispatch)(cl.as_void_ptr(), 1, 1, 1);
            assert_eq!((xvt.close)(cl.as_void_ptr()), crate::com::S_OK);
            // Flush queued `#1095` pre-submit copy first so we isolate the pre-submit `wait_idle`
            // `DeviceLost` abort path without submitting the recorded command list (#1038, #1095).
            cl.state
                .shadow_arena()
                .expect("shadow arena")
                .flush_pending_pre_submit_copies(&*host, |copy_cmd, _| {
                    host.destroy_command_list(copy_cmd);
                    Ok(())
                })
                .expect("flush pre-submit");
            submits_before_exec = host_impl.submit_count.load(Ordering::Acquire);
            assert_eq!(
                submits_before_exec, 0,
                "lazy shadow allocation performs zero blocking initial-fill submits during recording (#1066)"
            );
            let ptrs: [*mut c_void; 1] = [cl.as_void_ptr()];
            queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr());
        }

        assert_eq!(
            host_impl.submit_count.load(Ordering::Acquire),
            submits_before_exec,
            "pre-submit wait_idle DeviceLost must abort without calling host.submit"
        );
        assert!(
            reaper.is_failed(),
            "reaper must be poisoned on pre-submit wait_idle DeviceLost"
        );
        assert!(
            device_timeline.any_queue_failed(),
            "DeviceTimeline must be poisoned on pre-submit wait_idle DeviceLost"
        );
        let val = rt_control.bvh_validation_snapshot();
        assert_eq!(val.subranges_unchecked, 1);
        assert_eq!(val.subranges_checked, 0);
    }

    #[test]
    fn shadow_arena_1084_queue_submit_reconciles_compute_and_graphics_heaps() {
        use crate::heap::{
            BufferViewMeta, CpuDescriptorSlot, HeapCpuBacking, HeapEntry, OwnedHeapBacking,
            try_alloc_descriptor_heap_storage,
        };
        use crate::types::{
            D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        };
        use gantry_host_api::descriptor::{
            BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind,
        };
        use std::sync::atomic::AtomicU64;

        let host: Arc<dyn HostGpu> = Arc::new(gantry_host_api::mock::MockHost::new());
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let descriptors = Arc::new(DescriptorRegistry::new());
        let device_timeline = Arc::new(crate::resource::DeviceTimeline::new());
        let buf_reaper = Arc::new(crate::resource::DeferredBufferReaper::new_detached());
        let handle_reaper = Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached());
        let rt_control = Arc::new(crate::rt_control::RtControlState::with_config(
            crate::rt_control::RtControlConfig::default(),
        ));
        let shadow_arena = Arc::new(crate::cmdlist::shadow_arena::ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&buf_reaper),
        ));

        let slab_size = 32 * 1024u64;
        let slab_va = 0x5400_0000u64;
        let slab_buf = host
            .create_buffer(
                &BufferDesc::new(
                    slab_size,
                    BufferUsage {
                        shader_read: true,
                        unordered_access: true,
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("slab");
        let slab_bda = host.buffer_address(slab_buf).expect("slab bda");
        buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
        let ensure = shadow_arena.ensure_shadow(slab_buf).expect("shadow");
        shadow_arena.record_gpu_written_range(slab_buf, 0, 4096);
        let (shadow_bda, _, _) = ensure.entry.resolve_range(0, 4096).expect("resolve");

        let make_heap_with_srv_and_rtas = || {
            let host_heap = host
                .create_descriptor_heap(&DescriptorHeapDesc::new(
                    DescriptorKind::ShaderResourceView,
                    2,
                ))
                .expect("host heap");
            let (storage, mut slots) = try_alloc_descriptor_heap_storage(2).expect("storage");
            slots[0] =
                CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_bda, 4096)));
            slots[1] =
                CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_va + 4096, 0)));
            let entry = Arc::new(HeapEntry {
                order: crate::heap::SlotOrder::default(),
                desc: D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 2,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                host_heap: Some(Arc::new(crate::host_handle::OwnedDescriptorHeap::new(
                    Arc::clone(&host),
                    host_heap,
                    Arc::clone(&handle_reaper),
                ))),
                cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
                slots: std::sync::RwLock::new(slots),
                texture_view_slots: Default::default(),
                buffer_bda_slots: Default::default(),
                uav_subresources: Default::default(),
                buffer_view_meta: Default::default(),
                last_reconciled_shadow_gen: AtomicU64::new(0),
                last_synced: Default::default(),
                com_ptr: std::sync::atomic::AtomicUsize::new(0),
                tracking: Default::default(),
            });
            entry.set_buffer_view_meta(
                0,
                Some(BufferViewMeta {
                    slab_id: Some(slab_buf),
                    slab_offset: 0,
                    size: 4096,
                    stride: 0,
                    format: None,
                    is_uav: false,
                    is_rtas: false,
                    guest_va: slab_va,
                    guest_host_bda: slab_bda,
                    currently_shadow: false,
                }),
            );
            entry.set_buffer_view_meta(
                1,
                Some(BufferViewMeta {
                    slab_id: Some(slab_buf),
                    slab_offset: 4096,
                    size: 0,
                    stride: 0,
                    format: None,
                    is_uav: false,
                    is_rtas: true,
                    guest_va: slab_va + 4096,
                    guest_host_bda: slab_bda + 4096,
                    currently_shadow: false,
                }),
            );
            let heap_id = descriptors.try_insert(Arc::clone(&entry)).expect("insert");
            (heap_id, entry)
        };
        let (compute_heap_id, compute_heap) = make_heap_with_srv_and_rtas();
        let (gfx_heap_id, gfx_heap) = make_heap_with_srv_and_rtas();
        let (swapped_heap_id, swapped_heap) = make_heap_with_srv_and_rtas();

        let upload_tracker = Arc::new(UploadTracker::with_device_reapers(
            &host,
            None,
            Arc::clone(&device_timeline),
            Arc::clone(&buf_reaper),
        ));
        upload_tracker.attach_shadow_arena(&shadow_arena);
        let queue = new_command_queue_for_device(
            Arc::clone(&host),
            upload_tracker,
            Arc::clone(&descriptors),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Windows,
            None,
            Some(Arc::clone(&buffer_addrs)),
            None,
        );
        let cl = crate::cmdlist::new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
            Arc::clone(&host),
            Arc::clone(&descriptors),
            Arc::clone(&buffer_addrs),
            Arc::new(std::sync::RwLock::new(std::collections::HashMap::new())),
            None,
            None,
            Arc::clone(&handle_reaper),
            Some(Arc::clone(&device_timeline)),
            None,
            Arc::clone(&rt_control),
            None,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("cl");
        cl.state.set_shadow_arena(Arc::clone(&shadow_arena));

        // Create a real table root signature and bind compute table heap, graphics table heap,
        // and a swapped-out bindless heap through the real COM vtable hooks.
        let table_ranges = [gantry_host_api::pipeline::TableRange::new(
            DescriptorKind::ShaderResourceView,
            2,
        )];
        let rs_id = host
            .create_root_signature(&RootSignatureDesc::new(&[
                gantry_host_api::pipeline::RootParameter::Table {
                    ranges: &table_ranges,
                    shader_register: 0,
                    register_space: 0,
                },
            ]))
            .expect("rs");
        let root_params = vec![crate::root_sig::RootParamMeta::Table {
            ranges: table_ranges.to_vec(),
            shader_register: 0,
            register_space: 0,
        }];
        let rs =
            crate::root_sig::new_root_signature(Arc::clone(&host), rs_id, root_params, Vec::new());
        unsafe {
            let xvt = &*(cl.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
            (xvt.set_compute_root_signature)(cl.as_void_ptr(), rs.as_void_ptr());
            (xvt.set_graphics_root_signature)(cl.as_void_ptr(), rs.as_void_ptr());
            (xvt.set_compute_root_descriptor_table)(
                cl.as_void_ptr(),
                0,
                crate::heap::encode_gpu_handle(compute_heap_id, 0),
            );
            (xvt.set_graphics_root_descriptor_table)(
                cl.as_void_ptr(),
                0,
                crate::heap::encode_gpu_handle(gfx_heap_id, 0),
            );
        }
        cl.state.retain_cbv_srv_uav_heap_for_test(&swapped_heap);
        // Ensure the command list has a live recorded segment so `ExecuteCommandLists` submits it.
        cl.state.ensure_empty_graphics_segment_for_test();
        let referenced = cl.state.snapshot_referenced_cbv_srv_uav_heaps();
        assert_eq!(referenced.len(), 3);
        let slot_addr = |h: &HeapEntry, idx: usize| match h.slots.read().unwrap()[idx] {
            CpuDescriptorSlot::Shader(Descriptor::Buffer(bv)) => bv.address,
            other => panic!("expected buffer descriptor at slot {idx}, got {other:?}"),
        };

        // Re-seed test descriptors after `record_root_table`'s Xbox token sync (the test heaps
        // were populated directly without guest Xbox token backing words).
        for h in [&compute_heap, &gfx_heap, &swapped_heap] {
            let mut slots = h.slots.write().unwrap();
            slots[0] =
                CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_bda, 4096)));
            slots[1] =
                CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_va + 4096, 0)));
            drop(slots);
            h.set_buffer_view_meta(
                0,
                Some(BufferViewMeta {
                    slab_id: Some(slab_buf),
                    slab_offset: 0,
                    size: 4096,
                    stride: 0,
                    format: None,
                    is_uav: false,
                    is_rtas: false,
                    guest_va: slab_va,
                    guest_host_bda: slab_bda,
                    currently_shadow: false,
                }),
            );
            h.set_buffer_view_meta(
                1,
                Some(BufferViewMeta {
                    slab_id: Some(slab_buf),
                    slab_offset: 4096,
                    size: 0,
                    stride: 0,
                    format: None,
                    is_uav: false,
                    is_rtas: true,
                    guest_va: slab_va + 4096,
                    guest_host_bda: slab_bda + 4096,
                    currently_shadow: false,
                }),
            );
        }
        // Before submit: all three heaps must still hold guest_host_bda (no recording-time race).
        for h in [&compute_heap, &gfx_heap, &swapped_heap] {
            assert_eq!(slot_addr(h, 0), slab_bda);
            assert_eq!(slot_addr(h, 1), slab_va + 4096);
            assert_eq!(h.last_reconciled_shadow_gen(), 0);
        }

        // Submit #1: record a no-op barrier/copy so `ids` is non-empty and submit runs reconciliation.
        unsafe {
            let xvt = &*(cl.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
            assert_eq!((xvt.close)(cl.as_void_ptr()), crate::com::S_OK);
            let ptrs: [*mut c_void; 1] = [cl.as_void_ptr()];
            queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr());
        }
        for h in [&compute_heap, &gfx_heap, &swapped_heap] {
            assert_eq!(slot_addr(h, 0), shadow_bda);
            assert!(h.get_buffer_view_meta(0).unwrap().currently_shadow);
            assert_eq!(slot_addr(h, 1), slab_va + 4096);
            assert!(!h.get_buffer_view_meta(1).unwrap().currently_shadow);
            assert!(h.has_shadow_patched_slots());
        }

        // CPU invalidation + Submit #2: all three heaps revert slot 0 -> guest_host_bda.
        assert!(shadow_arena.invalidate_cpu_range(slab_buf, 0, 4096));
        unsafe {
            let ptrs: [*mut c_void; 1] = [cl.as_void_ptr()];
            queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr());
        }
        for h in [&compute_heap, &gfx_heap, &swapped_heap] {
            assert_eq!(slot_addr(h, 0), slab_bda);
            assert!(!h.get_buffer_view_meta(0).unwrap().currently_shadow);
            assert_eq!(slot_addr(h, 1), slab_va + 4096);
            assert!(!h.has_shadow_patched_slots());
        }

        let _ = (compute_heap_id, gfx_heap_id, swapped_heap_id);
    }

    #[test]
    fn shadow_arena_1084_pre_activation_submit_drained_before_first_patch() {
        use crate::cmdlist::tests::shadow_arena_tests::{
            ShadowOrderEvent, ShadowOrderSpyHost, make_slab_buf, make_test_sv_heap,
        };
        use crate::heap::{BufferViewMeta, CpuDescriptorSlot};
        use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorKind};

        let spy = Arc::new(ShadowOrderSpyHost::new());
        spy.reported_fence_value.store(0, Ordering::Release);
        let host: Arc<dyn HostGpu> = spy.clone();
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let descriptors = Arc::new(DescriptorRegistry::new());
        let device_timeline = Arc::new(crate::resource::DeviceTimeline::new());
        let buf_reaper = Arc::new(crate::resource::DeferredBufferReaper::new_detached());
        let handle_reaper = Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached());
        let rt_control = Arc::new(crate::rt_control::RtControlState::with_config(
            crate::rt_control::RtControlConfig::default(),
        ));
        let shadow_arena = Arc::new(crate::cmdlist::shadow_arena::ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&buf_reaper),
        ));
        // ShadowArena is configured on the device, NOT yet active (`!has_any()`).
        assert!(!shadow_arena.has_any());

        let slab_size = 32 * 1024u64;
        let slab_va = 0x5500_0000u64;
        let slab_buf = make_slab_buf(&*host, slab_size);
        let slab_bda = host.buffer_address(slab_buf).expect("slab bda");
        buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);

        let (host_heap, heap) = make_test_sv_heap(&host, &handle_reaper, 2);
        {
            let mut slots = heap.slots.write().unwrap();
            slots[0] =
                CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_bda, 4096)));
        }
        heap.set_buffer_view_meta(
            0,
            Some(BufferViewMeta {
                slab_id: Some(slab_buf),
                slab_offset: 0,
                size: 4096,
                stride: 0,
                format: None,
                is_uav: false,
                is_rtas: false,
                guest_va: slab_va,
                guest_host_bda: slab_bda,
                currently_shadow: false,
            }),
        );
        let heap_id = descriptors.try_insert(Arc::clone(&heap)).expect("insert");

        let upload_tracker = Arc::new(UploadTracker::with_device_reapers(
            &host,
            None,
            Arc::clone(&device_timeline),
            Arc::clone(&buf_reaper),
        ));
        upload_tracker.attach_shadow_arena(&shadow_arena);
        let queue = new_command_queue_for_device(
            Arc::clone(&host),
            upload_tracker,
            Arc::clone(&descriptors),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Windows,
            None,
            Some(Arc::clone(&buffer_addrs)),
            None,
        );

        let make_closed_cl_binding_heap = || {
            let cl = crate::cmdlist::new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
                Arc::clone(&host),
                Arc::clone(&descriptors),
                Arc::clone(&buffer_addrs),
                Arc::new(std::sync::RwLock::new(std::collections::HashMap::new())),
                None,
                None,
                Arc::clone(&handle_reaper),
                Some(Arc::clone(&device_timeline)),
                None,
                Arc::clone(&rt_control),
                None,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
            )
            .expect("cl");
            cl.state.set_shadow_arena(Arc::clone(&shadow_arena));
            let table_ranges = [gantry_host_api::pipeline::TableRange::new(
                DescriptorKind::ShaderResourceView,
                1,
            )];
            let rs_id = host
                .create_root_signature(&RootSignatureDesc::new(&[
                    gantry_host_api::pipeline::RootParameter::Table {
                        ranges: &table_ranges,
                        shader_register: 0,
                        register_space: 0,
                    },
                ]))
                .expect("rs");
            let root_params = vec![crate::root_sig::RootParamMeta::Table {
                ranges: table_ranges.to_vec(),
                shader_register: 0,
                register_space: 0,
            }];
            let rs = crate::root_sig::new_root_signature(
                Arc::clone(&host),
                rs_id,
                root_params,
                Vec::new(),
            );
            unsafe {
                let xvt = &*(cl.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
                (xvt.set_graphics_root_signature)(cl.as_void_ptr(), rs.as_void_ptr());
                (xvt.set_graphics_root_descriptor_table)(
                    cl.as_void_ptr(),
                    0,
                    crate::heap::encode_gpu_handle(heap_id, 0),
                );
            }
            cl.state.ensure_empty_graphics_segment_for_test();
            unsafe {
                let xvt = &*(cl.vtbl as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
                assert_eq!((xvt.close)(cl.as_void_ptr()), crate::com::S_OK);
            }
            cl
        };

        let cl1 = make_closed_cl_binding_heap();
        let cl2 = make_closed_cl_binding_heap();
        // Re-seed descriptor slot after `record_root_table`'s Xbox sync.
        {
            let mut slots = heap.slots.write().unwrap();
            slots[0] =
                CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_bda, 4096)));
        }
        heap.set_buffer_view_meta(
            0,
            Some(BufferViewMeta {
                slab_id: Some(slab_buf),
                slab_offset: 0,
                size: 4096,
                stride: 0,
                format: None,
                is_uav: false,
                is_rtas: false,
                guest_va: slab_va,
                guest_host_bda: slab_bda,
                currently_shadow: false,
            }),
        );

        // Submit #1 BEFORE ShadowArena has any shadowed slabs.
        spy.take_events();
        unsafe {
            let ptrs: [*mut c_void; 1] = [cl1.as_void_ptr()];
            queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr());
        }
        let s1_evs = spy.take_events();
        assert!(
            s1_evs
                .iter()
                .any(|e| matches!(e, ShadowOrderEvent::Submit(1))),
            "pre-activation Submit #1 must submit on the timeline path: {s1_evs:?}"
        );
        assert!(
            !s1_evs
                .iter()
                .any(|e| matches!(e, ShadowOrderEvent::WriteDescriptorBda(..))),
            "pre-activation Submit #1 must not patch descriptors: {s1_evs:?}"
        );
        assert!(
            queue.state.has_timeline.load(Ordering::Acquire),
            "pre-activation submit referencing a heap must force the timeline path to record ticket #1"
        );

        // NOW activate ShadowArena and promote [0, 4096) to S_shadow.
        let ensure = shadow_arena.ensure_shadow(slab_buf).expect("shadow");
        shadow_arena.record_gpu_written_range(slab_buf, 0, 4096);
        let (shadow_bda, _, _) = ensure.entry.resolve_range(0, 4096).expect("resolve");
        assert!(shadow_arena.has_any());

        // Submit #2 referencing the same heap H MUST drain Submit #1's fence ticket strictly
        // BEFORE patching H's host descriptor, which MUST precede Submit #2.
        spy.take_events();
        unsafe {
            let ptrs: [*mut c_void; 1] = [cl2.as_void_ptr()];
            queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr());
        }
        let s2_evs = spy.take_events();
        let wait_pos = s2_evs
            .iter()
            .position(|e| matches!(e, ShadowOrderEvent::WaitFence(1)))
            .expect("Submit #2 must drain pre-activation Submit #1 (ticket 1) before patching");
        let write_pos = s2_evs
            .iter()
            .position(|e| {
                matches!(
                    e,
                    ShadowOrderEvent::WriteDescriptorBda(h, 0, bda)
                        if *h == host_heap && *bda == shadow_bda
                )
            })
            .expect("Submit #2 must patch slot 0 to shadow_bda");
        let submit2_pos = s2_evs
            .iter()
            .position(|e| matches!(e, ShadowOrderEvent::Submit(1)))
            .expect("Submit #2 must submit after patching");
        assert!(
            wait_pos < write_pos && write_pos < submit2_pos,
            "required ordering WaitFence(1) < WriteDescriptorBda < Submit(2) violated: {s2_evs:?}"
        );
        assert!(heap.get_buffer_view_meta(0).unwrap().currently_shadow);
        assert!(heap.has_shadow_patched_slots());
    }

    #[test]
    fn shadow_arena_1084_graphics_table_cbv_reconciles_to_shadow() {
        use crate::cmdlist::tests::shadow_arena_tests::{
            ShadowOrderEvent, ShadowOrderSpyHost, make_slab_buf,
        };
        use crate::heap::CpuDescriptorSlot;
        use crate::types::{
            D3D12_CONSTANT_BUFFER_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE,
            D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        };
        use gantry_host_api::descriptor::{Descriptor, DescriptorKind};

        let spy = Arc::new(ShadowOrderSpyHost::new());
        spy.reported_fence_value.store(0, Ordering::Release);
        let host: Arc<dyn HostGpu> = spy.clone();
        let dev = crate::device::create_device_with_callbacks_and_origin(
            Arc::clone(&host),
            None,
            None,
            None,
            None,
            None,
            DeviceOrigin::Windows,
        );
        let device_timeline = Arc::new(crate::resource::DeviceTimeline::new());
        let buf_reaper = Arc::new(crate::resource::DeferredBufferReaper::new_detached());
        let handle_reaper = Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached());
        let rt_control = Arc::new(crate::rt_control::RtControlState::with_config(
            crate::rt_control::RtControlConfig::default(),
        ));
        let shadow_arena = Arc::new(crate::cmdlist::shadow_arena::ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&dev.state.buffer_addrs),
            Arc::clone(&buf_reaper),
        ));

        // Synthetic UMA slab where guest RAM holds stale sentinel bytes while a compute-written
        // subrange [0, 4096) is promoted to S_shadow (CBV covers [0, 8192) -> Mixed gap-fill).
        let slab_size = 32 * 1024u64;
        let guest_ram = vec![0xA5u8; slab_size as usize];
        let slab_va = guest_ram.as_ptr() as u64;
        let slab_buf = make_slab_buf(&*host, slab_size);
        let slab_bda = host.buffer_address(slab_buf).expect("slab bda");
        dev.state
            .buffer_addrs
            .insert_uma_slab(slab_va, slab_size, slab_buf);

        // Create a real shader-visible CBV/SRV/UAV heap and populate slot 0 via real
        // `ID3D12Device::CreateConstantBufferView`.
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 2,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        let mut heap_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            let dvt = &*(dev.vtbl as *const crate::device::ID3D12DeviceVtbl);
            assert_eq!(
                (dvt.create_descriptor_heap)(
                    dev.as_void_ptr(),
                    &heap_desc,
                    std::ptr::null(),
                    &mut heap_ptr,
                ),
                crate::com::S_OK
            );
        }
        let heap_obj = unsafe {
            crate::com::ComPtr::from_raw_owned(heap_ptr.cast::<crate::heap::ID3D12DescriptorHeap>())
        };
        let heap_entry = dev
            .state
            .descriptors
            .resolve_heap_object(heap_obj.as_void_ptr())
            .expect("heap entry");
        let heap_id = heap_obj.state.heap_id;
        let host_heap = heap_entry.host_heap_id().expect("host heap");
        let cbv_desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            buffer_location: slab_va,
            size_in_bytes: 8192,
        };
        unsafe {
            let dvt = &*(dev.vtbl as *const crate::device::ID3D12DeviceVtbl);
            (dvt.create_constant_buffer_view)(
                dev.as_void_ptr(),
                &cbv_desc,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: heap_entry.cpu_base(),
                },
            );
        }
        let meta0 = heap_entry
            .get_buffer_view_meta(0)
            .expect("CBV must populate BufferViewMeta");
        assert_eq!(meta0.slab_id, Some(slab_buf));
        assert_eq!(meta0.slab_offset, 0);
        assert_eq!(meta0.size, 8192);
        assert_eq!(meta0.guest_host_bda, slab_bda);
        assert!(!meta0.is_uav);
        assert!(!meta0.is_rtas);
        assert!(!meta0.currently_shadow);

        let upload_tracker = Arc::new(UploadTracker::with_device_reapers(
            &host,
            None,
            Arc::clone(&device_timeline),
            Arc::clone(&buf_reaper),
        ));
        upload_tracker.attach_shadow_arena(&shadow_arena);
        let queue = new_command_queue_for_device(
            Arc::clone(&host),
            upload_tracker,
            Arc::clone(&dev.state.descriptors),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Windows,
            None,
            Some(Arc::clone(&dev.state.buffer_addrs)),
            None,
        );

        let make_gfx_cbv_cl = || {
            let cl = crate::cmdlist::new_command_list_with_reaper_and_timeline(
                Arc::clone(&host),
                Arc::clone(&dev.state.descriptors),
                Arc::clone(&dev.state.buffer_addrs),
                Arc::clone(&handle_reaper),
                Some(Arc::clone(&device_timeline)),
                None,
                Arc::clone(&rt_control),
                None,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
            )
            .expect("cl");
            cl.state.set_shadow_arena(Arc::clone(&shadow_arena));
            let table_ranges = [gantry_host_api::pipeline::TableRange::new(
                DescriptorKind::ConstantBufferView,
                1,
            )];
            let rs_id = host
                .create_root_signature(&RootSignatureDesc::new(&[
                    gantry_host_api::pipeline::RootParameter::Table {
                        ranges: &table_ranges,
                        shader_register: 0,
                        register_space: 0,
                    },
                ]))
                .expect("rs");
            let root_params = vec![crate::root_sig::RootParamMeta::Table {
                ranges: table_ranges.to_vec(),
                shader_register: 0,
                register_space: 0,
            }];
            let rs = crate::root_sig::new_root_signature(
                Arc::clone(&host),
                rs_id,
                root_params,
                Vec::new(),
            );
            let heap_ptrs = [heap_obj.as_void_ptr()];
            unsafe {
                let vt = &*(cl.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl);
                (vt.set_descriptor_heaps)(cl.as_void_ptr(), 1, heap_ptrs.as_ptr());
                (vt.set_graphics_root_signature)(cl.as_void_ptr(), rs.as_void_ptr());
                (vt.set_graphics_root_descriptor_table)(
                    cl.as_void_ptr(),
                    0,
                    crate::heap::encode_gpu_handle(heap_id, 0),
                );
            }
            cl.state.ensure_empty_graphics_segment_for_test();
            unsafe {
                let vt = &*(cl.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl);
                assert_eq!((vt.close)(cl.as_void_ptr()), crate::com::S_OK);
            }
            cl
        };

        let cl_prior = make_gfx_cbv_cl();
        let cl_shadow = make_gfx_cbv_cl();
        let cl_partial_inv = make_gfx_cbv_cl();
        let cl_revert = make_gfx_cbv_cl();

        let slot0_bda = || match heap_entry.slots.read().unwrap()[0] {
            CpuDescriptorSlot::Shader(Descriptor::Buffer(bv)) => bv.address,
            other => panic!("expected CBV buffer descriptor at slot 0, got {other:?}"),
        };
        assert_eq!(slot0_bda(), slab_bda);

        // Submit prior graphics command list while ShadowArena is inactive so ticket 1 is live.
        spy.take_events();
        unsafe {
            let ptrs: [*mut c_void; 1] = [cl_prior.as_void_ptr()];
            queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr());
        }
        assert!(
            spy.take_events()
                .iter()
                .any(|e| matches!(e, ShadowOrderEvent::Submit(1)))
        );

        // Promote compute-written range [0, 4096) to S_shadow while [4096, 8192) remains Guest
        // (CBV covers [0, 8192), exercising Mixed gap-fill + drain + graphics CBV redirection).
        let ensure = shadow_arena.ensure_shadow(slab_buf).expect("shadow");
        shadow_arena.record_gpu_written_range(slab_buf, 0, 4096);
        let (shadow_bda, _, _) = ensure.entry.resolve_range(0, 8192).expect("resolve");
        let chunk0 = ensure.entry.chunks[0].buffer_id;

        spy.take_events();
        unsafe {
            let ptrs: [*mut c_void; 1] = [cl_shadow.as_void_ptr()];
            queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr());
        }
        let evs = spy.take_events();
        let gap_copy_pos = evs
            .iter()
            .position(|e| {
                matches!(
                    e,
                    ShadowOrderEvent::Copy(c)
                        if c.src.buffer == slab_buf
                            && c.src.offset == 4096
                            && c.dst_buffer == chunk0
                            && c.dst_offset == 4096
                            && c.src.size == 4096
                )
            })
            .expect("Mixed CBV must gap-fill unpromoted [4096, 8192) before redirect");
        let gap_submit_pos = evs
            .iter()
            .position(|e| matches!(e, ShadowOrderEvent::Submit(1)))
            .expect("gap_cmd must submit before wait and CBV patch");
        // Waiting on gap_cmd's ticket (2) on the same queue timeline strictly drains both
        // prior graphics submit ticket 1 and the gap-fill copy before patching (`2 >= 1`).
        let wait_drain_pos = evs
            .iter()
            .position(|e| matches!(e, ShadowOrderEvent::WaitFence(v) if *v >= 1))
            .expect("must drain prior graphics submit / gap_cmd before patching CBV heap");
        let write_shadow_pos = evs
            .iter()
            .position(|e| {
                matches!(
                    e,
                    ShadowOrderEvent::WriteDescriptorBda(h, 0, bda)
                        if *h == host_heap && *bda == shadow_bda
                )
            })
            .expect("graphics CBV slot 0 must redirect to S_shadow");
        assert!(
            gap_copy_pos < gap_submit_pos
                && gap_submit_pos < wait_drain_pos
                && wait_drain_pos < write_shadow_pos,
            "gap-fill Copy -> Submit -> WaitFence -> WriteDescriptor ordering violated: {evs:?}"
        );
        assert_eq!(slot0_bda(), shadow_bda);
        assert!(heap_entry.get_buffer_view_meta(0).unwrap().currently_shadow);
        assert!(heap_entry.has_shadow_patched_slots());

        // Partial CPU invalidation of [0, 4096) makes the [0, 8192) CBV `Mixed`, so reconcile
        // re-copies the modified [0, 4096) guest bytes into S_shadow before Submit.
        assert!(shadow_arena.invalidate_cpu_range(slab_buf, 0, 4096));
        spy.take_events();
        unsafe {
            let ptrs: [*mut c_void; 1] = [cl_partial_inv.as_void_ptr()];
            queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr());
        }
        let partial_evs = spy.take_events();
        assert!(
            partial_evs.iter().any(|e| matches!(
                e,
                ShadowOrderEvent::Copy(c)
                    if c.src.buffer == slab_buf
                        && c.src.offset == 0
                        && c.dst_buffer == chunk0
                        && c.dst_offset == 0
                        && c.src.size == 4096
            )),
            "partial CPU invalidation on Mixed CBV must gap-fill [0, 4096) from guest: {partial_evs:?}"
        );
        assert_eq!(slot0_bda(), shadow_bda);
        assert!(heap_entry.get_buffer_view_meta(0).unwrap().currently_shadow);

        // Full CPU invalidation of [0, 8192) makes the CBV `AllGuest`, reverting slot 0 back to
        // live guest BDA on the next submit.
        assert!(shadow_arena.invalidate_cpu_range(slab_buf, 0, 8192));
        spy.take_events();
        unsafe {
            let ptrs: [*mut c_void; 1] = [cl_revert.as_void_ptr()];
            queue_execute_command_lists(queue.as_void_ptr(), 1, ptrs.as_ptr());
        }
        let rev_evs = spy.take_events();
        assert!(
            rev_evs.iter().any(|e| matches!(
                e,
                ShadowOrderEvent::WriteDescriptorBda(h, 0, bda)
                    if *h == host_heap && *bda == slab_bda
            )),
            "full CPU invalidation must revert graphics CBV slot 0 to guest BDA: {rev_evs:?}"
        );
        assert_eq!(slot0_bda(), slab_bda);
        assert!(!heap_entry.get_buffer_view_meta(0).unwrap().currently_shadow);
        assert!(!heap_entry.has_shadow_patched_slots());
        drop(guest_ram);
    }
}

#[test]
fn completion_worker_reports_cpu_work_until_it_is_done() {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;

    use super::completion::{CompletionWorkItem, QueueCompletionWorker, ScratchBufferReaper};

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let fence = host.create_fence(0).expect("fence");
    let reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence));
    let writes = Arc::default();
    let mut worker = QueueCompletionWorker::new(&reaper, &writes).expect("worker");
    let item = |fence_value, has_shared_readbacks| CompletionWorkItem {
        fence_value,
        uma_copies: Vec::new(),
        query_resolves: Vec::new(),
        bop_writes: Vec::new(),
        has_shared_readbacks,
        deferred_retires: Vec::new(),
        after: Vec::new(),
    };
    worker.enqueue(item(1, true));
    // Nothing to write on the CPU: not counted.
    worker.enqueue(item(1, false));
    assert_eq!(reaper.pending_cpu_work(), Some(1));
    host.signal_fence(fence, 1).expect("signal");
    let deadline = Instant::now() + Duration::from_secs(60);
    while reaper.pending_cpu_work() != Some(0) {
        assert!(Instant::now() < deadline, "worker never finished");
        std::thread::sleep(Duration::from_millis(1));
    }
    worker.shutdown_and_join();
}
