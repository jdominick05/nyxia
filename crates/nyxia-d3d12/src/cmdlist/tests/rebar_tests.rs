//! Unit tests for ReBAR Slice 3 (`#1075`): direct ReBAR slab resolution in `UmaAutoImporter`,
//! `ShadowArena` bypass & bounds validation, `CreatePlacedResourceX` ReBAR aliasing & drop safety,
//! stale-entry eviction, and `ShadowArena` slab-origin diagnostics.

use super::*;
use crate::cmdlist::recording::{
    DiagComputePsbDecision, diag_compute_psb_shadow_decision_with_rebar,
};
use crate::cmdlist::shadow_arena::ShadowArenaOwner;
use crate::cmdlist::uma::validate_rebar_slab_covers;
use crate::device::{
    DeviceOrigin, create_device_with_callbacks_and_origin_and_rebar,
    dev_xbox_create_placed_resource_x,
};
use crate::dxgi::FrameSink;
use crate::exports::{
    D3D12RuntimeContext, GuestAllocationOrigin, GuestAllocationOriginQueryCallback, GuestMemoryPin,
    GuestMemoryPinner, GuestVirtualAllocation, RebarBackingResolver, RebarSlabBacking,
    VirtualAllocationQueryCallback,
};
use crate::host_handle::{OwnedComputePipeline, OwnedRootSignature};
use crate::resource::{ActiveHostImportRegistry, DeferredBufferReaper, DeviceTimeline};
use crate::root_sig::RootParamMeta;
use crate::rt_control::RtControlState;
use crate::trace::RebarTelemetry;
use crate::types::{
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use gantry_host_api::device::Features;
use gantry_host_api::mock::MockHost;

const PAGE_READWRITE: u32 = 0x04;
const SLAB_ALIGN: u64 = 64 * 1024;

struct NoopPin;
impl GuestMemoryPin for NoopPin {}

struct AlwaysPinner;
impl GuestMemoryPinner for AlwaysPinner {
    fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        Some(Box::new(NoopPin))
    }
}

/// Thin `MockHost` wrapper tracking `import_host_buffer`, `create_buffer`, and `destroy_buffer`
/// calls with non-zero host import alignment (`64 KiB`).
struct RebarCountingHost {
    inner: MockHost,
    import_calls: AtomicU64,
    create_buffer_calls: AtomicU64,
    destroyed_buffers: Mutex<Vec<BufferId>>,
}

impl RebarCountingHost {
    fn new() -> Self {
        Self {
            inner: MockHost::new(),
            import_calls: AtomicU64::new(0),
            create_buffer_calls: AtomicU64::new(0),
            destroyed_buffers: Mutex::new(Vec::new()),
        }
    }

    fn import_calls(&self) -> u64 {
        self.import_calls.load(Ordering::Acquire)
    }

    fn create_buffer_calls(&self) -> u64 {
        self.create_buffer_calls.load(Ordering::Acquire)
    }

    fn was_destroyed(&self, id: BufferId) -> bool {
        self.destroyed_buffers.lock().unwrap().contains(&id)
    }
}

impl HostGpu for RebarCountingHost {
    fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &Features {
        self.inner.features()
    }
    fn host_memory_import_alignment(&self) -> Option<u64> {
        Some(SLAB_ALIGN)
    }
    unsafe fn import_host_buffer(
        &self,
        desc: &BufferDesc,
        _host_ptr: usize,
    ) -> GpuResult<BufferId> {
        self.import_calls.fetch_add(1, Ordering::AcqRel);
        self.inner.create_buffer(desc)
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.create_buffer_calls.fetch_add(1, Ordering::AcqRel);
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
    ) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, id: TextureViewId) {
        self.inner.destroy_texture_view(id);
    }
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(id);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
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
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(id);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(id);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, id: CommandListId) {
        self.inner.destroy_command_list(id);
    }
    fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(id)
    }
    fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(id)
    }
    fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(id)
    }
    fn barriers(&self, id: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(id, barriers)
    }
    fn copy_buffer(&self, id: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.inner.copy_buffer(id, copy)
    }
    fn copy_texture(&self, id: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(id, copy)
    }
    fn copy_buffer_to_texture(&self, id: CommandListId, copy: &BufferTextureCopy) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(id, copy)
    }
    fn copy_texture_to_buffer(&self, id: CommandListId, copy: &BufferTextureCopy) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(id, copy)
    }
    fn clear_render_target(
        &self,
        id: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(id, view, color)
    }
    fn clear_depth_stencil(
        &self,
        id: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(id, view, depth, stencil)
    }
    fn begin_render_pass(&self, id: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(id, desc)
    }
    fn end_render_pass(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(id)
    }
    fn set_viewports(&self, id: CommandListId, vps: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(id, vps)
    }
    fn set_scissors(&self, id: CommandListId, scs: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(id, scs)
    }
    fn bind_graphics_pipeline(&self, id: CommandListId, pipe: GraphicsPipelineId) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(id, pipe)
    }
    fn bind_compute_pipeline(&self, id: CommandListId, pipe: ComputePipelineId) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(id, pipe)
    }
    fn set_root_constants(&self, id: CommandListId, constants: RootConstants<'_>) -> GpuResult<()> {
        self.inner.set_root_constants(id, constants)
    }
    fn set_root_descriptor(&self, id: CommandListId, descriptor: RootDescriptor) -> GpuResult<()> {
        self.inner.set_root_descriptor(id, descriptor)
    }
    fn set_descriptor_table(&self, id: CommandListId, table: DescriptorTable<'_>) -> GpuResult<()> {
        self.inner.set_descriptor_table(id, table)
    }
    fn set_vertex_buffers(
        &self,
        id: CommandListId,
        slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(id, slot, views)
    }
    fn set_index_buffer(&self, id: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(id, view)
    }
    fn draw(&self, id: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.inner.draw(id, args)
    }
    fn draw_indexed(&self, id: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(id, args)
    }
    fn dispatch(&self, id: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.inner.dispatch(id, args)
    }
    fn create_fence(&self, value: u64) -> GpuResult<FenceId> {
        self.inner.create_fence(value)
    }
    fn destroy_fence(&self, id: FenceId) {
        self.inner.destroy_fence(id);
    }
    fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
        self.inner.fence_value(id)
    }
    fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
        self.inner.submit(desc)
    }
    fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.inner.wait_fence(id, value, timeout_ns)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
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
    ) -> GpuResult<gantry_host_api::SwapchainInfo> {
        self.inner.swapchain_info(id)
    }
    fn resize_swapchain(
        &self,
        id: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<gantry_host_api::SwapchainInfo> {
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

fn make_buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    }
}

fn make_rebar_slab(host: &dyn HostGpu, base_va: usize, size: usize) -> RebarSlabBacking {
    let buf_id = host
        .create_buffer(
            &BufferDesc::new(
                size as u64,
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
        .expect("rebar backing buffer");
    let gpu_bda = host.buffer_address(buf_id).expect("rebar bda");
    assert_ne!(gpu_bda, 0);
    RebarSlabBacking {
        buffer_id: buf_id,
        base_va,
        size,
        gpu_bda,
    }
}

fn make_aligned_backing(size: usize) -> (Vec<u8>, usize) {
    let align = SLAB_ALIGN as usize;
    let buf = vec![0u8; size + align];
    let raw = buf.as_ptr() as usize;
    let aligned = (raw + align - 1) & !(align - 1);
    assert_eq!(aligned % align, 0);
    assert!(aligned + size <= raw + buf.len());
    (buf, aligned)
}

fn make_va_query_for_range(
    base: usize,
    size: usize,
    is_physical: bool,
) -> VirtualAllocationQueryCallback {
    Arc::new(move |addr: usize| {
        if addr >= base && addr < base + size {
            Some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: size,
                region_base: base,
                region_size: size,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical,
            })
        } else {
            None
        }
    })
}

fn make_resolver_for_slab(slab: RebarSlabBacking, live: Arc<AtomicBool>) -> RebarBackingResolver {
    Arc::new(move |va: usize, size: usize| {
        if !live.load(Ordering::Acquire) || size == 0 {
            return None;
        }
        let end = va.checked_add(size)?;
        let slab_end = slab.base_va.checked_add(slab.size)?;
        if va >= slab.base_va && end <= slab_end {
            Some(slab)
        } else {
            None
        }
    })
}

#[test]
fn context_builder_and_setter_contract_and_origin_tokens() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let sink = Arc::new(FrameSink::new());
    let ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::clone(&sink), None);
    assert!(ctx.rebar_resolver().is_none());
    assert!(ctx.allocation_origin_query().is_none());

    let slab = make_rebar_slab(&*host, 0x3000_0000, 64 * 1024);
    let resolver = make_resolver_for_slab(slab, Arc::new(AtomicBool::new(true)));
    let origin_q: GuestAllocationOriginQueryCallback =
        Arc::new(|_| Some(GuestAllocationOrigin::XMemGraphics));

    // Interior-mutability setter API works through `Arc<D3D12RuntimeContext>`.
    ctx.set_rebar_resolver(Some(Arc::clone(&resolver)));
    ctx.set_allocation_origin_query(Some(Arc::clone(&origin_q)));
    assert!(ctx.rebar_resolver().is_some());
    assert!(ctx.allocation_origin_query().is_some());

    // Builder methods preserve callbacks across chained `with_*` calls.
    let ctx2 = D3D12RuntimeContext::new(host, sink, None)
        .with_rebar_resolver(resolver)
        .with_allocation_origin_query(origin_q)
        .with_guest_memory_pinner(Arc::new(AlwaysPinner));
    assert!(ctx2.rebar_resolver().is_some());
    assert!(ctx2.allocation_origin_query().is_some());

    assert_eq!(
        GuestAllocationOrigin::XMemGraphics.as_str(),
        "xmem_graphics"
    );
    assert_eq!(
        GuestAllocationOrigin::XMemVirtualAlloc.as_str(),
        "xmem_virtual_alloc"
    );
    assert_eq!(
        GuestAllocationOrigin::VirtualAlloc.as_str(),
        "virtual_alloc"
    );
    assert_eq!(
        GuestAllocationOrigin::XMemAllocDefault.as_str(),
        "xmem_alloc_default"
    );
    assert_eq!(GuestAllocationOrigin::MemPhysical.as_str(), "mem_physical");
    assert_eq!(GuestAllocationOrigin::Unknown.as_str(), "unknown");
}

#[test]
fn uma_auto_importer_hits_rebar_directly_and_bypasses_shadow_arena() {
    let host = Arc::new(RebarCountingHost::new());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let slab_size = 64 * 1024;
    let slab_va = 0x4000_0000usize;
    let slab = make_rebar_slab(&*host_dyn, slab_va, slab_size);
    let live = Arc::new(AtomicBool::new(true));
    let resolver = make_resolver_for_slab(slab, Arc::clone(&live));

    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let telemetry = Arc::new(RebarTelemetry::new());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host_dyn),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline))
        .with_rebar_telemetry(Arc::clone(&telemetry)),
    );

    let importer = UmaAutoImporter::new(
        Arc::clone(&host_dyn),
        Arc::clone(&buffer_addrs),
        None,
        None,
        true,
    )
    .with_active_host_imports(Arc::new(ActiveHostImportRegistry::default()))
    .with_rebar_resolver(Some(resolver))
    .with_rebar_telemetry(Arc::clone(&telemetry));

    // Direct hit at non-zero offset inside the ReBAR slab (even with no VA query or pinner!).
    let offset = 0x1000u64;
    let (buf_id, bda, rem, is_uma, is_rebar) = importer
        .resolve_or_auto_import_host_address_with_rebar_provenance(slab_va as u64 + offset, 256)
        .expect("rebar hit should succeed without import_host_buffer");
    assert_eq!(buf_id, slab.buffer_id);
    assert_eq!(bda, slab.gpu_bda + offset);
    assert_eq!(rem, slab_size as u64 - offset);
    assert!(!is_uma);
    assert!(is_rebar);
    assert_eq!(host.import_calls(), 0);
    assert_eq!(buffer_addrs.is_rebar_buffer(slab.buffer_id), true);
    assert_eq!(buffer_addrs.is_rebar_va(slab_va as u64 + offset), true);

    let snap = telemetry.snapshot();
    assert_eq!(snap.rebar_uma_direct_hits, 1);
    assert_eq!(snap.rebar_slabs_registered, 1);
    assert_eq!(snap.rebar_bytes_registered, slab_size as u64);

    // Second hit inside the same slab reuses registration without double-counting slab bytes.
    let (buf_id2, off2, va2) = importer
        .resolve_or_import_slab_with_va(slab_va as u64 + 0x2000, 512)
        .expect("rebar slab hit");
    assert_eq!(
        (buf_id2, off2, va2),
        (slab.buffer_id, 0x2000, slab_va as u64 + 0x2000)
    );
    let snap2 = telemetry.snapshot();
    assert_eq!(snap2.rebar_uma_direct_hits, 2);
    assert_eq!(snap2.rebar_slabs_registered, 1);
    assert_eq!(snap2.rebar_bytes_registered, slab_size as u64);

    // Guarded mutating PSB dispatch with ReBAR descriptor bypasses ShadowArena completely.
    let mut root = PhaseRootState::default();
    root.params.push(RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    });
    root.set_descriptor(0, bda, 256, false, false, Some(slab.buffer_id), None);
    root.mark_rebar_coherent(0);
    let (dec, bypasses) = diag_compute_psb_shadow_decision_with_rebar(
        true,
        false,
        true,
        1,
        false,
        false,
        &[],
        None,
        true,
        true,
        &root,
        Some(&shadow_arena),
    );
    assert!(matches!(dec, DiagComputePsbDecision::Admit { .. }));
    assert_eq!(bypasses, 1);
    telemetry.record_shadow_bypass(bypasses);
    assert!(!shadow_arena.has_any());
    assert_eq!(shadow_arena.origin_stats_snapshot().total_count(), 0);

    // Direct `ensure_shadow` on a ReBAR slab refuses to allocate a shadow and bumps bypass count.
    assert!(shadow_arena.ensure_shadow(slab.buffer_id).is_err());
    assert!(!shadow_arena.has_any());
    assert!(telemetry.snapshot().rebar_shadow_bypasses >= 2);

    // `unbounded_psb_bitcast` stays strictly fail-closed even on ReBAR descriptors.
    let (unguarded_dec, _) = diag_compute_psb_shadow_decision_with_rebar(
        true,
        true,
        true,
        1,
        false,
        false,
        &[],
        None,
        true,
        true,
        &root,
        Some(&shadow_arena),
    );
    assert!(matches!(
        unguarded_dec,
        DiagComputePsbDecision::Skip("unbounded_psb_bitcast")
    ));

    // Dropping `UmaAutoImporter` must NEVER destroy the allocator-owned ReBAR slab buffer.
    drop(importer);
    assert!(!host.was_destroyed(slab.buffer_id));
}

#[test]
fn create_placed_resource_x_aliases_rebar_and_drop_keeps_slab_alive() {
    let host = Arc::new(RebarCountingHost::new());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let slab_size = 64 * 1024;
    let slab_va = 0x5000_0000usize;
    let slab = make_rebar_slab(&*host_dyn, slab_va, slab_size);
    let creates_before = host.create_buffer_calls();
    let live = Arc::new(AtomicBool::new(true));
    let resolver = make_resolver_for_slab(slab, Arc::clone(&live));

    let dev = create_device_with_callbacks_and_origin_and_rebar(
        Arc::clone(&host_dyn),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(resolver),
        None,
        DeviceOrigin::Xbox,
    );

    let offset = 0x2000u64;
    let placed_va = slab_va as u64 + offset;
    let desc = make_buffer_desc(0x1000);
    let mut out_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid Xbox device, descriptor pointer, and writable output pointer.
    let hr = unsafe {
        dev_xbox_create_placed_resource_x(
            dev.as_void_ptr(),
            placed_va as usize,
            (&desc as *const D3D12_RESOURCE_DESC) as usize,
            D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
            0,
            0,
            (&mut out_ptr as *mut *mut c_void) as usize,
            0,
            0,
            0,
            0,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!out_ptr.is_null());
    assert_eq!(host.import_calls(), 0);
    assert_eq!(host.create_buffer_calls(), creates_before);

    let telemetry = dev.state.rebar_telemetry_snapshot();
    assert_eq!(telemetry.rebar_placed_alias_hits, 1);
    assert_eq!(telemetry.rebar_slabs_registered, 1);
    assert_eq!(telemetry.rebar_bytes_registered, slab_size as u64);

    // Offset BDA matches `slab.gpu_bda + offset`, and provenance is ReBAR (not UMA).
    let (res_id, res_bda, res_rem, is_uma, is_rebar) = dev
        .state
        .buffer_addrs
        .resolve_host_address_covering_with_rebar_provenance(&*host_dyn, placed_va, 0x1000)
        .expect("placed rebar VA resolves");
    assert_eq!(res_id, slab.buffer_id);
    assert_eq!(res_bda, slab.gpu_bda + offset);
    assert_eq!(res_rem, slab_size as u64 - offset);
    assert!(!is_uma);
    assert!(is_rebar);

    // `GetGPUVirtualAddress` returns the guest VA.
    // SAFETY: `out_ptr` is a valid freshly returned `ID3D12Resource`.
    let res = unsafe { ComPtr::<crate::resource::ID3D12Resource>::from_raw_owned(out_ptr.cast()) };
    assert_eq!(res.state.inner.gpu_address, placed_va);

    // Dropping the placed resource MUST NOT destroy `slab.buffer_id` or remove it from `buffer_addrs`.
    drop(res);
    assert!(!host.was_destroyed(slab.buffer_id));
    assert!(dev.state.buffer_addrs.is_rebar_buffer(slab.buffer_id));
    assert_eq!(
        dev.state.buffer_addrs.resolve_placed_remaining(placed_va),
        None
    );

    // Zero-UAF retirement helper removes from `buffer_addrs` and retires through `DeferredBufferReaper`.
    dev.state
        .rebar_retire_on_timeline(slab.buffer_id, slab_size as u64);
    assert!(!dev.state.buffer_addrs.is_rebar_buffer(slab.buffer_id));
    let _ = dev.state.deferred_buffer_reaper.reap_completed(&*host_dyn);
    assert!(host.was_destroyed(slab.buffer_id));
}

#[test]
fn rebar_bounds_safety_and_stale_eviction() {
    let host = Arc::new(RebarCountingHost::new());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let (_backing, slab_va) = make_aligned_backing(2 * 64 * 1024);
    let slab_size = 64 * 1024;
    let slab = make_rebar_slab(&*host_dyn, slab_va, slab_size);
    let live = Arc::new(AtomicBool::new(true));
    let resolver = make_resolver_for_slab(slab, Arc::clone(&live));
    let va_query = make_va_query_for_range(slab_va, 2 * 64 * 1024, false);

    let dev = create_device_with_callbacks_and_origin_and_rebar(
        Arc::clone(&host_dyn),
        None,
        Some(va_query),
        None,
        None,
        Some(Arc::new(AlwaysPinner)),
        None,
        None,
        None,
        Some(Arc::clone(&resolver)),
        None,
        DeviceOrigin::Xbox,
    );

    // First register the slab via a valid inside-bounds query.
    let ok_res = dev
        .state
        .uma_importer
        .resolve_or_import_slab_with_va(slab_va as u64, 4096);
    assert_eq!(ok_res, Some((slab.buffer_id, 0, slab_va as u64)));
    assert!(dev.state.buffer_addrs.is_rebar_buffer(slab.buffer_id));

    // Partial-outside-bounds request starting inside slab and spilling past `slab_va + slab_size`.
    let partial_va = (slab_va + slab_size - 0x1000) as u64;
    let desc = make_buffer_desc(0x2000);
    let mut out_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid Xbox device and descriptor.
    let hr = unsafe {
        dev_xbox_create_placed_resource_x(
            dev.as_void_ptr(),
            partial_va as usize,
            (&desc as *const D3D12_RESOURCE_DESC) as usize,
            D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
            0,
            0,
            (&mut out_ptr as *mut *mut c_void) as usize,
            0,
            0,
            0,
            0,
        )
    };
    assert_eq!(hr, S_OK);
    assert_eq!(
        dev.state.rebar_telemetry_snapshot().rebar_placed_alias_hits,
        0
    );
    // Partial-outside-bounds must NOT evict the still-live slab!
    assert!(dev.state.buffer_addrs.is_rebar_buffer(slab.buffer_id));
    // Clean up placed resource.
    // SAFETY: Returned valid COM object.
    let placed_res =
        unsafe { ComPtr::<crate::resource::ID3D12Resource>::from_raw_owned(out_ptr.cast()) };
    drop(placed_res);

    // Also verify `UmaAutoImporter::resolve_or_import_slab_with_va` does NOT alias partial overflow
    // as ReBAR and still leaves the live slab registered.
    let partial_uma = dev
        .state
        .uma_importer
        .resolve_or_import_slab_with_va(partial_va, 0x2000);
    assert_ne!(partial_uma.map(|(id, _, _)| id), Some(slab.buffer_id));
    assert!(dev.state.buffer_addrs.is_rebar_buffer(slab.buffer_id));

    // Now retire the slab in the resolver: next query must cleanly evict the stale ReBAR entry.
    live.store(false, Ordering::Release);
    let _ = dev
        .state
        .uma_importer
        .resolve_or_auto_import_buffer(slab_va as u64, 256);
    assert!(!dev.state.buffer_addrs.is_rebar_buffer(slab.buffer_id));
    assert!(!host.was_destroyed(slab.buffer_id));
}

#[test]
fn fallback_uma_and_shadow_arena_records_slab_origin_breakdown() {
    let host = Arc::new(RebarCountingHost::new());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let (_backing, aligned_va) = make_aligned_backing(64 * 1024);
    let va = aligned_va as u64;
    let va_query = make_va_query_for_range(aligned_va, 64 * 1024, false);
    let origin_q: GuestAllocationOriginQueryCallback =
        Arc::new(|_| Some(GuestAllocationOrigin::XMemGraphics));

    let dev = create_device_with_callbacks_and_origin_and_rebar(
        Arc::clone(&host_dyn),
        None,
        Some(va_query),
        None,
        None,
        Some(Arc::new(AlwaysPinner)),
        None,
        None,
        None,
        Some(Arc::new(|_, _| None)),
        Some(origin_q),
        DeviceOrigin::Xbox,
    );

    let (buf_id, _bda, _rem, is_uma, is_rebar) = dev
        .state
        .uma_importer
        .resolve_or_auto_import_host_address_with_rebar_provenance(va, 256)
        .expect("fallback UMA import succeeds");
    assert!(is_uma);
    assert!(!is_rebar);
    assert_eq!(host.import_calls(), 1);
    assert_eq!(
        dev.state.rebar_telemetry_snapshot().rebar_uma_direct_hits,
        0
    );

    let entry = dev
        .state
        .shadow_arena
        .ensure_shadow(buf_id)
        .expect("shadow slab created")
        .entry;
    let summary = dev.state.telemetry_summary();
    assert_eq!(summary.shadow_slabs_by_origin.xmem_graphics.count, 1);
    assert_eq!(
        summary.shadow_slabs_by_origin.xmem_graphics.bytes,
        entry.total_bytes
    );

    // Fallback when `allocation_origin_query` is absent: `is_physical == true` -> `mem_physical`.
    let phys_buf = make_rebar_slab(&*host_dyn, aligned_va, 4096).buffer_id;
    let phys_addrs = Arc::new(BufferAddressRegistry::default());
    phys_addrs.insert_uma_slab(va, 4096, phys_buf);
    let phys_timeline = Arc::new(DeviceTimeline::new());
    let phys_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(
        &phys_timeline,
    )));
    let phys_sa = ShadowArenaOwner::new(Arc::clone(&host_dyn), phys_addrs, phys_reaper)
        .with_device_timeline(phys_timeline)
        .with_guest_memory_hooks(
            Some(make_va_query_for_range(aligned_va, 64 * 1024, true)),
            None,
        );
    let phys_entry = phys_sa.ensure_shadow(phys_buf).expect("phys shadow").entry;
    let phys_snap = phys_sa.origin_stats_snapshot();
    assert_eq!(phys_snap.mem_physical.count, 1);
    assert_eq!(phys_snap.mem_physical.bytes, phys_entry.total_bytes);

    // Fallback when both callbacks are absent -> `unknown`.
    let unk_buf = make_rebar_slab(&*host_dyn, aligned_va, 4096).buffer_id;
    let unk_addrs = Arc::new(BufferAddressRegistry::default());
    unk_addrs.insert_uma_slab(va, 4096, unk_buf);
    let unk_timeline = Arc::new(DeviceTimeline::new());
    let unk_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(
        &unk_timeline,
    )));
    let unk_sa = ShadowArenaOwner::new(Arc::clone(&host_dyn), unk_addrs, unk_reaper)
        .with_device_timeline(unk_timeline);
    let unk_entry = unk_sa.ensure_shadow(unk_buf).expect("unk shadow").entry;
    let unk_snap = unk_sa.origin_stats_snapshot();
    assert_eq!(unk_snap.unknown.count, 1);
    assert_eq!(unk_snap.unknown.bytes, unk_entry.total_bytes);
}

#[test]
fn validate_rebar_slab_covers_rejects_invalid_and_partial_ranges() {
    let host = MockHost::new();
    let slab = make_rebar_slab(&host, 0x1000_0000, 0x1_0000);
    assert_eq!(
        validate_rebar_slab_covers(slab, 0x1000_0000, 0x1_0000),
        Some(0)
    );
    assert_eq!(
        validate_rebar_slab_covers(slab, 0x1000_4000, 0x2000),
        Some(0x4000)
    );
    assert_eq!(validate_rebar_slab_covers(slab, 0x0FFF_F000, 0x2000), None);
    assert_eq!(validate_rebar_slab_covers(slab, 0x1000_F000, 0x2000), None);
    assert_eq!(validate_rebar_slab_covers(slab, 0x1000_0000, 0), None);
    let mut bad = slab;
    bad.gpu_bda = 0;
    assert_eq!(validate_rebar_slab_covers(bad, 0x1000_0000, 256), None);
}

#[test]
fn compute_loop1_fails_closed_without_shadow_arena_and_two_phase_counts_bypass_once() {
    let host = Arc::new(RebarCountingHost::new());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let slab_size = 64 * 1024u64;
    let rebar_va = 0x6000_0000usize;
    let rebar_slab = make_rebar_slab(&*host_dyn, rebar_va, slab_size as usize);
    let uma_va = 0x6100_0000u64;
    let uma_buf = make_rebar_slab(&*host_dyn, uma_va as usize, slab_size as usize).buffer_id;
    let uma_bda = host_dyn.buffer_address(uma_buf).expect("uma bda");

    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    assert!(buffer_addrs.insert_rebar_slab(
        rebar_va as u64,
        slab_size,
        rebar_slab.buffer_id,
        rebar_slab.gpu_bda,
    ));
    buffer_addrs.insert_uma_slab(uma_va, slab_size, uma_buf);

    let telemetry = Arc::new(RebarTelemetry::new());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let rt_control = Arc::new(RtControlState::with_config(
        crate::rt_control::RtControlConfig::default(),
    ));
    rt_control.set_diag_psb_uma_mode(crate::rt_control::DiagPsbUmaMode::ShadowArena);
    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host_dyn),
            Arc::clone(&buffer_addrs),
            Arc::clone(&buf_reaper),
        )
        .with_device_timeline(Arc::clone(&timeline))
        .with_rebar_telemetry(Arc::clone(&telemetry)),
    );

    // 1. Loop 1 MUST fail closed when `shadow_arena` is `None` (even with `size != 0`).
    let mut rebar_only_root = PhaseRootState::default();
    rebar_only_root.params.push(RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    });
    rebar_only_root.set_descriptor(
        0,
        rebar_slab.gpu_bda,
        256,
        false,
        false,
        Some(rebar_slab.buffer_id),
        None,
    );
    rebar_only_root.mark_rebar_coherent(0);
    let (no_sa_dec, no_sa_bypasses) = diag_compute_psb_shadow_decision_with_rebar(
        true,
        false,
        true,
        1,
        false,
        false,
        &[],
        None,
        true,
        true,
        &rebar_only_root,
        None,
    );
    assert!(matches!(
        no_sa_dec,
        DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma")
    ));
    assert_eq!(no_sa_bypasses, 0);

    // 2. Two-phase admission with ReBAR param 0 + unshadowed UMA param 1 must count
    //    `rebar_shadow_bypasses` exactly once (not once in Phase 1 dry-run and once in Phase 2).
    let descriptors = Arc::new(DescriptorRegistry::new());
    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host_dyn),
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
    .expect("xbox cmdlist");
    cl.state.set_shadow_arena(Arc::clone(&shadow_arena));

    let rs_id = host_dyn
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 1,
                register_space: 0,
            },
        ]))
        .expect("root sig");
    let rs = Arc::new(OwnedRootSignature::new(
        Arc::clone(&host_dyn),
        rs_id,
        Arc::clone(&handle_reaper),
    ));
    let spirv: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 1, 0];
    let pso_id = host_dyn
        .create_compute_pipeline(&gantry_host_api::pipeline::ComputePipelineDesc::new(
            rs_id,
            gantry_host_api::pipeline::ShaderDesc::new(
                gantry_host_api::pipeline::ShaderStage::Compute,
                gantry_host_api::pipeline::ShaderCode::Spirv(&spirv),
                "main",
            ),
        ))
        .expect("compute pso");
    let pso = Arc::new(OwnedComputePipeline::new(
        Arc::clone(&host_dyn),
        pso_id,
        Arc::clone(&handle_reaper),
    ));

    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = 0b11;
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_root.params = vec![
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 1,
                register_space: 0,
            },
        ];
        rec.compute_root.set_descriptor(
            0,
            rebar_slab.gpu_bda,
            256,
            false,
            false,
            Some(rebar_slab.buffer_id),
            None,
        );
        rec.compute_root.mark_rebar_coherent(0);
        rec.compute_root
            .set_descriptor(1, uma_bda, 256, true, true, Some(uma_buf), None);
    }

    assert!(!shadow_arena.has_current_shadow(uma_buf));
    let rec = cl.state.recording.lock().unwrap();
    let admitted = crate::cmdlist::recording::admit_compute_psb_two_phase(
        &cl,
        rec,
        crate::rt_control::DiagPsbUmaMode::ShadowArena,
        1,
        1,
        1,
        crate::cmdlist::recording::SkippedCall::Dispatch {
            groups: [1, 1, 1],
            flags: None,
        },
    );
    assert!(admitted.is_some());
    assert!(shadow_arena.has_current_shadow(uma_buf));
    assert!(!shadow_arena.has_current_shadow(rebar_slab.buffer_id));
    assert_eq!(telemetry.snapshot().rebar_shadow_bypasses, 1);
    drop(admitted);

    // Second dispatch (now single-phase because `uma_buf` already has a shadow) increments by 1.
    let rec = cl.state.recording.lock().unwrap();
    let admitted2 = crate::cmdlist::recording::admit_compute_psb_two_phase(
        &cl,
        rec,
        crate::rt_control::DiagPsbUmaMode::ShadowArena,
        1,
        1,
        1,
        crate::cmdlist::recording::SkippedCall::Dispatch {
            groups: [1, 1, 1],
            flags: None,
        },
    );
    assert!(admitted2.is_some());
    assert_eq!(telemetry.snapshot().rebar_shadow_bypasses, 2);
}
