use std::cell::Cell;

use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{DescriptorCopy, DescriptorHeapDesc, DescriptorRange};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::error::{GpuError, GpuResult};
use gantry_host_api::handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, RootSignatureDesc,
};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use super::*;
use crate::heap::ID3D12DescriptorHeap;
use crate::placement::PlacementBacking;
use crate::types::D3D12_DESCRIPTOR_HEAP_FLAG_NONE;

thread_local! {
    /// While set, forwarding hosts refuse every memory heap on this thread and count the calls.
    static REFUSED_HEAPS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

fn count_refused_heap() -> GpuResult<()> {
    REFUSED_HEAPS.with(|refused| match refused.get() {
        Some(calls) => {
            refused.set(Some(calls + 1));
            Err(GpuError::OutOfMemory)
        }
        None => Ok(()),
    })
}

macro_rules! forward_hostgpu_rest {
    () => {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }

        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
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

        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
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

        fn create_graphics_pipeline_ex(
            &self,
            desc: &GraphicsPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline_ex(desc)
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

        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            count_refused_heap()?;
            self.inner.create_heap(desc)
        }

        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }

        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
    };
}

mod arriving_levels;
mod cold_compute_prewarm;
mod heapless_submit;
mod inline_srv_upload;
mod inline_texture_eviction;
mod nothing_left_behind;
mod rtas_srv;
mod uav_dimensions;
mod xbox_view_unknown_format;

struct ProxyHost {
    inner: MockHost,
    features: Features,
    created_heaps: Mutex<Vec<DescriptorHeapDesc>>,
    destroyed_heaps: Mutex<Vec<DescriptorHeapId>>,
    fail_create_heap: Mutex<Option<GpuError>>,
    fail_create_root_signature: Mutex<Option<GpuError>>,
}

impl ProxyHost {
    fn new() -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.max_descriptor_heap_size = 1 << 24;
        Self {
            inner,
            features,
            created_heaps: Mutex::new(Vec::new()),
            destroyed_heaps: Mutex::new(Vec::new()),
            fail_create_heap: Mutex::new(None),
            fail_create_root_signature: Mutex::new(None),
        }
    }

    fn set_fail_create_heap(&self, error: Option<GpuError>) {
        *self.fail_create_heap.lock().unwrap() = error;
    }

    fn set_fail_create_root_signature(&self, error: Option<GpuError>) {
        *self.fail_create_root_signature.lock().unwrap() = error;
    }

    fn created_heaps(&self) -> Vec<DescriptorHeapDesc> {
        self.created_heaps.lock().unwrap().clone()
    }

    fn destroyed_heaps(&self) -> Vec<DescriptorHeapId> {
        self.destroyed_heaps.lock().unwrap().clone()
    }
}

impl HostGpu for ProxyHost {
    forward_hostgpu_rest!();

    fn features(&self) -> &Features {
        &self.features
    }

    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        if let Some(error) = *self.fail_create_root_signature.lock().unwrap() {
            return Err(error);
        }
        self.inner.create_root_signature(desc)
    }

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        self.inner.destroy_buffer(buffer);
    }

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }

    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture);
    }

    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }

    fn destroy_texture_view(&self, view: TextureViewId) {
        self.inner.destroy_texture_view(view);
    }

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        crate::heap::record_test_alloc_event("host-create");
        self.created_heaps.lock().unwrap().push(*desc);
        if let Some(error) = *self.fail_create_heap.lock().unwrap() {
            return Err(error);
        }
        self.inner.create_descriptor_heap(desc)
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        crate::heap::record_test_alloc_event("host-destroy");
        self.destroyed_heaps.lock().unwrap().push(heap);
        self.inner.destroy_descriptor_heap(heap);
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

    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }

    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }

    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }

    fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissor)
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
}

fn make_test_device(host: &Arc<ProxyHost>) -> ComPtr<ID3D12Device> {
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    create_device(host_dyn)
}

fn valid_desc(count: u32) -> D3D12_DESCRIPTOR_HEAP_DESC {
    D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: count,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    }
}

fn heap_cpu_handle(heap: *mut c_void) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    // SAFETY: `heap` is a live `ID3D12DescriptorHeap` COM pointer.
    let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
    unsafe { ((*obj.vtbl).get_cpu_handle)(heap) }
}

fn release_heap(heap: *mut c_void) -> u32 {
    // SAFETY: `heap` is a live `ID3D12DescriptorHeap` COM pointer.
    let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
    unsafe { ((*obj.vtbl).unknown.release)(heap) }
}

fn create_injected_real<R, V>(
    dev: &ComPtr<ID3D12Device>,
    desc: &D3D12_DESCRIPTOR_HEAP_DESC,
    riid: Option<&GUID>,
    read_extension: R,
    validate_range: V,
) -> (HRESULT, *mut c_void, Option<GUID>, &'static str)
where
    R: FnOnce(*const D3D12_DESCRIPTOR_HEAP_DESC) -> Option<DescriptorPlacementExtension>,
    V: FnOnce(usize, usize) -> bool,
{
    let mut out: *mut c_void = std::ptr::null_mut();
    let mut desc_out = None;
    let mut riid_out = None;
    let (hr, label) = create_descriptor_heap_inner_with_probe(
        dev.as_void_ptr(),
        desc as *const D3D12_DESCRIPTOR_HEAP_DESC,
        riid.map_or(std::ptr::null(), |guid| guid as *const GUID),
        &mut out,
        &mut desc_out,
        &mut riid_out,
        read_extension,
        validate_range,
    );
    (hr, out, riid_out, label)
}

#[test]
fn validate_descriptor_heap_desc_boundaries() {
    let at_cap = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: MAX_DESCRIPTOR_HEAP_DESCRIPTORS,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    assert_eq!(validate_descriptor_heap_desc(&at_cap), S_OK);
    for count in [MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1, u32::MAX] {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            num_descriptors: count,
            ..at_cap
        };
        assert_eq!(validate_descriptor_heap_desc(&desc), E_OUTOFMEMORY);
    }
    let zero = D3D12_DESCRIPTOR_HEAP_DESC {
        num_descriptors: 0,
        ..at_cap
    };
    assert_eq!(validate_descriptor_heap_desc(&zero), E_INVALIDARG);
}

#[test]
fn injected_absent_and_ignored_extension_shapes_create_unplaced_heap() {
    let host = Arc::new(ProxyHost::new());
    let dev = make_test_device(&host);
    let base = 0x2000_0400u64;
    let required = 4 * DESCRIPTOR_HANDLE_INCREMENT as u64;
    let extensions = [
        None,
        Some(DescriptorPlacementExtension {
            address: 0,
            size: 0,
        }),
        Some(DescriptorPlacementExtension {
            address: base,
            size: 0,
        }),
        Some(DescriptorPlacementExtension {
            address: 0,
            size: required,
        }),
        Some(DescriptorPlacementExtension {
            address: base,
            size: required - 32,
        }),
        Some(DescriptorPlacementExtension {
            address: base,
            size: required + 32,
        }),
    ];
    for ext in extensions {
        let probe_calls = Cell::new(0);
        let validator_calls = Cell::new(0);
        crate::heap::take_test_alloc_events();
        let (hr, out, _, label) = create_injected_real(
            &dev,
            &valid_desc(4),
            None,
            |_| {
                probe_calls.set(probe_calls.get() + 1);
                ext
            },
            |_, _| {
                validator_calls.set(validator_calls.get() + 1);
                true
            },
        );
        assert_eq!(hr, S_OK, "ext={ext:?}");
        assert!(!out.is_null());
        assert_eq!(label, "host-cbv-srv-uav");
        assert_eq!(probe_calls.get(), 1);
        assert_eq!(validator_calls.get(), 0);
        assert_eq!(
            crate::heap::take_test_alloc_events(),
            vec!["host-create", "storage-alloc", "mirror-alloc"]
        );
        let cpu = heap_cpu_handle(out);
        assert_ne!(cpu.ptr, 0);
        assert_ne!(cpu.ptr as u64, base);
        let resolved = dev
            .state
            .descriptors
            .resolve_cpu_handle(cpu)
            .expect("unplaced base resolves");
        assert!(!resolved.entry.is_placed());
        assert_eq!(resolved.entry.cpu_base(), cpu.ptr);
        assert_eq!(
            resolved.entry.cpu_range(),
            Some((cpu.ptr, required as usize))
        );
        assert_eq!(release_heap(out), 0);
    }
    assert_eq!(host.created_heaps().len(), 6);
    assert!(host.destroyed_heaps().is_empty());
    drop(dev);
    assert_eq!(host.destroyed_heaps().len(), 6);
}

#[test]
fn injected_valid_placement_uses_guest_base_host_first_and_no_slot_storage() {
    let host = Arc::new(ProxyHost::new());
    let dev = make_test_device(&host);
    let address = 0x2000_0400u64;
    let required = 4 * DESCRIPTOR_HANDLE_INCREMENT as u64;
    let probe_calls = Cell::new(0);
    let seen = Cell::new((0usize, 0usize));
    crate::heap::take_test_alloc_events();
    let (hr, out, _, label) = create_injected_real(
        &dev,
        &valid_desc(4),
        None,
        |_| {
            probe_calls.set(probe_calls.get() + 1);
            Some(DescriptorPlacementExtension {
                address,
                size: required,
            })
        },
        |addr, len| {
            seen.set((addr, len));
            true
        },
    );
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    assert_eq!(label, "placed-cbv-srv-uav");
    assert_eq!(probe_calls.get(), 1);
    assert_eq!(seen.get(), (address as usize, required as usize));
    assert_eq!(
        crate::heap::take_test_alloc_events(),
        vec!["host-create", "mirror-alloc"]
    );
    let created = host.created_heaps();
    assert_eq!(created.len(), 1);
    assert_eq!(created[0].kind, DescriptorKind::ShaderResourceView);
    assert_eq!(created[0].count, 4);
    assert!(created[0].shader_visible);
    assert!(host.destroyed_heaps().is_empty());

    let cpu = heap_cpu_handle(out);
    assert_eq!(cpu.ptr as u64, address);
    let resolved = dev
        .state
        .descriptors
        .resolve_cpu_handle(cpu)
        .expect("placement base resolves");
    assert_eq!(resolved.slot, 0);
    assert!(resolved.entry.is_placed());
    assert_eq!(resolved.entry.cpu_base() as u64, address);
    assert_eq!(
        resolved.entry.cpu_range(),
        Some((address as usize, required as usize))
    );
    assert_eq!(resolved.entry.slots.read().unwrap().len(), 4);
    assert!(resolved.entry.host_heap.is_some());
    assert_eq!(release_heap(out), 0);
    assert!(host.destroyed_heaps().is_empty());
    assert!(dev.state.descriptors.resolve_cpu_handle(cpu).is_none());
    drop(resolved);
    drop(dev);
    assert_eq!(host.destroyed_heaps().len(), 1);
}

#[test]
fn injected_placed_labels_for_all_heap_types_and_sampler_host_kind() {
    let cases = [
        (
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            1u64,
            "placed-cbv-srv-uav",
            true,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            2u64,
            "placed-sampler",
            true,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            3u64,
            "placed-cpu-only",
            false,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            4u64,
            "placed-cpu-only",
            false,
        ),
    ];
    for (ty, flags, offset, expected_label, expects_host) in cases {
        let host = Arc::new(ProxyHost::new());
        let dev = make_test_device(&host);
        let address = 0x2100_0000u64 + offset * 0x1000;
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty,
            num_descriptors: 2,
            flags,
            node_mask: 0,
        };
        crate::heap::take_test_alloc_events();
        let (hr, out, _, label) = create_injected_real(
            &dev,
            &desc,
            None,
            |_| Some(DescriptorPlacementExtension { address, size: 64 }),
            |_, _| true,
        );
        assert_eq!(hr, S_OK, "ty={ty}");
        assert_eq!(label, expected_label);
        if expects_host {
            assert_eq!(
                crate::heap::take_test_alloc_events(),
                vec!["host-create", "mirror-alloc"]
            );
            assert_eq!(host.created_heaps().len(), 1);
            if ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
                assert_eq!(host.created_heaps()[0].kind, DescriptorKind::Sampler);
            }
        } else {
            assert_eq!(crate::heap::take_test_alloc_events(), vec!["mirror-alloc"]);
            assert!(host.created_heaps().is_empty());
        }
        let cpu = heap_cpu_handle(out);
        assert_eq!(cpu.ptr as u64, address);
        let resolved = dev
            .state
            .descriptors
            .resolve_cpu_handle(cpu)
            .expect("placed base resolves");
        assert!(resolved.entry.is_placed());
        assert_eq!(release_heap(out), 0);
        assert!(host.destroyed_heaps().len() <= 1);
    }
}

#[test]
fn injected_invalid_placement_rejections_precede_host_and_allocation() {
    let host = Arc::new(ProxyHost::new());
    let dev = make_test_device(&host);
    let desc = valid_desc(4);
    let required = 4 * DESCRIPTOR_HANDLE_INCREMENT as u64;
    let address = 0x2000_0400u64;

    // Misaligned address: validator not called, no host/alloc.
    let validator_calls = Cell::new(0);
    crate::heap::take_test_alloc_events();
    let (hr, out, _, label) = create_injected_real(
        &dev,
        &desc,
        None,
        |_| {
            Some(DescriptorPlacementExtension {
                address: address + 16,
                size: required,
            })
        },
        |_, _| {
            validator_calls.set(validator_calls.get() + 1);
            true
        },
    );
    assert_eq!(hr, E_INVALIDARG);
    assert!(out.is_null());
    assert_eq!(label, "none");
    assert_eq!(validator_calls.get(), 0);
    assert!(host.created_heaps().is_empty());
    assert!(crate::heap::take_test_alloc_events().is_empty());

    // Overflow / out-of-range address: validator not called.
    let validator_calls = Cell::new(0);
    let (hr, out, _, label) = create_injected_real(
        &dev,
        &desc,
        None,
        |_| {
            Some(DescriptorPlacementExtension {
                address: u64::MAX - 31,
                size: required,
            })
        },
        |_, _| {
            validator_calls.set(validator_calls.get() + 1);
            true
        },
    );
    assert_eq!(hr, E_INVALIDARG);
    assert!(out.is_null());
    assert_eq!(label, "none");
    assert_eq!(validator_calls.get(), 0);
    assert!(host.created_heaps().is_empty());
    assert!(crate::heap::take_test_alloc_events().is_empty());

    // Range validator false: called once with exact range, no host/alloc/registry entry.
    let validator_calls = Cell::new(0);
    let seen = Cell::new((0usize, 0usize));
    let (hr, out, _, label) = create_injected_real(
        &dev,
        &desc,
        None,
        |_| {
            Some(DescriptorPlacementExtension {
                address,
                size: required,
            })
        },
        |addr, len| {
            validator_calls.set(validator_calls.get() + 1);
            seen.set((addr, len));
            false
        },
    );
    assert_eq!(hr, E_INVALIDARG);
    assert!(out.is_null());
    assert_eq!(label, "none");
    assert_eq!(validator_calls.get(), 1);
    assert_eq!(seen.get(), (address as usize, required as usize));
    assert!(host.created_heaps().is_empty());
    assert!(crate::heap::take_test_alloc_events().is_empty());
    assert!(
        dev.state
            .descriptors
            .cpu_range_available(address as usize, required as usize)
    );
    assert!(
        dev.state
            .descriptors
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: address as usize
            })
            .is_none()
    );
}

#[test]
fn injected_invalid_descriptor_and_capability_paths_never_probe_or_allocate() {
    let host = Arc::new(ProxyHost::new());
    let dev = make_test_device(&host);
    let invalid = [
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 0,
                flags: 1,
                node_mask: 0,
            },
            E_INVALIDARG,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1,
                flags: 1,
                node_mask: 0,
            },
            E_OUTOFMEMORY,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 4,
                flags: 0x2,
                node_mask: 0,
            },
            E_INVALIDARG,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: 99,
                num_descriptors: 4,
                flags: 0,
                node_mask: 0,
            },
            E_INVALIDARG,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            E_INVALIDARG,
        ),
    ];
    for (desc, expected) in invalid {
        let probe_calls = Cell::new(0);
        let validator_calls = Cell::new(0);
        let (hr, out, _, label) = create_injected_real(
            &dev,
            &desc,
            None,
            |_| {
                probe_calls.set(probe_calls.get() + 1);
                Some(DescriptorPlacementExtension {
                    address: 0x2000_0400,
                    size: 128,
                })
            },
            |_, _| {
                validator_calls.set(validator_calls.get() + 1);
                true
            },
        );
        assert_eq!(hr, expected);
        assert!(out.is_null());
        assert_eq!(label, "none");
        assert_eq!(probe_calls.get(), 0);
        assert_eq!(validator_calls.get(), 0);

        // Capability path (ppvHeap == NULL) also never probes or allocates.
        let mut desc_out = None;
        let mut riid_out = None;
        let bogus_riid = crate::com::IID_ID3D12DESCRIPTOR_HEAP;
        let (hr, label) = create_descriptor_heap_inner_with_probe(
            dev.as_void_ptr(),
            &desc as *const _,
            &bogus_riid as *const GUID,
            std::ptr::null_mut(),
            &mut desc_out,
            &mut riid_out,
            |_| {
                probe_calls.set(probe_calls.get() + 1);
                None
            },
            |_, _| {
                validator_calls.set(validator_calls.get() + 1);
                true
            },
        );
        assert_eq!(hr, expected);
        assert_eq!(label, "none");
        assert_eq!(probe_calls.get(), 0);
        assert_eq!(validator_calls.get(), 0);
        assert!(desc_out.is_some());
        assert!(riid_out.is_none());
    }
    assert!(host.created_heaps().is_empty());
    assert!(crate::heap::take_test_alloc_events().is_empty());

    // Valid capability probe with a valid-looking extension never probes, reads riid,
    // creates a host heap, allocates storage, or registers a placement.
    let desc = valid_desc(4);
    let probe_calls = Cell::new(0);
    let validator_calls = Cell::new(0);
    let mut desc_out = None;
    let mut riid_out = None;
    let bogus_riid = crate::com::IID_ID3D12DESCRIPTOR_HEAP;
    let (hr, label) = create_descriptor_heap_inner_with_probe(
        dev.as_void_ptr(),
        &desc as *const _,
        &bogus_riid as *const GUID,
        std::ptr::null_mut(),
        &mut desc_out,
        &mut riid_out,
        |_| {
            probe_calls.set(probe_calls.get() + 1);
            Some(DescriptorPlacementExtension {
                address: 0x2000_0400,
                size: 128,
            })
        },
        |_, _| {
            validator_calls.set(validator_calls.get() + 1);
            true
        },
    );
    assert_eq!(hr, S_FALSE);
    assert_eq!(label, "none");
    assert_eq!(desc_out, Some(desc));
    assert!(riid_out.is_none());
    assert_eq!(probe_calls.get(), 0);
    assert_eq!(validator_calls.get(), 0);
    assert!(host.created_heaps().is_empty());
    assert!(crate::heap::take_test_alloc_events().is_empty());
    assert!(
        dev.state
            .descriptors
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x2000_0400 })
            .is_none()
    );
}

#[test]
fn injected_host_failure_maps_and_skips_local_allocation() {
    let host = Arc::new(ProxyHost::new());
    let dev = make_test_device(&host);
    let desc = valid_desc(4);
    let address = 0x2000_0400u64;
    for (error, expected) in [
        (GpuError::OutOfMemory, E_OUTOFMEMORY),
        (GpuError::Unsupported("synthetic host failure"), E_FAIL),
    ] {
        host.set_fail_create_heap(Some(error));
        crate::heap::take_test_alloc_events();
        let (hr, out, _, label) = create_injected_real(
            &dev,
            &desc,
            None,
            |_| Some(DescriptorPlacementExtension { address, size: 128 }),
            |_, _| true,
        );
        assert_eq!(hr, expected);
        assert!(out.is_null());
        assert_eq!(label, "none");
        // Host creation was attempted before any local allocation; nothing was leaked.
        assert_eq!(crate::heap::take_test_alloc_events(), vec!["host-create"]);
        assert!(host.destroyed_heaps().is_empty());
        assert!(
            dev.state
                .descriptors
                .cpu_range_available(address as usize, 128)
        );
    }
    host.set_fail_create_heap(None);
    crate::heap::take_test_alloc_events();
    let (hr, out, _, label) = create_injected_real(
        &dev,
        &desc,
        None,
        |_| Some(DescriptorPlacementExtension { address, size: 128 }),
        |_, _| true,
    );
    assert_eq!(hr, S_OK);
    assert_eq!(label, "placed-cbv-srv-uav");
    assert_eq!(
        crate::heap::take_test_alloc_events(),
        vec!["host-create", "mirror-alloc"]
    );
    assert_eq!(heap_cpu_handle(out).ptr as u64, address);
    assert_eq!(release_heap(out), 0);
    assert!(host.destroyed_heaps().is_empty());
    drop(dev);
    assert_eq!(host.destroyed_heaps().len(), 1);
}

#[test]
fn injected_registry_id_exhaustion_and_overlap_cleanup_destroy_host_once() {
    let host = Arc::new(ProxyHost::new());
    let dev = make_test_device(&host);
    let desc = valid_desc(4);
    let address = 0x2000_0400u64;

    // ID exhaustion after host creation destroys the host heap exactly once and maps to
    // E_OUTOFMEMORY without leaving a registry entry.
    dev.state.descriptors.set_next_id_for_test(u32::MAX);
    crate::heap::take_test_alloc_events();
    let (hr, out, _, label) = create_injected_real(
        &dev,
        &desc,
        None,
        |_| Some(DescriptorPlacementExtension { address, size: 128 }),
        |_, _| true,
    );
    assert_eq!(hr, E_OUTOFMEMORY);
    assert!(out.is_null());
    assert_eq!(label, "none");
    assert_eq!(host.created_heaps().len(), 1);
    assert_eq!(host.destroyed_heaps().len(), 1);
    assert_eq!(
        crate::heap::take_test_alloc_events(),
        vec!["host-create", "mirror-alloc", "host-destroy"]
    );
    assert!(
        dev.state
            .descriptors
            .cpu_range_available(address as usize, 128)
    );
    dev.state.descriptors.set_next_id_for_test(1);

    // Authoritative overlap conflict after host creation (modeling a race winner) destroys
    // the loser's host heap once, drops the pending entry, and leaves the live entry intact.
    let registry = Arc::new(DescriptorRegistry::new());
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let first_host_id = host
        .inner
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .expect("first host heap");
    let first_backing = HeapCpuBacking::Placed(PlacementBacking {
        address: address as usize,
        byte_len: 128,
    });
    let first = new_descriptor_heap(
        Arc::clone(&dyn_host),
        Arc::clone(&registry),
        desc,
        Some(first_host_id),
        first_backing,
        try_alloc_descriptor_heap_mirror(4).expect("first mirror"),
    )
    .expect("first placed heap registers");
    assert!(registry.get(1).is_some());

    let loser_host_id = host
        .inner
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .expect("loser host heap");
    let loser_mirror = try_alloc_descriptor_heap_mirror(4).expect("loser mirror");
    crate::heap::take_test_alloc_events();
    let loser_result = new_descriptor_heap(
        Arc::clone(&dyn_host),
        Arc::clone(&registry),
        desc,
        Some(loser_host_id),
        HeapCpuBacking::Placed(PlacementBacking {
            address: address as usize,
            byte_len: 128,
        }),
        loser_mirror,
    );
    assert!(matches!(
        loser_result,
        Err(RegistryInsertError::RangeConflict)
    ));
    assert_eq!(crate::heap::take_test_alloc_events(), vec!["host-destroy"]);
    let destroyed = host.destroyed_heaps();
    assert_eq!(destroyed.len(), 2);
    assert_eq!(*destroyed.last().unwrap(), loser_host_id);
    assert!(registry.get(1).is_some());
    let resolved = registry
        .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: address as usize,
        })
        .expect("winner still resolves");
    assert_eq!(resolved.heap_id, 1);
    drop(resolved);
    drop(first);
    assert_eq!(host.destroyed_heaps().len(), 3);
    assert_eq!(*host.destroyed_heaps().last().unwrap(), first_host_id);
    assert!(registry.get(1).is_none());
    assert!(
        registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: address as usize
            })
            .is_none()
    );
}

#[test]
fn gpu_execution_milestones_record_all_call_sites_end_to_end() {
    // The counters are the process's, and any test that submits a list moves them.
    let name = "gpu_execution_milestones_record_all_call_sites_end_to_end";
    if ran_alone(&format!("{}::{name}", module_path!())) {
        return;
    }
    use std::sync::atomic::AtomicBool;

    use crate::com::{IID_ID3D12PIPELINE_STATE, IID_IDXGI_SWAP_CHAIN3};
    use crate::dxgi::{DXGI_SWAP_CHAIN_DESC1, FrameSink, IDXGISwapChain3, create_dxgi_factory4};
    use crate::queue::new_command_queue;
    use crate::root_sig::new_root_signature;
    use crate::shader::SPIRV_MAGIC;
    use crate::types::{
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D12_COMMAND_LIST_TYPE_DIRECT,
        D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
        D3D12_INDEX_BUFFER_VIEW, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_SHADER_BYTECODE, DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R16_UINT, DXGI_SAMPLE_DESC,
    };

    struct MilestoneHost {
        inner: MockHost,
        fail_submit: AtomicBool,
    }

    impl HostGpu for MilestoneHost {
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
        fn create_graphics_pipeline_ex(
            &self,
            desc: &GraphicsPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline_ex(desc)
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
        fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissor)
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
            if self.fail_submit.load(Ordering::Acquire) {
                return Err(GpuError::DeviceLost);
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
        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            self.inner.create_heap(desc)
        }
        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }
        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
        fn create_placed_texture(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &TextureDesc,
        ) -> GpuResult<TextureId> {
            self.inner.create_placed_texture(heap, offset, desc)
        }
    }

    let host = Arc::new(MilestoneHost {
        inner: MockHost::new(),
        fail_submit: AtomicBool::new(false),
    });
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let dev = create_device(Arc::clone(&dyn_host));
    let rs_id = dyn_host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root sig");
    let rs = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());

    let spirv_words: [u32; 5] = [SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
    let mut spirv_bytes = Vec::with_capacity(20);
    for w in spirv_words {
        spirv_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let bad_shader = [0xFFu8; 2];

    let _milestone_guard = GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    // Other tests add to the process's counters at the same time, so this one is counted on
    // this thread, where each of its calls is recorded.
    let own_before = crate::trace::snapshot_thread_milestones();

    // 1. Compute PSO: 1 success, 1 malformed failure.
    let cs_ok = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: rs.as_ptr() as *mut c_void,
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
            byte_length: spirv_bytes.len(),
        },
        node_mask: 0,
        cached_pso: std::ptr::null(),
        cached_pso_size: 0,
        flags: 0,
    };
    let mut cs_out: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_create_compute_pipeline_state(
                dev.as_ptr() as *mut c_void,
                &cs_ok,
                &IID_ID3D12PIPELINE_STATE,
                &mut cs_out,
            )
        },
        S_OK
    );
    assert!(!cs_out.is_null());

    let cs_bad = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: bad_shader.as_ptr() as *const c_void,
            byte_length: bad_shader.len(),
        },
        ..cs_ok
    };
    let mut bad_out: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_create_compute_pipeline_state(
                dev.as_ptr() as *mut c_void,
                &cs_bad,
                &IID_ID3D12PIPELINE_STATE,
                &mut bad_out,
            )
        },
        E_FAIL
    );

    // 2. Graphics PSO: 1 success, 1 malformed VS failure, 1 malformed PS failure.
    let mut gfx_ok: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
    gfx_ok.root_signature = rs.as_ptr() as *mut c_void;
    gfx_ok.vs = D3D12_SHADER_BYTECODE {
        shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
        byte_length: spirv_bytes.len(),
    };
    gfx_ok.ps = D3D12_SHADER_BYTECODE {
        shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
        byte_length: spirv_bytes.len(),
    };
    gfx_ok.num_render_targets = 1;
    gfx_ok.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    gfx_ok.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    gfx_ok.sample_desc = DXGI_SAMPLE_DESC {
        count: 1,
        quality: 0,
    };
    let mut gfx_out: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_create_graphics_pipeline_state(
                dev.as_ptr() as *mut c_void,
                &gfx_ok,
                &IID_ID3D12PIPELINE_STATE,
                &mut gfx_out,
            )
        },
        S_OK
    );
    assert!(!gfx_out.is_null());

    let mut gfx_bad_vs = gfx_ok;
    gfx_bad_vs.vs = D3D12_SHADER_BYTECODE {
        shader_bytecode: bad_shader.as_ptr() as *const c_void,
        byte_length: bad_shader.len(),
    };
    assert_eq!(
        unsafe {
            dev_create_graphics_pipeline_state(
                dev.as_ptr() as *mut c_void,
                &gfx_bad_vs,
                &IID_ID3D12PIPELINE_STATE,
                &mut bad_out,
            )
        },
        E_FAIL
    );

    let mut gfx_bad_ps = gfx_ok;
    gfx_bad_ps.ps = D3D12_SHADER_BYTECODE {
        shader_bytecode: bad_shader.as_ptr() as *const c_void,
        byte_length: bad_shader.len(),
    };
    assert_eq!(
        unsafe {
            dev_create_graphics_pipeline_state(
                dev.as_ptr() as *mut c_void,
                &gfx_bad_ps,
                &IID_ID3D12PIPELINE_STATE,
                &mut bad_out,
            )
        },
        E_FAIL
    );

    // Create 2x2 RGBA8 render target texture (reused for RTV binding and present_resource tests).
    let tex_desc = TextureDesc::texture_2d(
        2,
        2,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            copy_source: true,
            copy_dest: true,
            render_target: true,
            ..TextureUsage::default()
        },
    );
    let tex_id = dyn_host.create_texture(&tex_desc).expect("present texture");
    let default_props = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let res = new_resource(
        Arc::clone(&dyn_host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            2,
            2,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        default_props,
        0,
        MemoryClass::Device,
        0,
        &dev.state.upload_tracker,
    );
    let rtv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 1,
        flags: 0,
        node_mask: 0,
    };
    let (rtv_storage, rtv_mirror) = try_alloc_descriptor_heap_storage(1).expect("rtv storage");
    let rtv_heap = new_descriptor_heap(
        Arc::clone(&dyn_host),
        Arc::clone(&dev.state.descriptors),
        rtv_heap_desc,
        None,
        HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(rtv_storage)),
        rtv_mirror,
    )
    .expect("rtv heap");
    let rtv_handle =
        unsafe { ((*(*rtv_heap.as_ptr()).vtbl).get_cpu_handle)(rtv_heap.as_ptr() as *mut c_void) };
    unsafe {
        dev_create_render_target_view(
            dev.as_ptr() as *mut c_void,
            res.as_ptr() as *mut c_void,
            std::ptr::null(),
            rtv_handle,
        );
    }
    let idx_buf = dyn_host
        .create_buffer(&BufferDesc::new(
            16,
            BufferUsage {
                index: true,
                ..BufferUsage::default()
            },
        ))
        .expect("index buffer");
    let idx_addr = 0x1000_0000u64;
    dev.state.buffer_addrs.insert(idx_addr, 16, idx_buf);
    let ibv = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: idx_addr,
        size_in_bytes: 16,
        format: DXGI_FORMAT_R16_UINT,
    };

    // 3. Command list DrawInstanced, DrawIndexedInstanced, Dispatch + ExecuteCommandLists (ok & fail).
    let cl = new_command_list(
        Arc::clone(&dyn_host),
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cmdlist");
    let queue_desc = D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let queue = new_command_queue(
        Arc::clone(&dyn_host),
        Arc::clone(&dev.state.upload_tracker),
        queue_desc,
    );
    unsafe {
        let vtbl = &*(*cl.as_ptr()).vtbl;
        let raw_cl = cl.as_ptr() as *mut c_void;
        (vtbl.om_set_render_targets)(raw_cl, 1, &rtv_handle, 0, std::ptr::null());
        (vtbl.ia_set_primitive_topology)(raw_cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        (vtbl.ia_set_index_buffer)(raw_cl, &ibv);
        (vtbl.set_pipeline_state)(raw_cl, gfx_out);
        (vtbl.draw_instanced)(raw_cl, 3, 1, 0, 0);
        (vtbl.draw_indexed_instanced)(raw_cl, 3, 1, 0, 0, 0);
        (vtbl.set_pipeline_state)(raw_cl, cs_out);
        (vtbl.dispatch)(raw_cl, 1, 1, 1);
        assert_eq!((vtbl.close)(raw_cl), S_OK);

        let q_vtbl = &*(*queue.as_ptr()).vtbl;
        let raw_q = queue.as_ptr() as *mut c_void;
        let list_ptrs = [raw_cl];
        (q_vtbl.execute_command_lists)(raw_q, 1, list_ptrs.as_ptr());

        // Second submission fails on host queue -> command_list_submissions increments,
        // completed_gpu_submissions does NOT.
        let allocator = new_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert_eq!(
            (vtbl.reset)(
                raw_cl,
                allocator.as_ptr() as *mut c_void,
                std::ptr::null_mut()
            ),
            S_OK
        );
        (vtbl.set_pipeline_state)(raw_cl, cs_out);
        (vtbl.dispatch)(raw_cl, 2, 1, 1);
        assert_eq!((vtbl.close)(raw_cl), S_OK);
        host.fail_submit.store(true, Ordering::Release);
        (q_vtbl.execute_command_lists)(raw_q, 1, list_ptrs.as_ptr());
        host.fail_submit.store(false, Ordering::Release);

        let cs_obj = ID3D12PipelineState::from_raw(cs_out).unwrap();
        ((*cs_obj.vtbl).unknown.release)(cs_out);
        let gfx_obj = ID3D12PipelineState::from_raw(gfx_out).unwrap();
        ((*gfx_obj.vtbl).unknown.release)(gfx_out);
    }

    // 4. CommandQueueState::present_resource (headless ok, published ok, invalid err).
    let buf = dyn_host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING))
        .expect("invalid buf");
    let invalid_res = new_resource(
        Arc::clone(&dyn_host),
        ResourceHandle::Buffer(buf),
        D3D12_RESOURCE_DESC::buffer(64, 0),
        default_props,
        0,
        MemoryClass::Readback,
        0,
        &dev.state.upload_tracker,
    );
    // Headless branch (no FrameSink attached).
    assert_eq!(queue.state.present_resource(&res), S_OK);
    // Invalid resource must NOT increment counter.
    assert_ne!(queue.state.present_resource(&invalid_res), S_OK);
    // Published branch (FrameSink attached).
    let sink = Arc::new(FrameSink::new());
    queue.state.set_frame_sink(Some(Arc::clone(&sink)));
    assert_eq!(queue.state.present_resource(&res), S_OK);
    assert_eq!(sink.frame_count(), 1);

    // 5. IDXGISwapChain3::Present increments presented_frames.
    let sc_sink = Arc::new(FrameSink::new());
    let factory = create_dxgi_factory4(Arc::clone(&dyn_host), Arc::clone(&sc_sink), 0);
    let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
        width: 2,
        height: 2,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        stereo: 0,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        buffer_usage: 0,
        buffer_count: 2,
        scaling: 0,
        swap_effect: 0,
        alpha_mode: 0,
        flags: 0,
    };
    let mut sc_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        let f_vtbl = &*(*factory.as_ptr()).vtbl;
        assert_eq!(
            (f_vtbl.create_swap_chain_for_hwnd)(
                factory.as_ptr() as *mut c_void,
                queue.as_ptr() as *mut c_void,
                std::ptr::null_mut(),
                &sc_desc,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut sc_ptr,
            ),
            S_OK
        );
        assert!(!sc_ptr.is_null());
        let sc_obj = IDXGISwapChain3::from_raw(sc_ptr).unwrap();
        let mut sc3_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            ((*sc_obj.vtbl).unknown.query_interface)(sc_ptr, &IID_IDXGI_SWAP_CHAIN3, &mut sc3_ptr,),
            S_OK
        );
        assert!(!sc3_ptr.is_null());
        let sc3_obj = IDXGISwapChain3::from_raw(sc3_ptr).unwrap();
        assert_eq!(((*sc3_obj.vtbl).present)(sc3_ptr, 0, 0), S_OK);
        ((*sc3_obj.vtbl).unknown.release)(sc3_ptr);
        ((*sc_obj.vtbl).unknown.release)(sc_ptr);
    }
    assert_eq!(sc_sink.frame_count(), 1);

    let own = crate::trace::snapshot_thread_milestones().saturating_sub(own_before);
    assert_eq!(own.successful_compute_psos, 1);
    assert_eq!(own.successful_graphics_psos, 1);
    assert_eq!(own.draw_calls, 2);
    assert_eq!(own.compute_dispatches, 2);
    assert_eq!(own.command_list_submissions, 2);
    assert_eq!(own.completed_gpu_submissions, 1);
    assert_eq!(own.presented_frames, 3);
}

#[test]
fn graphics_pso_post_compile_validation_failures_build_diag_events_and_return_invalidarg() {
    use crate::trace::format_pso_diag_trace;

    // 1. Verify the diagnostic payloads emitted for all 3 post-compile validation failures.
    for (idx, error_label) in [
        "unsupported_vertex_format",
        "unsupported_rtv_format",
        "unsupported_dsv_format",
    ]
    .into_iter()
    .enumerate()
    {
        let ordinal = 10 + idx as u64;
        let [vs_event, ps_event] =
            graphics_pso_validation_failure_events(ordinal, 15, true, 27, false, error_label, 4);
        assert_eq!(
            vs_event,
            PsoDiagEvent {
                ordinal,
                stage: PsoTraceStage::Vertex,
                duration_us: 15,
                cache_hit: true,
                category: PsoFailureCategory::Ok,
                error: "none",
                ok_count: 4,
            }
        );
        assert_eq!(
            ps_event,
            PsoDiagEvent {
                ordinal,
                stage: PsoTraceStage::Pixel,
                duration_us: 27,
                cache_hit: false,
                category: PsoFailureCategory::InvalidDescriptor,
                error: error_label,
                ok_count: 4,
            }
        );
        assert_eq!(
            format_pso_diag_trace(ps_event),
            format!(
                "[nyxia-d3d12] pso ordinal={ordinal} stage=pixel duration_us=27 cache=miss category=invalid_descriptor error={error_label} ok_count=4"
            )
        );
    }

    // 2. Verify all 3 post-compile E_INVALIDARG paths in dev_create_graphics_pipeline_state
    //    leave successful_graphics_psos unchanged.
    use crate::com::IID_ID3D12PIPELINE_STATE;
    use crate::types::{
        D3D12_INPUT_ELEMENT_DESC, D3D12_INPUT_LAYOUT_DESC, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        D3D12_SHADER_BYTECODE,
    };

    let _milestone_guard = GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let before = snapshot_gpu_execution_milestones();
    let dyn_host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(Arc::clone(&dyn_host));
    let rs_id = dyn_host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let rs = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());
    let spirv_words: [u32; 5] = [crate::shader::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
    let spirv_bytes: Vec<u8> = spirv_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let mut base_desc: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
    base_desc.root_signature = rs.as_ptr() as *mut c_void;
    base_desc.vs = D3D12_SHADER_BYTECODE {
        shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
        byte_length: spirv_bytes.len(),
    };
    base_desc.ps = D3D12_SHADER_BYTECODE {
        shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
        byte_length: spirv_bytes.len(),
    };
    base_desc.num_render_targets = 1;
    base_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    base_desc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    base_desc.sample_desc = DXGI_SAMPLE_DESC {
        count: 1,
        quality: 0,
    };

    let mut out: *mut c_void = std::ptr::null_mut();
    const UNSUPPORTED_DXGI_FORMAT: u32 = u32::MAX;

    // Invalid vertex element format.
    let bad_elem = D3D12_INPUT_ELEMENT_DESC {
        semantic_name: c"POSITION".as_ptr().cast(),
        semantic_index: 0,
        format: UNSUPPORTED_DXGI_FORMAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    };
    let mut bad_vs_fmt = base_desc;
    bad_vs_fmt.input_layout = D3D12_INPUT_LAYOUT_DESC {
        input_element_descs: &bad_elem,
        num_elements: 1,
    };
    assert_eq!(
        unsafe {
            dev_create_graphics_pipeline_state(
                dev.as_ptr() as *mut c_void,
                &bad_vs_fmt,
                &IID_ID3D12PIPELINE_STATE,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    // Invalid RTV format.
    let mut bad_rtv_fmt = base_desc;
    bad_rtv_fmt.rtv_formats[0] = UNSUPPORTED_DXGI_FORMAT;
    assert_eq!(
        unsafe {
            dev_create_graphics_pipeline_state(
                dev.as_ptr() as *mut c_void,
                &bad_rtv_fmt,
                &IID_ID3D12PIPELINE_STATE,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    // Invalid DSV format.
    let mut bad_dsv_fmt = base_desc;
    bad_dsv_fmt.dsv_format = UNSUPPORTED_DXGI_FORMAT;
    assert_eq!(
        unsafe {
            dev_create_graphics_pipeline_state(
                dev.as_ptr() as *mut c_void,
                &bad_dsv_fmt,
                &IID_ID3D12PIPELINE_STATE,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta.successful_graphics_psos, 0);
    assert_eq!(delta.successful_compute_psos, 0);
}

pub(crate) static GPU_MILESTONE_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Run the test at `path`, its module path and name, alone in a process of its own, and say so; in
/// that process this returns `false` and the test goes on.
///
/// For a test that looks at state of the whole process, which the tests running beside it change.
pub(crate) fn ran_alone(path: &str) -> bool {
    const ALONE: &str = "NYXIA_TEST_ALONE";
    if std::env::var_os(ALONE).is_some() {
        return false;
    }
    // The test binary names tests without the crate.
    let name = path.split_once("::").map_or(path, |(_, name)| name);
    let child = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args(["--exact", name, "--test-threads=1"])
        .env(ALONE, "1")
        .output()
        .expect("run the test alone");
    let text = String::from_utf8_lossy(&child.stdout);
    assert!(
        child.status.success() && text.contains("1 passed"),
        "{text}{}",
        String::from_utf8_lossy(&child.stderr)
    );
    true
}

#[test]
fn frame_pipeline_token_skips_zero_on_wrap() {
    let counter = AtomicU64::new(u64::MAX);
    assert_eq!(allocate_frame_pipeline_token(&counter), 1);
    assert_eq!(allocate_frame_pipeline_token(&counter), 2);
}

#[test]
fn compute_uma_auto_import_window_boundaries() {
    const MIB: u64 = 1024 * 1024;
    const KIB: u64 = 1024;
    const BASE: u64 = 0x0000_0600_0000_0000;

    // Normal aligned region <= 4 GiB (including 64 MiB and 2 GiB arenas) returns one single slab.
    assert_eq!(
        compute_uma_auto_import_window(BASE + 128, 256, BASE, 8 * KIB, 4 * KIB),
        Some((BASE, 8 * KIB))
    );
    assert_eq!(
        compute_uma_auto_import_window(BASE + 128, 256, BASE, 16 * MIB, 4 * KIB),
        Some((BASE, 16 * MIB))
    );
    assert_eq!(
        compute_uma_auto_import_window(BASE + 12 * MIB + 0x1234, 256, BASE, 64 * MIB, 4 * KIB),
        Some((BASE, 64 * MIB))
    );
    assert_eq!(
        compute_uma_auto_import_window(BASE + 12 * MIB + 0x1234, 256, BASE, 2048 * MIB, 4 * KIB),
        Some((BASE, 2048 * MIB))
    );
    assert_eq!(
        compute_uma_auto_import_window(BASE + 2048 * MIB - 512, 256, BASE, 2048 * MIB, 4 * KIB),
        Some((BASE, 2048 * MIB))
    );

    // Large 8 GiB coalesced arena anchors to coarse 4 GiB grid relative to region_base_up.
    assert_eq!(
        compute_uma_auto_import_window(BASE + 12 * MIB + 0x1234, 256, BASE, 8192 * MIB, 4 * KIB),
        Some((BASE, 4096 * MIB))
    );
    assert_eq!(
        compute_uma_auto_import_window(
            BASE + 4096 * MIB + 12 * MIB + 0x1234,
            256,
            BASE,
            8192 * MIB,
            4 * KIB
        ),
        Some((BASE + 4096 * MIB, 4096 * MIB))
    );

    // View straddling the coarse 4 GiB grid boundary falls back to 64 KiB-aligned start.
    assert_eq!(
        compute_uma_auto_import_window(
            BASE + 4096 * MIB - 4 * KIB,
            16 * KIB,
            BASE,
            8192 * MIB,
            4 * KIB
        ),
        Some((BASE + 4096 * MIB - 64 * KIB, 4096 * MIB))
    );

    // View near the end of a 5 GiB arena stays on the 4 GiB grid and clamps to region_end_down.
    assert_eq!(
        compute_uma_auto_import_window(BASE + 5120 * MIB - 512, 256, BASE, 5120 * MIB, 4 * KIB),
        Some((BASE + 4096 * MIB, 1024 * MIB))
    );

    // View explicitly larger than 4 GiB falls back to 64 KiB start and covers the full span.
    assert_eq!(
        compute_uma_auto_import_window(BASE + 4 * KIB, 5120 * MIB, BASE, 8192 * MIB, 4 * KIB),
        Some((BASE, 5120 * MIB + 4 * KIB))
    );

    // Unaligned region base and end are trimmed inward to `align`; VA outside returns None.
    let unaligned_base = BASE + 16;
    let unaligned_size = 4 * 4 * KIB;
    assert_eq!(
        compute_uma_auto_import_window(
            BASE + 2 * 4 * KIB,
            256,
            unaligned_base,
            unaligned_size,
            4 * KIB
        ),
        Some((BASE + 4 * KIB, 3 * 4 * KIB))
    );
    assert_eq!(
        compute_uma_auto_import_window(
            unaligned_base,
            256,
            unaligned_base,
            unaligned_size,
            4 * KIB
        ),
        None
    );
    assert_eq!(
        compute_uma_auto_import_window(
            BASE + unaligned_size,
            256,
            unaligned_base,
            unaligned_size,
            4 * KIB
        ),
        None
    );

    // Non-power-of-two import alignment keeps both start and size exact multiples of `align`.
    let npo2_align = 24 * KIB;
    let npo2_base = 0x0000_0700_0000_0000 + 3 * npo2_align;
    let (ws, wz) = compute_uma_auto_import_window(
        npo2_base + 500 * KIB,
        1024,
        npo2_base,
        32 * MIB,
        npo2_align,
    )
    .expect("non-pow2 window");
    assert_eq!(ws % npo2_align, 0);
    assert_eq!(wz % npo2_align, 0);
    assert!(ws <= npo2_base + 500 * KIB);
    assert!(npo2_base + 500 * KIB + 1024 <= ws + wz);
    assert!(wz <= MAX_UMA_AUTO_IMPORT_WINDOW);

    // Region smaller than `align` has no aligned interior.
    assert_eq!(
        compute_uma_auto_import_window(BASE + 4 * KIB, 64, BASE + 4 * KIB, 4 * KIB, 64 * KIB),
        None
    );

    // Zero/out-of-range/overflow guards.
    assert_eq!(
        compute_uma_auto_import_window(0, 64, BASE, 64 * KIB, 4 * KIB),
        None
    );
    assert_eq!(
        compute_uma_auto_import_window(BASE, 64, 0, 64 * KIB, 4 * KIB),
        None
    );
    assert_eq!(
        compute_uma_auto_import_window(BASE, 64, BASE, 0, 4 * KIB),
        None
    );
    assert_eq!(
        compute_uma_auto_import_window(BASE, 64, BASE, 64 * KIB, 0),
        None
    );
    assert_eq!(
        compute_uma_auto_import_window(BASE - 1, 64, BASE, 64 * KIB, 4 * KIB),
        None
    );
    assert_eq!(
        compute_uma_auto_import_window(BASE + 64 * KIB, 64, BASE, 64 * KIB, 4 * KIB),
        None
    );
    assert_eq!(
        compute_uma_auto_import_window(u64::MAX - 0x800, 64, u64::MAX - 0xFFF, 0x2000, 4 * KIB),
        None
    );
    // Exact 2^64 end overflows `u64` and is rejected cleanly.
    assert_eq!(
        compute_uma_auto_import_window(
            u64::MAX - 0x000F_FFFF,
            64,
            u64::MAX - 0x00FF_FFFF,
            0x0100_0000,
            4 * KIB
        ),
        None
    );
    let high_base = u64::MAX - 0x0100_0000; // ends at u64::MAX (inclusive)
    let (hws, hwz) = compute_uma_auto_import_window(
        high_base + 0x00F0_0000,
        64,
        high_base,
        0x0100_0000,
        4 * KIB,
    )
    .expect("high address clamping without overflow");
    assert_eq!(hws % (4 * KIB), 0);
    assert_eq!(hwz % (4 * KIB), 0);
    assert!(hws.checked_add(hwz).is_some());
}

#[test]
fn resolve_or_auto_import_xbox_host_address_reports_granular_miss_reasons() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};

    struct DummyPin;
    impl GuestMemoryPin for DummyPin {}
    struct TestPinner(bool);
    impl GuestMemoryPinner for TestPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.0
                .then(|| Box::new(DummyPin) as Box<dyn GuestMemoryPin>)
        }
    }
    struct AlignHost {
        inner: MockHost,
        align: Option<u64>,
        fail_import: bool,
    }
    impl HostGpu for AlignHost {
        forward_hostgpu_rest!();
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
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
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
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
            start: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, start, descriptors)
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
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
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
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
        fn host_memory_import_alignment(&self) -> Option<u64> {
            self.align
        }
        unsafe fn import_host_buffer(
            &self,
            desc: &BufferDesc,
            host_ptr: usize,
        ) -> GpuResult<BufferId> {
            if self.fail_import {
                return Err(GpuError::OutOfMemory);
            }
            // SAFETY: forwarded to `MockHost`.
            unsafe { self.inner.import_host_buffer(desc, host_ptr) }
        }
    }

    const BASE: u64 = 0x0000_0620_0000_0000;
    const PAGE: usize = 4096;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READWRITE: u32 = 0x04;
    const UNCOMMITTED_VA: u64 = BASE + 0x10_0000;
    const UNREADABLE_VA: u64 = BASE + 0x20_0000;
    const SMALL_UNALIGNED_VA: u64 = BASE + 0x30_0010;
    const MISSING_VA: u64 = BASE + 0x40_0000;

    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(|addr: usize| {
        let va = addr as u64;
        if (BASE..BASE + 8192).contains(&va) {
            Some(GuestVirtualAllocation {
                allocation_base: BASE as usize,
                allocation_size: 8192,
                region_base: BASE as usize,
                region_size: 8192,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else if va == UNCOMMITTED_VA {
            Some(GuestVirtualAllocation {
                allocation_base: addr,
                allocation_size: PAGE,
                region_base: addr,
                region_size: PAGE,
                committed: false,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else if va == UNREADABLE_VA {
            Some(GuestVirtualAllocation {
                allocation_base: addr,
                allocation_size: PAGE,
                region_base: addr,
                region_size: PAGE,
                committed: true,
                protection: PAGE_NOACCESS,
                is_physical: false,
            })
        } else if va == SMALL_UNALIGNED_VA {
            Some(GuestVirtualAllocation {
                allocation_base: addr,
                allocation_size: 128,
                region_base: addr,
                region_size: 128,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else {
            None
        }
    });

    let make_state = |host: Arc<dyn HostGpu>,
                      query: Option<crate::exports::VirtualAllocationQueryCallback>,
                      pinner: Option<Arc<dyn GuestMemoryPinner>>| {
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let active_host_imports = Arc::new(crate::resource::ActiveHostImportRegistry::default());
        let uma_importer = Arc::new(
            UmaAutoImporter::new(
                Arc::clone(&host),
                Arc::clone(&buffer_addrs),
                query.clone(),
                pinner.clone(),
                true,
            )
            .with_active_host_imports(Arc::clone(&active_host_imports)),
        );
        let deferred_host_handle_reaper = Arc::new(DeferredHostHandleReaper::new());
        let deferred_buffer_reaper =
            Arc::new(crate::resource::DeferredBufferReaper::new_detached());
        let va_table = Arc::new(GpuVaTableOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&deferred_buffer_reaper),
        ));
        let shadow_arena = Arc::new(crate::cmdlist::ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&deferred_buffer_reaper),
        ));
        let prewarm_host = Arc::clone(&host);
        let rt_timestamps = crate::rt_control::RtTimestampCollector::new(Arc::clone(&host));
        let bvh_telemetry = crate::rt_control::BvhTelemetryBuffer::new(Arc::clone(&host));
        let descriptors = Arc::new(DescriptorRegistry::default());
        let device_timeline = Arc::new(crate::resource::DeviceTimeline::new());
        let xbox_inline_textures = Arc::new(InlineTextureCache::from_env(
            Arc::clone(&device_timeline),
            Arc::downgrade(&descriptors),
        ));
        let cmdlist_pool = crate::queue::get_or_create_cmdlist_pool(&host);
        DeviceState {
            xbox_inline_null_cbv_va: AtomicU64::new(0),
            xbox_out_of_line_flags: std::array::from_fn(|i| AtomicU32::new(u32::from(i == 0))),
            host,
            shader_cache: Arc::new(ShaderCache::new()),
            descriptors,
            upload_tracker: Arc::new(UploadTracker::default()),
            buffer_addrs,
            texture_addrs: Arc::new(TextureAddressRegistry::default()),
            dual_depth_uav_textures: Arc::new(RwLock::new(HashMap::new())),
            xbox_inline_textures,
            deferred_view_reaper: Arc::new(DeferredTextureViewReaper::new()),
            deferred_texture_reaper: Arc::new(DeferredTextureReaper::new()),
            device_timeline,
            deferred_buffer_reaper,
            deferred_host_handle_reaper: Arc::clone(&deferred_host_handle_reaper),
            root_sig_owners: Arc::new(Mutex::new(HashMap::new())),
            event_signaler: None,
            virtual_allocation_query: query,
            guest_logical_extent_query: None,
            resource_allocator: None,
            memory_pinner: pinner,
            device_origin: DeviceOrigin::Xbox,
            xbox_frame_interval_us: AtomicU32::new(0),
            xbox_frame_latency: AtomicU32::new(0),
            xbox_frame_event_count: AtomicU32::new(0),
            frame_pipeline_token: AtomicU64::new(0),
            frame_pacer: Arc::new(crate::frame_pacer::FramePacer::new(None)),
            frame_pacer_stop_hook: Mutex::new(None),
            xbox_virtual_mappings: Mutex::new(Vec::new()),
            uma_importer,
            backing_alias_resolver: None,
            rebar_resolver: None,
            allocation_origin_query: None,
            rebar_telemetry: Arc::new(crate::trace::RebarTelemetry::new()),
            active_host_imports,
            inline_sampler_root_sigs: Arc::new(Mutex::new(HashMap::new())),
            graphics_pso_registry: crate::graphics_pso_registry::GraphicsPsoRegistry::default(),
            mesh_pso_registry: crate::canonical_registry::CanonicalRegistry::default(),
            compute_pso_registry: crate::canonical_registry::CanonicalRegistry::default(),
            prewarm: crate::pipeline_prewarm::PipelinePrewarmPool::new(
                prewarm_host,
                Arc::clone(&deferred_host_handle_reaper),
                crate::pipeline_prewarm::PrewarmConfig {
                    threads: 1,
                    queue_capacity: 8,
                },
            ),
            lead_time: Arc::new(crate::pipeline_lead_time::PsoLeadTimeTracker::default()),
            heavy_gate: Arc::new(crate::pipeline_prewarm::HeavyCompileGate::new(
                crate::pipeline_prewarm::HeavyCompileGateConfig::default(),
            )),
            prewarm_mesh: std::sync::atomic::AtomicBool::new(false),
            prewarm_cold_compute: std::sync::atomic::AtomicU8::new(
                crate::pipeline_prewarm::COLD_COMPUTE_FORCE_OFF,
            ),
            eager_pipelines: std::sync::atomic::AtomicBool::new(false),
            eager_translation: std::sync::atomic::AtomicBool::new(false),
            usage_journal: std::sync::OnceLock::new(),
            va_table,
            shadow_arena,
            rt_control: Arc::new(crate::rt_control::RtControlState::from_env()),
            rt_timestamps,
            bvh_telemetry,
            value_sync_scheduler: Arc::new(crate::queue::ValueSyncScheduler::new()),
            cmdlist_pool,
            com_this: AtomicUsize::new(0),
        }
    };

    let host_ok: Arc<dyn HostGpu> = Arc::new(AlignHost {
        inner: MockHost::new(),
        align: Some(PAGE as u64),
        fail_import: false,
    });
    let st_no_query = make_state(Arc::clone(&host_ok), None, None);
    assert_eq!(
        resolve_or_auto_import_xbox_host_address(&st_no_query, 0, 256),
        Err("zero_va")
    );
    assert_eq!(
        resolve_or_auto_import_xbox_host_address(&st_no_query, BASE, 256),
        Err("no_query")
    );

    let st_no_pinner = make_state(Arc::clone(&host_ok), Some(Arc::clone(&query)), None);
    assert_eq!(
        resolve_or_auto_import_xbox_host_address(&st_no_pinner, MISSING_VA, 256),
        Err("unmapped_va")
    );
    assert_eq!(
        resolve_or_auto_import_xbox_host_address(&st_no_pinner, UNCOMMITTED_VA, 256),
        Err("uncommitted")
    );
    assert_eq!(
        resolve_or_auto_import_xbox_host_address(&st_no_pinner, UNREADABLE_VA, 256),
        Err("unreadable")
    );
    assert_eq!(
        resolve_or_auto_import_xbox_host_address(&st_no_pinner, BASE, 256),
        Err("no_pinner")
    );

    let host_no_align: Arc<dyn HostGpu> = Arc::new(AlignHost {
        inner: MockHost::new(),
        align: None,
        fail_import: false,
    });
    let st_no_align = make_state(
        host_no_align,
        Some(Arc::clone(&query)),
        Some(Arc::new(TestPinner(true))),
    );
    assert_eq!(
        resolve_or_auto_import_xbox_host_address(&st_no_align, BASE, 256),
        Err("no_import_align")
    );

    let st_unaligned = make_state(
        Arc::clone(&host_ok),
        Some(Arc::clone(&query)),
        Some(Arc::new(TestPinner(true))),
    );
    assert_eq!(
        resolve_or_auto_import_xbox_host_address(&st_unaligned, SMALL_UNALIGNED_VA, 64),
        Err("unaligned")
    );

    let st_pin_fail = make_state(
        Arc::clone(&host_ok),
        Some(Arc::clone(&query)),
        Some(Arc::new(TestPinner(false))),
    );
    assert_eq!(
        resolve_or_auto_import_xbox_host_address(&st_pin_fail, BASE, 256),
        Err("pin_failed")
    );

    let host_fail_import: Arc<dyn HostGpu> = Arc::new(AlignHost {
        inner: MockHost::new(),
        align: Some(PAGE as u64),
        fail_import: true,
    });
    let st_import_fail = make_state(
        host_fail_import,
        Some(query),
        Some(Arc::new(TestPinner(true))),
    );
    assert_eq!(
        resolve_or_auto_import_xbox_host_address(&st_import_fail, BASE, 256),
        Err("import_failed")
    );
}

#[test]
fn compute_pso_propagates_wave64_required_subgroup_size_and_none_for_lane_local() {
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use gantry_host_api::pipeline::ComputePipelineDesc;
    use std::io::Write;
    use std::sync::Mutex;

    use crate::com::IID_ID3D12PIPELINE_STATE;
    use crate::root_sig::new_root_signature;
    use crate::types::{D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE};

    struct SubgroupRecordingHost {
        inner: MockHost,
        recorded: Mutex<Vec<Option<u32>>>,
    }

    impl HostGpu for SubgroupRecordingHost {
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
        fn create_graphics_pipeline_ex(
            &self,
            desc: &GraphicsPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline_ex(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.recorded
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(desc.subgroup_size);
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
        fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissor)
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
        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            self.inner.create_heap(desc)
        }
        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }
        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
        fn create_placed_texture(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &TextureDesc,
        ) -> GpuResult<TextureId> {
            self.inner.create_placed_texture(heap, offset, desc)
        }
    }

    let build_compute_dxbc = |isa: &[u32]| -> Vec<u8> {
        let code_off = 0x140usize;
        let code_size = isa.len() * 4;
        let code_end = code_off + code_size;
        let mut fssm = vec![0u8; code_end];
        let body_len = (fssm.len() - 16) as u32;
        fssm[0..4].copy_from_slice(b"FSSM");
        fssm[4..8].copy_from_slice(&0x101u32.to_le_bytes());
        fssm[8..12].copy_from_slice(&body_len.to_le_bytes());
        fssm[0x10..0x14].copy_from_slice(&1u32.to_le_bytes());
        fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
        fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
        fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
        fssm[0xF0..0xF4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        fssm[0x138..0x13C].copy_from_slice(&0x008Au32.to_le_bytes());
        fssm[0x13C..0x140].copy_from_slice(&64u32.to_le_bytes());
        for (i, &w) in isa.iter().enumerate() {
            let off = code_off + i * 4;
            fssm[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&fssm).expect("zlib write");
        let compressed = enc.finish().expect("zlib finish");
        let mut xbch = Vec::with_capacity(0x18 + compressed.len());
        xbch.extend_from_slice(b"XBCH");
        xbch.extend_from_slice(&3u32.to_le_bytes());
        xbch.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
        xbch.extend_from_slice(&0u32.to_le_bytes());
        xbch.extend_from_slice(&(fssm.len() as u32).to_le_bytes());
        xbch.extend_from_slice(&0u32.to_le_bytes());
        xbch.extend_from_slice(&compressed);

        let mut dxil = Vec::new();
        dxil.extend_from_slice(&0x0005_0060u32.to_le_bytes());
        let total_dwords = (24 + 4 + xbch.len()).div_ceil(4) as u32;
        dxil.extend_from_slice(&total_dwords.to_le_bytes());
        dxil.extend_from_slice(b"DXIL");
        dxil.extend_from_slice(&0x0000_0100u32.to_le_bytes());
        dxil.extend_from_slice(&16u32.to_le_bytes());
        dxil.extend_from_slice(&((4 + xbch.len()) as u32).to_le_bytes());
        dxil.extend_from_slice(b"NOBC");
        dxil.extend_from_slice(&xbch);

        let chunk_off = 32usize + 4;
        let total_len = chunk_off + 8 + dxil.len();
        let mut dxbc = Vec::with_capacity(total_len);
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]);
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&(total_len as u32).to_le_bytes());
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&(chunk_off as u32).to_le_bytes());
        dxbc.extend_from_slice(b"DXIL");
        dxbc.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
        dxbc.extend_from_slice(&dxil);
        dxbc
    };

    let host = Arc::new(SubgroupRecordingHost {
        inner: MockHost::new(),
        recorded: Mutex::new(Vec::new()),
    });
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let dev = create_device(Arc::clone(&dyn_host));
    // Eager mode: this test asserts the create-time host calls (subgroup size propagation).
    dev.state.set_eager_pipelines(true);
    let rs_id = dyn_host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root sig");
    let rs = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());

    // Wave64 compute shader with wave-wide SCC branch (requires subgroup size 64).
    let w64_dxbc = build_compute_dxbc(&[
        0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0
        0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
        0x8A82_6A00, // s_andn2_b64 s[2:3], s[0:1], vcc
        0xBF85_0001, // s_cbranch_scc1 +1
        0x7E04_0281, // v_mov_b32 v2, 1
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0xBF81_0000, // s_endpgm
    ]);
    // Lane-local compute shader (no Wave64 mask ops).
    let lane_local_dxbc = build_compute_dxbc(&[
        0x7E04_0281, // v_mov_b32 v2, 1
        0xBF81_0000, // s_endpgm
    ]);

    let create = |bytes: &[u8]| -> HRESULT {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs.as_ptr() as *mut c_void,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: bytes.as_ptr() as *const c_void,
                byte_length: bytes.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut out: *mut c_void = std::ptr::null_mut();
        unsafe {
            dev_create_compute_pipeline_state(
                dev.as_ptr() as *mut c_void,
                &desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut out,
            )
        }
    };

    let _milestone_guard = GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    assert_eq!(create(&w64_dxbc), S_OK, "w64 PSO create miss");
    assert_eq!(create(&w64_dxbc), S_OK, "w64 PSO create cache hit");
    assert_eq!(create(&lane_local_dxbc), S_OK, "lane-local PSO create");

    let recorded = host.recorded.lock().unwrap_or_else(|p| p.into_inner());
    // The second identical Wave64 create hits the canonical registry (shared template), so only
    // two distinct host pipelines are created.
    assert_eq!(recorded.as_slice(), &[Some(64), None]);
}

#[test]
fn parse_and_check_host_spirv_word_budget() {
    assert_eq!(
        parse_max_host_spirv_words(None),
        DEFAULT_MAX_HOST_SPIRV_WORDS
    );
    assert_eq!(parse_max_host_spirv_words(Some("500000")), 500_000);
    assert_eq!(parse_max_host_spirv_words(Some(" 0 ")), 0);
    assert_eq!(
        parse_max_host_spirv_words(Some("invalid")),
        DEFAULT_MAX_HOST_SPIRV_WORDS
    );
    assert_eq!(
        parse_max_host_spirv_words(Some("-1")),
        DEFAULT_MAX_HOST_SPIRV_WORDS
    );

    assert!(!exceeds_host_spirv_word_budget(16, 16));
    assert!(exceeds_host_spirv_word_budget(17, 16));
    assert!(!exceeds_host_spirv_word_budget(usize::MAX, 0));
}

#[test]
fn compute_and_graphics_psos_enforce_spirv_word_budget() {
    use std::sync::atomic::AtomicUsize;

    use crate::types::{
        D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_SHADER_BYTECODE, DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_SAMPLE_DESC,
    };

    struct CountingPipelineHost {
        inner: MockHost,
        compute_calls: AtomicUsize,
        graphics_calls: AtomicUsize,
    }

    impl CountingPipelineHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                compute_calls: AtomicUsize::new(0),
                graphics_calls: AtomicUsize::new(0),
            }
        }
    }

    impl HostGpu for CountingPipelineHost {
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
            self.graphics_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.create_graphics_pipeline(desc)
        }
        fn create_graphics_pipeline_ex(
            &self,
            desc: &GraphicsPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.graphics_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.create_graphics_pipeline_ex(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.compute_calls.fetch_add(1, Ordering::Relaxed);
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
        fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissor)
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
        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            self.inner.create_heap(desc)
        }
        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }
        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
        fn create_placed_texture(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &TextureDesc,
        ) -> GpuResult<TextureId> {
            self.inner.create_placed_texture(heap, offset, desc)
        }
    }

    let _milestone_guard = GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(CountingPipelineHost::new());
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let dev = create_device(Arc::clone(&dyn_host));
    // Diagnostic eager mode: this test asserts the exact descriptors forwarded to the host at create time.
    dev.state.eager_pipelines.store(true, Ordering::Relaxed);
    let dev_ref = unsafe { &*dev.as_ptr() };
    let rs_id = dyn_host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let rs = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());
    let rs_meta = NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: Vec::new(),
    };

    let make_spirv_bytes = |word_count: usize| -> Vec<u8> {
        let mut words = vec![0u32; word_count];
        words[0] = crate::shader::SPIRV_MAGIC;
        words[1] = 0x0001_0600;
        words[3] = 1;
        words.into_iter().flat_map(|w| w.to_le_bytes()).collect()
    };

    let small_bytes = make_spirv_bytes(5);
    let large_bytes = make_spirv_bytes(8);

    // Compute PSO: limit = N - 1 rejects with 0 host calls; limit = N and 0 succeed.
    let cs_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: rs.as_ptr() as *mut c_void,
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: large_bytes.as_ptr() as *const c_void,
            byte_length: large_bytes.len(),
        },
        node_mask: 0,
        cached_pso: std::ptr::null(),
        cached_pso_size: 0,
        flags: 0,
    };
    assert!(matches!(
        unsafe {
            create_compute_pipeline_state_object_with_budget(dev_ref, &cs_desc, rs_id, &rs_meta, 7)
        },
        Err(E_FAIL)
    ));
    assert_eq!(host.compute_calls.load(Ordering::Relaxed), 0);
    // Oversized CS caches only its word count (negative budget entry).
    assert_eq!(dev_ref.state.shader_cache.len(), 1);

    assert!(
        unsafe {
            create_compute_pipeline_state_object_with_budget(dev_ref, &cs_desc, rs_id, &rs_meta, 8)
        }
        .is_ok()
    );
    assert_eq!(host.compute_calls.load(Ordering::Relaxed), 1);
    assert_eq!(dev_ref.state.shader_cache.len(), 1);

    assert!(
        unsafe {
            create_compute_pipeline_state_object_with_budget(dev_ref, &cs_desc, rs_id, &rs_meta, 0)
        }
        .is_ok()
    );
    assert_eq!(host.compute_calls.load(Ordering::Relaxed), 2);
    assert_eq!(dev_ref.state.shader_cache.len(), 1);

    // Graphics PSO: oversized VS and oversized PS each fail closed with 0 host calls.
    let mut gfx_base: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
    gfx_base.root_signature = rs.as_ptr() as *mut c_void;
    gfx_base.num_render_targets = 1;
    gfx_base.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    gfx_base.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    gfx_base.sample_desc = DXGI_SAMPLE_DESC {
        count: 1,
        quality: 0,
    };

    let mut gfx_big_vs = gfx_base;
    gfx_big_vs.vs = D3D12_SHADER_BYTECODE {
        shader_bytecode: large_bytes.as_ptr() as *const c_void,
        byte_length: large_bytes.len(),
    };
    gfx_big_vs.ps = D3D12_SHADER_BYTECODE {
        shader_bytecode: small_bytes.as_ptr() as *const c_void,
        byte_length: small_bytes.len(),
    };
    assert!(matches!(
        unsafe { create_graphics_pipeline_state_object_with_budget(dev_ref, &gfx_big_vs, 7) },
        Err(E_FAIL)
    ));
    assert_eq!(host.graphics_calls.load(Ordering::Relaxed), 0);
    // In-budget PS (+1) and oversized VS budget entry (+1).
    assert_eq!(dev_ref.state.shader_cache.len(), 3);

    let mut gfx_big_ps = gfx_base;
    gfx_big_ps.vs = D3D12_SHADER_BYTECODE {
        shader_bytecode: small_bytes.as_ptr() as *const c_void,
        byte_length: small_bytes.len(),
    };
    gfx_big_ps.ps = D3D12_SHADER_BYTECODE {
        shader_bytecode: large_bytes.as_ptr() as *const c_void,
        byte_length: large_bytes.len(),
    };
    assert!(matches!(
        unsafe { create_graphics_pipeline_state_object_with_budget(dev_ref, &gfx_big_ps, 7) },
        Err(E_FAIL)
    ));
    assert_eq!(host.graphics_calls.load(Ordering::Relaxed), 0);
    // Oversized PS budget entry (+1).
    assert_eq!(dev_ref.state.shader_cache.len(), 4);

    assert!(
        unsafe { create_graphics_pipeline_state_object_with_budget(dev_ref, &gfx_big_ps, 8) }
            .is_ok()
    );
    assert_eq!(host.graphics_calls.load(Ordering::Relaxed), 1);
    // In-budget small VS (+1); large PS replaces its budget-exceeded entry.
    assert_eq!(dev_ref.state.shader_cache.len(), 5);

    assert!(
        unsafe { create_graphics_pipeline_state_object_with_budget(dev_ref, &gfx_big_ps, 0) }
            .is_ok()
    );
    assert_eq!(host.graphics_calls.load(Ordering::Relaxed), 2);
    assert_eq!(dev_ref.state.shader_cache.len(), 5);
}

#[test]
fn sanitize_d3d12_depth_state_matches_depth_format_aspects() {
    use gantry_host_api::descriptor::CompareOp;
    use gantry_host_api::pipeline::{StencilFaceState, StencilState};

    let stencil = StencilState::new(StencilFaceState::default());
    let full = DepthState {
        test: true,
        write: true,
        compare: CompareOp::LessEqual,
        stencil: Some(stencil),
        depth_bounds_test: false,
    };

    let none_sanitized = sanitize_d3d12_depth_state(full, None);
    assert!(!none_sanitized.test);
    assert!(!none_sanitized.write);
    assert_eq!(none_sanitized.stencil, None);
    assert_eq!(none_sanitized.compare, CompareOp::LessEqual);

    for fmt in [Format::D32Float, Format::D16Unorm] {
        let sanitized = sanitize_d3d12_depth_state(full, Some(fmt));
        assert!(sanitized.test, "{fmt:?}");
        assert!(sanitized.write, "{fmt:?}");
        assert_eq!(sanitized.stencil, None, "{fmt:?}");
        assert_eq!(sanitized.compare, CompareOp::LessEqual, "{fmt:?}");
    }

    for fmt in [Format::D24UnormS8Uint, Format::D32FloatS8Uint] {
        let sanitized = sanitize_d3d12_depth_state(full, Some(fmt));
        assert!(sanitized.test, "{fmt:?}");
        assert!(sanitized.write, "{fmt:?}");
        assert_eq!(sanitized.stencil, Some(stencil), "{fmt:?}");
        assert_eq!(sanitized.compare, CompareOp::LessEqual, "{fmt:?}");
    }
}

#[test]
fn graphics_pso_sanitizes_stencil_and_forwards_subgroup_sizes() {
    use gantry_host_api::pipeline::PrimitiveTopology;

    use crate::com::IID_ID3D12PIPELINE_STATE;
    use crate::pipeline::PipelineKind;
    use crate::root_sig::new_root_signature;
    use crate::shader::{NyxsExport, NyxsExportTarget, NyxsShaderPackage};
    use crate::types::{D3D12_DEPTH_STENCILOP_DESC, D3D12_SHADER_BYTECODE};

    #[derive(Debug, Clone)]
    struct RecordedGraphicsCall {
        is_ex: bool,
        topology: PrimitiveTopology,
        depth_format: Option<Format>,
        depth: DepthState,
        vertex_subgroup_size: Option<u32>,
        fragment_subgroup_size: Option<u32>,
    }

    struct GraphicsRecordingHost {
        inner: MockHost,
        calls: Mutex<Vec<RecordedGraphicsCall>>,
    }

    impl GraphicsRecordingHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                calls: Mutex::new(Vec::new()),
            }
        }

        fn take_calls(&self) -> Vec<RecordedGraphicsCall> {
            std::mem::take(&mut *self.calls.lock().unwrap())
        }
    }

    impl HostGpu for GraphicsRecordingHost {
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
            self.calls.lock().unwrap().push(RecordedGraphicsCall {
                is_ex: false,
                topology: desc.topology,
                depth_format: desc.depth_format,
                depth: desc.depth,
                vertex_subgroup_size: None,
                fragment_subgroup_size: None,
            });
            self.inner.create_graphics_pipeline(desc)
        }
        fn create_graphics_pipeline_ex(
            &self,
            desc: &GraphicsPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.calls.lock().unwrap().push(RecordedGraphicsCall {
                is_ex: true,
                topology: desc.base.topology,
                depth_format: desc.base.depth_format,
                depth: desc.base.depth,
                vertex_subgroup_size: desc.vertex_subgroup_size,
                fragment_subgroup_size: desc.fragment_subgroup_size,
            });
            self.inner.create_graphics_pipeline(&desc.base)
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
            self.inner.dispatch(list, args)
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
        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            self.inner.create_heap(desc)
        }
        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }
        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
        fn create_placed_texture(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &TextureDesc,
        ) -> GpuResult<TextureId> {
            self.inner.create_placed_texture(heap, offset, desc)
        }
    }

    let _milestone_guard = GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(GraphicsRecordingHost::new());
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let dev = create_device(Arc::clone(&dyn_host));
    // Diagnostic eager mode: this test asserts the exact descriptors forwarded to the host at create time.
    dev.state.eager_pipelines.store(true, Ordering::Relaxed);
    let rs_id = dyn_host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let rs = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());

    let minimal_spirv: Vec<u8> = [0x0723_0203u32, 0x0001_0600, 0, 1, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();

    let make_pso = |vs: &[u8],
                    ps: &[u8],
                    dsv_format: DXGI_FORMAT,
                    depth_enable: i32,
                    depth_write_mask: u32,
                    stencil_enable: i32|
     -> (HRESULT, Option<ComPtr<ID3D12PipelineState>>) {
        let mut desc: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
        desc.root_signature = rs.as_ptr() as *mut c_void;
        desc.vs = D3D12_SHADER_BYTECODE {
            shader_bytecode: vs.as_ptr() as *const c_void,
            byte_length: vs.len(),
        };
        desc.ps = D3D12_SHADER_BYTECODE {
            shader_bytecode: ps.as_ptr() as *const c_void,
            byte_length: ps.len(),
        };
        desc.num_render_targets = 1;
        desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.dsv_format = dsv_format;
        desc.depth_stencil_state = D3D12_DEPTH_STENCIL_DESC {
            depth_enable,
            depth_write_mask,
            depth_func: 2, // LESS
            stencil_enable,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_face: D3D12_DEPTH_STENCILOP_DESC {
                stencil_fail_op: 1,
                stencil_depth_fail_op: 1,
                stencil_pass_op: 1,
                stencil_func: 8, // ALWAYS
            },
            back_face: D3D12_DEPTH_STENCILOP_DESC {
                stencil_fail_op: 1,
                stencil_depth_fail_op: 1,
                stencil_pass_op: 1,
                stencil_func: 8, // ALWAYS
            },
        };
        desc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        desc.sample_desc = DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        };
        let mut out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*dev.vtbl).create_graphics_pipeline_state)(
                dev.as_void_ptr(),
                &desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut out,
            )
        };
        let pso = (!out.is_null())
            .then(|| unsafe { ComPtr::from_raw_owned(out as *mut ID3D12PipelineState) });
        (hr, pso)
    };

    // 1. Stencil enabled with depth-only D32_FLOAT -> S_OK, stencil stripped.
    let (hr, _) = make_pso(
        &minimal_spirv,
        &minimal_spirv,
        DXGI_FORMAT_D32_FLOAT,
        1,
        1,
        1,
    );
    assert_eq!(hr, S_OK);
    let calls = host.take_calls();
    assert_eq!(calls.len(), 1);
    assert!(!calls[0].is_ex);
    assert_eq!(calls[0].depth_format, Some(Format::D32Float));
    assert!(calls[0].depth.test);
    assert!(calls[0].depth.write);
    assert_eq!(calls[0].depth.stencil, None);

    // 2. Depth + stencil enabled with DXGI_FORMAT_UNKNOWN -> S_OK, all cleared.
    let (hr, _) = make_pso(&minimal_spirv, &minimal_spirv, DXGI_FORMAT_UNKNOWN, 1, 1, 1);
    assert_eq!(hr, S_OK);
    let calls = host.take_calls();
    assert_eq!(calls.len(), 1);
    assert!(!calls[0].is_ex);
    assert_eq!(calls[0].depth_format, None);
    assert!(!calls[0].depth.test);
    assert!(!calls[0].depth.write);
    assert_eq!(calls[0].depth.stencil, None);

    // 3. Stencil enabled with D24_UNORM_S8_UINT -> S_OK, stencil preserved.
    let (hr, _) = make_pso(
        &minimal_spirv,
        &minimal_spirv,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        1,
        1,
        1,
    );
    assert_eq!(hr, S_OK);
    let calls = host.take_calls();
    assert_eq!(calls.len(), 1);
    assert!(!calls[0].is_ex);
    assert_eq!(calls[0].depth_format, Some(Format::D24UnormS8Uint));
    assert!(calls[0].depth.test);
    assert!(calls[0].depth.write);
    assert!(calls[0].depth.stencil.is_some());

    // 3b. Stencil enabled with Xbox-extended D16_UNORM_S8_UINT (118) -> S_OK, backed by
    //     D32FloatS8Uint, stencil preserved.
    let (hr, _) = make_pso(
        &minimal_spirv,
        &minimal_spirv,
        DXGI_FORMAT_D16_UNORM_S8_UINT,
        1,
        1,
        1,
    );
    assert_eq!(hr, S_OK);
    let calls = host.take_calls();
    assert_eq!(calls.len(), 1);
    assert!(!calls[0].is_ex);
    assert_eq!(calls[0].depth_format, Some(Format::D32FloatS8Uint));
    assert!(calls[0].depth.test);
    assert!(calls[0].depth.write);
    assert!(calls[0].depth.stencil.is_some());

    // 4. Wave64 NYXS VS/PS shaders propagate subgroup size through initial creation
    //    AND lazy per-topology variant creation in GraphicsPipelineTemplate::get_or_create.
    let wave64_words: [u32; 7] = [
        0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0
        0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
        0x8A82_6A00, // s_andn2_b64 s[2:3], s[0:1], vcc
        0xBF85_0001, // s_cbranch_scc1 +1
        0x7E04_0281, // v_mov_b32 v2, 1
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0xBF81_0000, // s_endpgm
    ];
    let wave64_code: Vec<u8> = wave64_words
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let vs_nyxs = NyxsShaderPackage {
        stage: ShaderStage::Vertex,
        workgroup: [1, 1, 1],
        code: wave64_code.clone(),
        inputs: Vec::new(),
        exports: vec![NyxsExport {
            block: 0,
            inst: 0,
            target: NyxsExportTarget::Position(0),
            vgprs: [0, 0, 0, 0],
            done: true,
            compressed: false,
        }],
        root_shapes: Vec::new(),
        sgpr_bindings: Vec::new(),
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: true,
        has_static_samplers: false,
    }
    .encode();
    let ps_nyxs = NyxsShaderPackage {
        stage: ShaderStage::Fragment,
        workgroup: [1, 1, 1],
        code: wave64_code,
        inputs: Vec::new(),
        exports: vec![NyxsExport {
            block: 0,
            inst: 0,
            target: NyxsExportTarget::Color(0),
            vgprs: [0, 0, 0, 0],
            done: true,
            compressed: false,
        }],
        root_shapes: Vec::new(),
        sgpr_bindings: Vec::new(),
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: true,
        has_static_samplers: false,
    }
    .encode();

    let (hr, pso) = make_pso(&vs_nyxs, &ps_nyxs, DXGI_FORMAT_UNKNOWN, 0, 0, 0);
    assert_eq!(hr, S_OK);
    let calls = host.take_calls();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].is_ex);
    assert_eq!(calls[0].topology, PrimitiveTopology::TriangleList);
    assert_eq!(calls[0].vertex_subgroup_size, Some(64));
    assert_eq!(calls[0].fragment_subgroup_size, Some(64));

    let pso = pso.expect("pso object");
    let PipelineKind::Graphics(tmpl) = &pso.state.kind else {
        panic!("expected graphics pipeline");
    };
    assert_eq!(tmpl.effective_vertex_subgroup_size(), Some(64));
    assert_eq!(tmpl.fragment_subgroup_size(), Some(64));
    tmpl.get_or_create_owned(
        &dyn_host,
        &dev.state.deferred_host_handle_reaper,
        PrimitiveTopology::TriangleStrip,
    )
    .expect("lazy strip variant");
    let lazy_calls = host.take_calls();
    assert_eq!(lazy_calls.len(), 1);
    assert!(lazy_calls[0].is_ex);
    assert_eq!(lazy_calls[0].topology, PrimitiveTopology::TriangleStrip);
    assert_eq!(lazy_calls[0].vertex_subgroup_size, Some(64));
    assert_eq!(lazy_calls[0].fragment_subgroup_size, Some(64));
}

#[test]
fn create_root_signature_failure_branches_return_expected_hresults() {
    use crate::com::{E_NOINTERFACE, IID_ID3D12ROOT_SIGNATURE, IID_ID3DBLOB};
    use crate::root_sig::RootParamMeta;

    let proxy = Arc::new(ProxyHost::new());
    let host: Arc<dyn HostGpu> = proxy.clone();
    let dev = create_device(host);
    let create_rs = unsafe { (*dev.vtbl).create_root_signature };

    // 1. Null out-pointer -> E_POINTER.
    let hr_ptr = unsafe {
        create_rs(
            dev.as_ptr() as *mut c_void,
            0,
            std::ptr::null(),
            0,
            &IID_ID3D12ROOT_SIGNATURE,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(hr_ptr, E_POINTER);

    // 2. Null/empty blob -> E_INVALIDARG (stage="arg").
    let mut out: *mut c_void = std::ptr::dangling_mut();
    let hr_empty = unsafe {
        create_rs(
            dev.as_ptr() as *mut c_void,
            0,
            std::ptr::null(),
            0,
            &IID_ID3D12ROOT_SIGNATURE,
            &mut out,
        )
    };
    assert_eq!(hr_empty, E_INVALIDARG);
    assert!(out.is_null());

    // 3. Invalid NYRS blob -> E_INVALIDARG (stage="decode").
    let bad = *b"BAD!";
    let mut out: *mut c_void = std::ptr::dangling_mut();
    let hr_decode = unsafe {
        create_rs(
            dev.as_ptr() as *mut c_void,
            0,
            bad.as_ptr() as *const c_void,
            bad.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut out,
        )
    };
    assert_eq!(hr_decode, E_INVALIDARG);
    assert!(out.is_null());

    // 4. Overlapping root CBV registers -> host rejection -> E_FAIL (stage="host").
    proxy.set_fail_create_root_signature(Some(GpuError::InvalidArgument(
        "overlapping root parameter registers",
    )));
    let overlapping = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    }
    .encode();
    let mut out: *mut c_void = std::ptr::dangling_mut();
    let hr_host = unsafe {
        create_rs(
            dev.as_ptr() as *mut c_void,
            0,
            overlapping.as_ptr() as *const c_void,
            overlapping.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut out,
        )
    };
    assert_eq!(hr_host, E_FAIL);
    assert!(out.is_null());
    proxy.set_fail_create_root_signature(None);

    // 5. Unsupported RIID on valid NYRS -> E_NOINTERFACE (stage="com").
    let valid = NyrsRootSignature::default().encode();
    let mut out: *mut c_void = std::ptr::dangling_mut();
    let hr_com = unsafe {
        create_rs(
            dev.as_ptr() as *mut c_void,
            0,
            valid.as_ptr() as *const c_void,
            valid.len(),
            &IID_ID3DBLOB,
            &mut out,
        )
    };
    assert_eq!(hr_com, E_NOINTERFACE);
    assert!(out.is_null());
}

#[test]
fn create_resource_failure_diagnostics_capture_all_entry_points() {
    use crate::com::IID_ID3D12RESOURCE;
    use crate::trace::{
        ResourceHeapDiag, ResourceInitialSpecDiag, format_create_resource_failure,
        with_captured_create_resource_failures,
    };
    use crate::types::{
        D3D12_RESOURCE_DESC1, D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    struct ResourceDiagHost {
        inner: MockHost,
        features: Features,
        fail_buffer: Mutex<Option<GpuError>>,
        fail_placed_texture: Mutex<Option<GpuError>>,
    }

    impl ResourceDiagHost {
        fn new(placed_resources: bool, sparse_resources: bool) -> Self {
            let inner = MockHost::new();
            let mut features = *inner.features();
            features.placed_resources = placed_resources;
            features.sparse_resources = sparse_resources;
            Self {
                inner,
                features,
                fail_buffer: Mutex::new(None),
                fail_placed_texture: Mutex::new(None),
            }
        }
    }

    impl HostGpu for ResourceDiagHost {
        forward_hostgpu_rest!();

        fn features(&self) -> &Features {
            &self.features
        }

        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            if let Some(err) = *self.fail_buffer.lock().unwrap() {
                return Err(err);
            }
            self.inner.create_buffer(desc)
        }

        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }

        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }

        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }

        fn create_placed_texture(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &TextureDesc,
        ) -> GpuResult<TextureId> {
            if let Some(err) = *self.fail_placed_texture.lock().unwrap() {
                return Err(err);
            }
            self.inner.create_placed_texture(heap, offset, desc)
        }

        fn buffer_memory_requirements(
            &self,
            _desc: &BufferDesc,
        ) -> GpuResult<gantry_host_api::resource::MemoryRequirements> {
            Ok(gantry_host_api::resource::MemoryRequirements {
                size: 4096,
                alignment: 65_536,
            })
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

        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }

        fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissor)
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

        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first_slot: u32,
            descriptors: &[gantry_host_api::descriptor::Descriptor],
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
    }

    let buf_desc = D3D12_RESOURCE_DESC::buffer(1024, D3D12_RESOURCE_FLAG_NONE);
    let tex_desc = D3D12_RESOURCE_DESC::texture_2d(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 1);
    let tex_desc1 = D3D12_RESOURCE_DESC1::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        64,
        64,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let mut tex_desc1_feedback = tex_desc1;
    tex_desc1_feedback.sampler_feedback_mip_region.width = 1;
    let buf_desc1 = D3D12_RESOURCE_DESC1::buffer(1024, D3D12_RESOURCE_FLAG_NONE);
    let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);

    let win_host = Arc::new(ResourceDiagHost::new(true, false));
    let win_dev = create_device(win_host.clone());
    let win_this = win_dev.as_ptr() as *mut c_void;

    // Create a synthetic heap for placed-resource tests.
    let heap_desc = D3D12_HEAP_DESC {
        size_in_bytes: 256 * 1024,
        properties: hp,
        alignment: 65_536,
        flags: D3D12_HEAP_FLAG_NONE,
    };
    let heap_com = new_memory_heap(
        win_host.clone(),
        HeapId::new(1, 0),
        heap_desc,
        MemoryClass::Device,
    );
    let heap_ptr = heap_com.as_ptr() as *mut c_void;

    let (_, win_diags) = with_captured_create_resource_failures(|| {
        let mut out: *mut c_void = std::ptr::null_mut();

        // Stubs: slots 30, 53, 55.
        assert_eq!(
            unsafe { ((*win_dev.vtbl).create_reserved_resource)(win_this, 0, 0, 0) },
            E_NOTIMPL
        );
        assert_eq!(
            unsafe { ((*win_dev.vtbl).create_committed_resource1)(win_this, 0, 0, 0) },
            E_NOTIMPL
        );
        assert_eq!(
            unsafe { ((*win_dev.vtbl).create_reserved_resource1)(win_this, 0, 0, 0) },
            E_NOTIMPL
        );

        // Slot 27: CreateCommittedResource host buffer failure (preserves E_FAIL).
        *win_host.fail_buffer.lock().unwrap() = Some(GpuError::OutOfMemory);
        let hr27 = unsafe {
            ((*win_dev.vtbl).create_committed_resource)(
                win_this,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &buf_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        };
        assert_eq!(hr27, E_FAIL);
        *win_host.fail_buffer.lock().unwrap() = None;

        // Slot 29: CreatePlacedResource host placed texture failure.
        *win_host.fail_placed_texture.lock().unwrap() =
            Some(GpuError::Unsupported("no placed tex"));
        let hr29 = unsafe {
            ((*win_dev.vtbl).create_placed_resource)(
                win_this,
                heap_ptr,
                0,
                &tex_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        };
        assert_eq!(hr29, E_NOTIMPL);
        *win_host.fail_placed_texture.lock().unwrap() = None;

        // Slot 69: CreateCommittedResource2 invalid_desc1 (non-zero feedback region).
        let hr69 = unsafe {
            ((*win_dev.vtbl).create_committed_resource2)(
                win_this,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc1_feedback,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        };
        assert_eq!(hr69, E_NOTIMPL);

        // Slot 70: CreatePlacedResource1 probe with out-of-bounds offset.
        let hr70 = unsafe {
            ((*win_dev.vtbl).create_placed_resource1)(
                win_this,
                heap_ptr,
                heap_desc.size_in_bytes,
                &buf_desc1,
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(hr70, E_INVALIDARG);

        // Slot 76: CreateCommittedResource3 castable formats notimpl.
        let cast_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
        let hr76 = unsafe {
            ((*win_dev.vtbl).create_committed_resource3)(
                win_this,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc1,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                1,
                &cast_fmt,
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        };
        assert_eq!(hr76, E_NOTIMPL);

        // Slot 77: CreatePlacedResource2 invalid barrier layout for buffer.
        let hr77 = unsafe {
            ((*win_dev.vtbl).create_placed_resource2)(
                win_this,
                heap_ptr,
                0,
                &buf_desc1,
                1,
                std::ptr::null(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        };
        assert_eq!(hr77, E_INVALIDARG);

        // Slot 78: CreateReservedResource2 sparse not supported.
        let reserved_tex = D3D12_RESOURCE_DESC {
            layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            ..tex_desc
        };
        let hr78 = unsafe {
            ((*win_dev.vtbl).create_reserved_resource2)(
                win_this,
                &reserved_tex as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                0,
                0,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                &mut out as *mut *mut c_void as usize,
            )
        };
        assert_eq!(hr78, E_NOTIMPL);
    });

    drop(heap_com);

    assert_eq!(win_diags.len(), 10);
    assert_eq!(
        (win_diags[0].method, win_diags[0].slot, win_diags[0].stage),
        ("CreateReservedResource", 30, "stub_notimpl")
    );
    assert_eq!(
        (win_diags[1].method, win_diags[1].slot, win_diags[1].stage),
        ("CreateCommittedResource1", 53, "stub_notimpl")
    );
    assert_eq!(
        (win_diags[2].method, win_diags[2].slot, win_diags[2].stage),
        ("CreateReservedResource1", 55, "stub_notimpl")
    );
    assert_eq!(win_diags[3].slot, 27);
    assert_eq!(win_diags[3].stage, "host_create_buffer_failed");
    assert_eq!(win_diags[3].hr, E_FAIL);
    assert_eq!(win_diags[3].host_error, Some(GpuError::OutOfMemory));
    assert_eq!(win_diags[3].footprint_bytes, Some(65_536));
    assert_eq!(win_diags[3].memory_class, Some(MemoryClass::Device));

    assert_eq!(win_diags[4].slot, 29);
    assert_eq!(win_diags[4].stage, "host_create_placed_texture_failed");
    assert_eq!(
        win_diags[4].host_error,
        Some(GpuError::Unsupported("no placed tex"))
    );
    assert!(matches!(
        win_diags[4].heap,
        Some(ResourceHeapDiag::Placed { .. })
    ));

    assert_eq!(win_diags[5].slot, 69);
    assert_eq!(win_diags[5].stage, "invalid_desc1");
    assert!(win_diags[5].desc.is_some());

    assert_eq!(win_diags[6].slot, 70);
    assert_eq!(win_diags[6].stage, "heap_offset_invalid");
    assert!(win_diags[6].footprint_bytes.is_some());
    assert!(win_diags[6].alloc_align.is_some());

    assert_eq!(win_diags[7].slot, 76);
    assert_eq!(win_diags[7].stage, "castable_formats_notimpl");
    assert_eq!(win_diags[7].castable_formats, 1);

    assert_eq!(win_diags[8].slot, 77);
    assert_eq!(win_diags[8].stage, "invalid_barrier_layout");
    assert_eq!(
        win_diags[8].initial,
        Some(ResourceInitialSpecDiag::Layout(1))
    );

    assert_eq!(win_diags[9].slot, 78);
    assert_eq!(win_diags[9].stage, "sparse_not_supported");

    // Xbox slots 127 & 133.
    let xbox_host = Arc::new(ResourceDiagHost::new(true, true));
    let xbox_dev = create_device_with_callbacks_and_origin(
        xbox_host.clone(),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let xbox_this = xbox_dev.as_ptr() as *mut c_void;
    let sentinel_location: usize = 0x1234_5678_9abc_0000;

    let (_, xbox_diags) = with_captured_create_resource_failures(|| {
        let mut out: *mut c_void = std::ptr::null_mut();

        // Slot 127: host_create_buffer_failed with DeviceLost.
        *xbox_host.fail_buffer.lock().unwrap() = Some(GpuError::DeviceLost);
        let hr127 = unsafe {
            dev_xbox_create_committed_resource3(
                xbox_this,
                &hp as *const D3D12_HEAP_PROPERTIES as usize,
                D3D12_HEAP_FLAG_NONE as usize,
                &buf_desc as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                0,
                0,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                &mut out as *mut *mut c_void as usize,
            )
        };
        assert_eq!(hr127, E_FAIL);

        // Slot 133: null ResourceLocation -> null_arg, locationPresent=false.
        let hr133_null = unsafe {
            dev_xbox_create_placed_resource_x(
                xbox_this,
                0,
                &buf_desc as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                &mut out as *mut *mut c_void as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr133_null, E_INVALIDARG);

        // Slot 133: host_create_buffer_failed with DeviceLost; raw location must never appear.
        let hr133_host = unsafe {
            dev_xbox_create_placed_resource_x(
                xbox_this,
                sentinel_location,
                &buf_desc as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                &mut out as *mut *mut c_void as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr133_host, E_FAIL);
    });

    assert_eq!(xbox_diags.len(), 3);
    assert_eq!(xbox_diags[0].slot, 127);
    assert_eq!(xbox_diags[0].stage, "host_create_buffer_failed");
    assert_eq!(xbox_diags[0].host_error, Some(GpuError::DeviceLost));

    assert_eq!(xbox_diags[1].slot, 133);
    assert_eq!(xbox_diags[1].stage, "null_arg");
    assert_eq!(
        xbox_diags[1].heap,
        Some(ResourceHeapDiag::XboxPlacedX {
            memory_class: MemoryClass::Device,
            location_present: false,
        })
    );

    assert_eq!(xbox_diags[2].slot, 133);
    assert_eq!(xbox_diags[2].stage, "host_create_buffer_failed");
    assert_eq!(xbox_diags[2].host_error, Some(GpuError::DeviceLost));
    assert_eq!(
        xbox_diags[2].heap,
        Some(ResourceHeapDiag::XboxPlacedX {
            memory_class: MemoryClass::Device,
            location_present: true,
        })
    );
    let formatted_x = format_create_resource_failure(&xbox_diags[2]);
    assert!(
        formatted_x.contains("locationPresent=true"),
        "{formatted_x}"
    );
    assert!(!formatted_x.contains("12345678"), "{formatted_x}");
    assert!(!formatted_x.contains("9abc"), "{formatted_x}");
}

#[test]
fn depth_uav_view_and_sync_trace_end_to_end() {
    use crate::cmdlist::ID3D12GraphicsCommandList;
    use crate::com::{
        IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12GRAPHICS_COMMAND_LIST,
        IID_ID3D12RESOURCE,
    };
    use crate::heap::ID3D12DescriptorHeap;
    use crate::trace::{
        format_depth_uav_sync_op, format_depth_uav_view, with_captured_depth_uav_sync_ops,
        with_captured_depth_uav_views,
    };
    use crate::types::{
        D3D12_CLEAR_FLAG_DEPTH, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_RESOURCE_BARRIER,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_TEXTURE_COPY_LOCATION, DXGI_FORMAT_D32_FLOAT,
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16_TYPELESS,
        DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS,
    };

    let host = Arc::new(MockHost::new());
    let dev = create_device(host.clone());
    let dev_this = dev.as_ptr() as *mut c_void;

    // Create CBV_SRV_UAV (shader-visible) and DSV descriptor heaps.
    let mut srv_heap_ptr: *mut c_void = std::ptr::null_mut();
    let srv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 8,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_descriptor_heap)(
                dev_this,
                &srv_heap_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut srv_heap_ptr,
            )
        },
        S_OK
    );
    let srv_heap = unsafe { ID3D12DescriptorHeap::from_raw(srv_heap_ptr) }.unwrap();
    let srv_cpu0 = unsafe { ((*srv_heap.vtbl).get_cpu_handle)(srv_heap_ptr) };
    let srv_gpu0 = unsafe { ((*srv_heap.vtbl).get_gpu_handle)(srv_heap_ptr) };
    let srv_inc = unsafe {
        ((*dev.vtbl).get_descriptor_handle_increment_size)(
            dev_this,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        )
    } as usize;

    let mut dsv_heap_ptr: *mut c_void = std::ptr::null_mut();
    let dsv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        num_descriptors: 4,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        node_mask: 0,
    };
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_descriptor_heap)(
                dev_this,
                &dsv_heap_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut dsv_heap_ptr,
            )
        },
        S_OK
    );
    let dsv_heap = unsafe { ID3D12DescriptorHeap::from_raw(dsv_heap_ptr) }.unwrap();
    let dsv_cpu0 = unsafe { ((*dsv_heap.vtbl).get_cpu_handle)(dsv_heap_ptr) };

    let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);

    let mut r16_uav_desc = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R16_TYPELESS,
        128,
        64,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    r16_uav_desc.mip_levels = 2;
    let mut r16_res_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_committed_resource)(
                dev_this,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &r16_uav_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut r16_res_ptr,
            )
        },
        S_OK
    );

    let r32_ds_desc = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R32_TYPELESS,
        256,
        128,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    );
    let mut r32_res_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_committed_resource)(
                dev_this,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &r32_ds_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut r32_res_ptr,
            )
        },
        S_OK
    );

    let color_desc = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        64,
        64,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    let mut color_res_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_committed_resource)(
                dev_this,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &color_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut color_res_ptr,
            )
        },
        S_OK
    );

    // Xbox device + descriptor heap for slots 70/71.
    let xbox_host = Arc::new(MockHost::new());
    let xbox_dev = create_device_with_callbacks_and_origin(
        xbox_host.clone(),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let xbox_this = xbox_dev.as_ptr() as *mut c_void;
    let mut x_heap_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*xbox_dev.vtbl).create_descriptor_heap)(
                xbox_this,
                &srv_heap_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut x_heap_ptr,
            )
        },
        S_OK
    );
    let x_heap = unsafe { ID3D12DescriptorHeap::from_raw(x_heap_ptr) }.unwrap();
    let x_cpu0 = unsafe { ((*x_heap.vtbl).get_cpu_handle)(x_heap_ptr) };

    let srv_r16_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R16_FLOAT,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 0,
        num_elements_or_mips: 2,
        structure_byte_stride: 0,
    };
    let srv_color_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 0,
        num_elements_or_mips: 1,
        structure_byte_stride: 0,
    };
    let uav_r16_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R16_FLOAT,
        view_dimension: 4,
        first_element_or_mip: 1,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };
    let dsv_r32_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_D32_FLOAT,
        view_dimension: 3,
        flags: 0,
        mip_slice: 0,
        ..Default::default()
    };
    let srv_x_r32 = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        format: DXGI_FORMAT_R32_FLOAT,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        gpu_virtual_address: 0x1000_0000,
        ..Default::default()
    };
    let uav_x_r16 = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_R16_FLOAT,
        view_dimension: 4,
        gpu_virtual_address: 0x2000_0000,
        ..Default::default()
    };

    let (_, views) = with_captured_depth_uav_views(|| {
        // Slot 18: typeless R16 texture -> recorded.
        unsafe {
            ((*dev.vtbl).create_shader_resource_view)(
                dev_this,
                r16_res_ptr,
                &srv_r16_desc,
                srv_cpu0,
            );
        }
        // Slot 18: color control texture -> NOT recorded.
        unsafe {
            ((*dev.vtbl).create_shader_resource_view)(
                dev_this,
                color_res_ptr,
                &srv_color_desc,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc,
                },
            );
        }
        // Slot 19: typeless R16 texture -> recorded.
        unsafe {
            ((*dev.vtbl).create_unordered_access_view)(
                dev_this,
                r16_res_ptr,
                std::ptr::null_mut(),
                &uav_r16_desc,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 2,
                },
            );
        }
        // Slot 21: typeless R32 texture -> recorded.
        unsafe {
            ((*dev.vtbl).create_depth_stencil_view)(dev_this, r32_res_ptr, &dsv_r32_desc, dsv_cpu0);
        }
        // Slot 21 on typeless R16 UAV texture (for ClearDepthStencilView sync trace).
        let dsv_inc = unsafe {
            ((*dev.vtbl).get_descriptor_handle_increment_size)(
                dev_this,
                D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            )
        } as usize;
        let dsv_r16_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            format: DXGI_FORMAT_R16_FLOAT,
            view_dimension: 3,
            flags: 0,
            mip_slice: 0,
            ..Default::default()
        };
        unsafe {
            ((*dev.vtbl).create_depth_stencil_view)(
                dev_this,
                r16_res_ptr,
                &dsv_r16_desc,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: dsv_cpu0.ptr + dsv_inc,
                },
            );
        }
        // Slot 70: Xbox typeless R32 texture -> recorded.
        let hr70 = unsafe {
            dev_xbox_create_shader_resource_view_x(
                xbox_this,
                &r32_ds_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
                &srv_x_r32 as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                x_cpu0.ptr as *const D3D12_RESOURCE_DESC1,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(hr70, S_OK);
        // Slot 71: Xbox typeless R16 texture -> recorded.
        unsafe {
            dev_xbox_create_unordered_access_view_x(
                xbox_this,
                &r16_uav_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
                &uav_x_r16 as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: x_cpu0.ptr + srv_inc,
                },
            );
        }
        // Slot 18 incompatible view format exit -> records exact host error reason.
        let srv_r16_mismatch = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_R16_UNORM,
            ..srv_r16_desc
        };
        unsafe {
            ((*dev.vtbl).create_shader_resource_view)(
                dev_this,
                r16_res_ptr,
                &srv_r16_mismatch,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 3,
                },
            );
        }
        // Slot 70 failure exit: null VA -> recorded with null_written.
        let mut srv_x_null = srv_x_r32;
        srv_x_null.gpu_virtual_address = 0;
        let _ = unsafe {
            dev_xbox_create_shader_resource_view_x(
                xbox_this,
                &r32_ds_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
                &srv_x_null as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                (x_cpu0.ptr + srv_inc * 2) as *const D3D12_RESOURCE_DESC1,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        };
    });

    assert_eq!(views.len(), 8, "captured views: {views:?}");
    for v in &views {
        let line = format_depth_uav_view(v);
        assert!(!line.contains("0x"), "{line}");
        assert!(!line.contains("this="), "{line}");
        assert!(!line.contains("dest="), "{line}");
        assert!(!line.contains("va="), "{line}");
    }

    // Slot 18
    assert_eq!(views[0].slot, 18);
    assert_eq!(views[0].method, "CreateShaderResourceView");
    assert_eq!(views[0].res_dxgi_fmt, DXGI_FORMAT_R16_TYPELESS);
    assert_eq!(
        views[0].res_flags,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    );
    assert_eq!(
        (
            views[0].res_width,
            views[0].res_height,
            views[0].res_depth_or_array,
            views[0].res_mips
        ),
        (128, 64, 1, 2)
    );
    assert_eq!(views[0].view_dim, D3D12_SRV_DIMENSION_TEXTURE2D);
    assert_eq!(views[0].view_dxgi_fmt, DXGI_FORMAT_R16_FLOAT);
    assert_eq!(views[0].resolved_fmt, "R16Float");
    assert_eq!(views[0].base_mip, 0);
    assert_eq!(views[0].mip_count, 2);
    assert_eq!(views[0].base_layer, 0);
    assert_eq!(views[0].layer_count, 1);
    assert_eq!(views[0].status, "ok");

    // Slot 19
    assert_eq!(views[1].slot, 19);
    assert_eq!(views[1].method, "CreateUnorderedAccessView");
    assert_eq!(views[1].res_dxgi_fmt, DXGI_FORMAT_R16_TYPELESS);
    assert_eq!(views[1].view_dxgi_fmt, DXGI_FORMAT_R16_FLOAT);
    assert_eq!(views[1].resolved_fmt, "R16Float");
    assert_eq!(views[1].base_mip, 1);
    assert_eq!(views[1].mip_count, 1);
    assert_eq!(views[1].status, "ok");

    // Slot 21 (R32_TYPELESS DS)
    assert_eq!(views[2].slot, 21);
    assert_eq!(views[2].method, "CreateDepthStencilView");
    assert_eq!(views[2].res_dxgi_fmt, DXGI_FORMAT_R32_TYPELESS);
    assert_eq!(views[2].res_flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    assert_eq!(views[2].view_dim, 3);
    assert_eq!(views[2].view_dxgi_fmt, DXGI_FORMAT_D32_FLOAT);
    assert_eq!(views[2].resolved_fmt, "D32Float");
    assert_eq!(views[2].status, "ok");

    // Slot 21 (R16_TYPELESS UAV)
    assert_eq!(views[3].slot, 21);
    assert_eq!(views[3].res_dxgi_fmt, DXGI_FORMAT_R16_TYPELESS);
    assert_eq!(
        views[3].res_flags,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    );
    assert_eq!(views[3].status, "ok");

    // Slot 70
    assert_eq!(views[4].slot, 70);
    assert_eq!(views[4].method, "XboxCreateShaderResourceViewX");
    assert_eq!(views[4].res_dxgi_fmt, DXGI_FORMAT_R32_TYPELESS);
    assert_eq!(views[4].view_dxgi_fmt, DXGI_FORMAT_R32_FLOAT);
    assert_eq!(views[4].resolved_fmt, "R32Float");
    assert_eq!(views[4].status, "ok");

    // Slot 71
    assert_eq!(views[5].slot, 71);
    assert_eq!(views[5].method, "XboxCreateUnorderedAccessViewX");
    assert_eq!(views[5].res_dxgi_fmt, DXGI_FORMAT_R16_TYPELESS);
    assert_eq!(views[5].view_dxgi_fmt, DXGI_FORMAT_R16_FLOAT);
    assert_eq!(views[5].resolved_fmt, "R16Float");
    assert_eq!(views[5].status, "ok");

    // Slot 18 incompatible view format exit
    assert_eq!(views[6].slot, 18);
    assert_eq!(views[6].view_dxgi_fmt, DXGI_FORMAT_R16_UNORM);
    assert_eq!(views[6].resolved_fmt, "R16Unorm");
    assert_eq!(
        views[6].status,
        "view format is incompatible with the texture"
    );

    // Slot 70 null VA exit
    assert_eq!(views[7].slot, 70);
    assert_eq!(views[7].status, "null_written");

    // Now verify depth_uav_sync capture on command list operations.
    let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_allocator)(
                dev_this,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            )
        },
        S_OK
    );
    let mut list_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_list)(
                dev_this,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut list_ptr,
            )
        },
        S_OK
    );
    let list = unsafe { ID3D12GraphicsCommandList::from_raw(list_ptr) }.unwrap();
    let barriers = [
        D3D12_RESOURCE_BARRIER::transition(
            r16_res_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3D12_RESOURCE_BARRIER::uav(r16_res_ptr),
        // Pure-depth R32_TYPELESS | ALLOW_DEPTH_STENCIL: depth->SRV transition recorded;
        // UAV barrier excluded (no ALLOW_UNORDERED_ACCESS).
        D3D12_RESOURCE_BARRIER::transition(
            r32_res_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3D12_RESOURCE_BARRIER::uav(r32_res_ptr),
        // Control barriers on color texture -> NOT recorded.
        D3D12_RESOURCE_BARRIER::transition(
            color_res_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3D12_RESOURCE_BARRIER::uav(color_res_ptr),
    ];
    let uav_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: srv_cpu0.ptr + srv_inc * 2,
    };
    let uav_gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: srv_gpu0.ptr + (srv_inc * 2) as u64,
    };
    let clear_uint = [0u32; 4];
    let src_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(r16_res_ptr, 0);
    let dst_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(color_res_ptr, 0);

    let dsv_inc = unsafe {
        ((*dev.vtbl).get_descriptor_handle_increment_size)(dev_this, D3D12_DESCRIPTOR_HEAP_TYPE_DSV)
    } as usize;
    let dsv_r16_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: dsv_cpu0.ptr + dsv_inc,
    };
    let (_, sync_ops) = with_captured_depth_uav_sync_ops(|| unsafe {
        ((*list.vtbl).resource_barrier)(list_ptr, barriers.len() as u32, barriers.as_ptr());
        ((*list.vtbl).clear_depth_stencil_view)(
            list_ptr,
            dsv_r16_cpu,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            0,
            std::ptr::null(),
        );
        // Pure-depth R32_TYPELESS | ALLOW_DEPTH_STENCIL DSV clear -> recorded.
        ((*list.vtbl).clear_depth_stencil_view)(
            list_ptr,
            dsv_cpu0,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            0,
            std::ptr::null(),
        );
        ((*list.vtbl).clear_unordered_access_view_uint)(
            list_ptr,
            uav_gpu,
            uav_cpu,
            r16_res_ptr,
            &clear_uint,
            0,
            std::ptr::null(),
        );
        ((*list.vtbl).copy_texture_region)(list_ptr, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
        ((*list.vtbl).copy_resource)(list_ptr, color_res_ptr, r16_res_ptr);
    });

    assert_eq!(sync_ops.len(), 8, "captured sync ops: {sync_ops:?}");
    for s in &sync_ops {
        let line = format_depth_uav_sync_op(s);
        assert!(!line.contains("0x"), "{line}");
    }
    assert_eq!(sync_ops[0].op, "ResourceBarrierTransition");
    assert_eq!(sync_ops[0].sync_dir, "depth_to_uav");
    assert_eq!(sync_ops[1].op, "ResourceBarrierUav");
    assert_eq!(sync_ops[1].sync_dir, "uav_barrier");
    assert_eq!(sync_ops[2].op, "ResourceBarrierTransition");
    assert_eq!(sync_ops[2].res_dxgi_fmt, DXGI_FORMAT_R32_TYPELESS);
    assert_eq!(
        sync_ops[2].res_flags,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
    );
    assert_eq!(sync_ops[2].sync_dir, "depth_to_srv");
    assert_eq!(sync_ops[3].op, "ClearDepthStencilView");
    assert_eq!(sync_ops[3].res_dxgi_fmt, DXGI_FORMAT_R16_TYPELESS);
    assert_eq!(sync_ops[3].sync_dir, "clear_dsv");
    assert_eq!(sync_ops[4].op, "ClearDepthStencilView");
    assert_eq!(sync_ops[4].res_dxgi_fmt, DXGI_FORMAT_R32_TYPELESS);
    assert_eq!(
        sync_ops[4].res_flags,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
    );
    assert_eq!(sync_ops[4].sync_dir, "clear_dsv");
    assert_eq!(sync_ops[5].op, "ClearUnorderedAccessViewUint");
    assert_eq!(sync_ops[5].sync_dir, "clear_uav");
    assert_eq!(sync_ops[6].op, "CopyTextureRegion");
    assert_eq!(sync_ops[6].sync_dir, "copy_src");
    assert_eq!(sync_ops[7].op, "CopyResource");
    assert_eq!(sync_ops[7].sync_dir, "copy_src");

    // Release COM objects through each object's own IUnknown vtable.
    let release_com = |ptr: *mut c_void| unsafe {
        let vtbl = *(ptr as *const *const crate::com::IUnknownVtbl);
        ((*vtbl).release)(ptr);
    };
    release_com(list_ptr);
    release_com(alloc_ptr);
    release_com(color_res_ptr);
    release_com(r32_res_ptr);
    release_com(r16_res_ptr);
    release_com(dsv_heap_ptr);
    release_com(srv_heap_ptr);
    release_com(x_heap_ptr);
}

#[test]
fn xbox_slot133_dual_depth_uav_lifecycle_views_and_coherence() {
    use std::sync::Mutex as StdMutex;

    use gantry_host_api::command::{Barrier, BarrierTarget, ClearColor, TextureCopy};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{SubresourceRange, TextureAspect, TextureDesc as GTextureDesc};
    use gantry_host_api::{CommandListId, TextureViewId};

    use crate::com::E_NOTIMPL;
    use crate::resource::DirtyState;
    use crate::trace::{with_captured_depth_uav_sync_ops, with_captured_depth_uav_views};
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_BARRIER,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_TEXTURE_COPY_LOCATION, DXGI_FORMAT_D16_UNORM,
        DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R16_UNORM,
    };

    #[derive(Default)]
    struct RecordedOps {
        created_textures: Vec<(TextureId, GTextureDesc)>,
        destroyed_textures: Vec<TextureId>,
        created_views: Vec<(TextureViewId, TextureViewDesc)>,
        barriers: Vec<Barrier>,
        copies: Vec<TextureCopy>,
        clear_colors: Vec<(TextureId, SubresourceRange, ClearColor)>,
        clear_depths: Vec<TextureViewId>,
    }

    struct DualCopyRecordingHost {
        inner: MockHost,
        features: Features,
        ops: StdMutex<RecordedOps>,
    }

    impl DualCopyRecordingHost {
        fn new() -> Arc<Self> {
            let inner = MockHost::new();
            let mut features = *inner.features();
            features.placed_resources = true;
            features.transfer_clears_and_resolve = true;
            Arc::new(Self {
                inner,
                features,
                ops: StdMutex::new(RecordedOps::default()),
            })
        }

        fn ops(&self) -> std::sync::MutexGuard<'_, RecordedOps> {
            self.ops.lock().unwrap_or_else(|p| p.into_inner())
        }
    }

    impl HostGpu for DualCopyRecordingHost {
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
        fn create_texture(&self, desc: &GTextureDesc) -> GpuResult<TextureId> {
            let id = self.inner.create_texture(desc)?;
            self.ops().created_textures.push((id, *desc));
            Ok(id)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.ops().destroyed_textures.push(texture);
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<GTextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            let id = self.inner.create_texture_view(desc)?;
            self.ops().created_views.push((id, *desc));
            Ok(id)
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
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn create_graphics_pipeline_ex(
            &self,
            desc: &GraphicsPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline_ex(desc)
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
            self.inner.barriers(list, barriers)?;
            self.ops().barriers.extend_from_slice(barriers);
            Ok(())
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            let src_desc = self.inner.texture_desc(copy.src.texture)?;
            let dst_desc = self.inner.texture_desc(copy.dst.texture)?;
            let is_depth_color = matches!(
                (src_desc.format, dst_desc.format),
                (
                    Format::D16Unorm,
                    Format::R16Unorm | Format::R16Uint | Format::R16Float
                ) | (
                    Format::R16Unorm | Format::R16Uint | Format::R16Float,
                    Format::D16Unorm
                ) | (
                    Format::D32Float,
                    Format::R32Float | Format::R32Uint | Format::R32Sint
                ) | (
                    Format::R32Float | Format::R32Uint | Format::R32Sint,
                    Format::D32Float
                )
            ) && matches!(
                (copy.src.subresource.aspect, copy.dst.subresource.aspect),
                (TextureAspect::Depth, TextureAspect::Color)
                    | (TextureAspect::Color, TextureAspect::Depth)
            );
            if is_depth_color {
                assert_eq!(src_desc.sample_count, 1);
                assert_eq!(dst_desc.sample_count, 1);
                assert!(src_desc.usage.copy_source);
                assert!(dst_desc.usage.copy_dest);
                self.ops().copies.push(*copy);
                Ok(())
            } else {
                self.inner.copy_texture(list, copy)?;
                self.ops().copies.push(*copy);
                Ok(())
            }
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
        fn clear_color_texture(
            &self,
            _list: CommandListId,
            texture: TextureId,
            subresource: SubresourceRange,
            color: ClearColor,
        ) -> GpuResult<()> {
            let desc = self.inner.texture_desc(texture)?;
            assert!(!desc.format.is_depth());
            assert_eq!(subresource.aspect, TextureAspect::Color);
            self.ops().clear_colors.push((texture, subresource, color));
            Ok(())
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
            self.inner.clear_depth_stencil(list, view, depth, stencil)?;
            self.ops().clear_depths.push(view);
            Ok(())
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
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissor)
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
        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            self.inner.create_heap(desc)
        }
        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }
        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
    }

    use crate::com::{
        IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12GRAPHICS_COMMAND_LIST,
        IID_ID3D12RESOURCE,
    };
    let host = DualCopyRecordingHost::new();
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let pc_dev = create_device(Arc::clone(&host_dyn));
    let xbox_dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host_dyn),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let pc_this = pc_dev.as_void_ptr();
    let xbox_this = xbox_dev.as_void_ptr();

    let make_desc =
        |fmt: DXGI_FORMAT, layers: u16, mips: u16, samples: u32, flags: u32| D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 768,
            height: 768,
            depth_or_array_size: layers,
            mip_levels: mips,
            format: fmt,
            sample_desc: DXGI_SAMPLE_DESC {
                count: samples,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags,
        };
    let dual_flags =
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let r16_dual_desc = make_desc(DXGI_FORMAT_R16_TYPELESS, 6, 1, 1, dual_flags);
    let r32_dual_desc = make_desc(DXGI_FORMAT_R32_TYPELESS, 6, 2, 1, dual_flags);
    let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);

    // 1. Strict PC D3D12 validation preserved across public slots.
    let mut out: *mut c_void = std::ptr::null_mut();
    let pc_committed_hr = unsafe {
        ((*pc_dev.vtbl).create_committed_resource)(
            pc_this,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &r16_dual_desc,
            D3D12_RESOURCE_STATE_COMMON,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out,
        )
    };
    assert_eq!(pc_committed_hr, E_INVALIDARG);
    assert!(out.is_null());

    let pc_reserved_hr = unsafe { ((*pc_dev.vtbl).create_reserved_resource)(pc_this, 0, 0, 0) };
    assert_eq!(pc_reserved_hr, E_NOTIMPL);
    assert!(out.is_null());

    let pc_reserved2_hr = unsafe {
        dev_create_reserved_resource2(
            pc_this,
            &r16_dual_desc as *const D3D12_RESOURCE_DESC as usize,
            D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
            0,
            0,
            0,
            0,
            &IID_ID3D12RESOURCE as *const GUID as usize,
            &mut out as *mut *mut c_void as usize,
        )
    };
    assert_eq!(pc_reserved2_hr, E_INVALIDARG);
    assert!(out.is_null());

    let heap_desc = D3D12_HEAP_DESC {
        size_in_bytes: 16 * 1024 * 1024,
        properties: hp,
        alignment: 65536,
        flags: D3D12_HEAP_FLAG_NONE,
    };
    let pc_heap = new_memory_heap(
        host_dyn.clone(),
        HeapId::new(1, 0),
        heap_desc,
        MemoryClass::Device,
    );
    let pc_heap_ptr = pc_heap.as_void_ptr();
    let pc_placed_hr = unsafe {
        ((*pc_dev.vtbl).create_placed_resource)(
            pc_this,
            pc_heap_ptr,
            0,
            &r16_dual_desc,
            D3D12_RESOURCE_STATE_COMMON,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out,
        )
    };
    assert_eq!(pc_placed_hr, E_INVALIDARG);
    assert!(out.is_null());

    // 2. Slot 133 accepts combined depth-stencil + UAV while PC paths reject them,
    //    and still rejects ALLOW_RENDER_TARGET, non-1D/2D, and MSAA + UAV.
    for (fmt, expected_fmt) in [
        (DXGI_FORMAT_R24G8_TYPELESS, Format::D24UnormS8Uint),
        (DXGI_FORMAT_D24_UNORM_S8_UINT, Format::D24UnormS8Uint),
        (DXGI_FORMAT_R32G8X24_TYPELESS, Format::D32FloatS8Uint),
        (DXGI_FORMAT_D32_FLOAT_S8X24_UINT, Format::D32FloatS8Uint),
        (DXGI_FORMAT_D16_UNORM_S8_UINT, Format::D32FloatS8Uint),
        (DXGI_FORMAT_D16_UNORM, Format::D16Unorm),
        (DXGI_FORMAT_D32_FLOAT, Format::D32Float),
    ] {
        let desc = make_desc(fmt, 1, 1, 1, dual_flags);
        assert!(matches!(
            xbox_slot133_dual_depth_uav_desc(&desc, ResourceState::Undefined),
            Some(Ok(GantryResourceDesc::Texture(_, actual))) if actual == expected_fmt
        ));
        let mut pc_out: *mut c_void = std::ptr::null_mut();
        let pc_hr = unsafe {
            ((*pc_dev.vtbl).create_committed_resource)(
                pc_this,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut pc_out,
            )
        };
        assert_eq!(pc_hr, E_INVALIDARG, "PC committed fmt {fmt} must fail");
        assert!(pc_out.is_null());
        let pc_placed = unsafe {
            ((*pc_dev.vtbl).create_placed_resource)(
                pc_this,
                pc_heap_ptr,
                0,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut pc_out,
            )
        };
        assert_eq!(pc_placed, E_INVALIDARG, "PC placed fmt {fmt} must fail");
        assert!(pc_out.is_null());
    }
    let rt_bad = make_desc(
        DXGI_FORMAT_R32G8X24_TYPELESS,
        1,
        1,
        1,
        dual_flags | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    );
    assert!(matches!(
        xbox_slot133_dual_depth_uav_desc(&rt_bad, ResourceState::Undefined),
        Some(Err(E_INVALIDARG))
    ));
    let dim3d_bad = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        ..make_desc(DXGI_FORMAT_R32G8X24_TYPELESS, 1, 1, 1, dual_flags)
    };
    assert!(matches!(
        xbox_slot133_dual_depth_uav_desc(&dim3d_bad, ResourceState::Undefined),
        Some(Err(E_INVALIDARG))
    ));
    let msaa_bad = make_desc(DXGI_FORMAT_R16_TYPELESS, 1, 1, 4, dual_flags);
    assert_eq!(
        unsafe {
            dev_xbox_create_placed_resource_x(
                xbox_this,
                0x4000_0000,
                &msaa_bad as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                &mut out as *mut *mut c_void as usize,
                0,
                0,
                0,
                0,
            )
        },
        E_NOTIMPL
    );

    // 3. Slot 133 accepts 768x768x6 R16_TYPELESS + DS|UAV and preserves GetDesc verbatim.
    let mut r16_res_ptr: *mut c_void = std::ptr::null_mut();
    let va1 = 0x5000_0000u64;
    assert_eq!(
        unsafe {
            dev_xbox_create_placed_resource_x(
                xbox_this,
                va1 as usize,
                &r16_dual_desc as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                &mut r16_res_ptr as *mut *mut c_void as usize,
                0,
                0,
                0,
                0,
            )
        },
        S_OK
    );
    let r16_res = unsafe { ID3D12Resource::from_raw(r16_res_ptr) }.unwrap();
    let mut got_desc = D3D12_RESOURCE_DESC::default();
    unsafe {
        ((*r16_res.vtbl).get_desc)(
            r16_res_ptr,
            &mut got_desc as *mut D3D12_RESOURCE_DESC as *mut c_void,
        );
    }
    assert_eq!(got_desc, r16_dual_desc);
    let dual_r16 = r16_res.state.inner.dual_depth_uav.clone().unwrap();
    assert_eq!(dual_r16.depth_format, Format::D16Unorm);
    assert!(
        dual_r16.storage_for_aspect(TextureAspect::Depth).is_none(),
        "companion must be lazy"
    );
    let primary_desc = host.texture_desc(dual_r16.depth_id).unwrap();
    assert!(primary_desc.usage.depth_stencil);
    assert!(primary_desc.usage.sampled);
    assert!(primary_desc.usage.copy_source);
    assert!(primary_desc.usage.copy_dest);
    assert!(!primary_desc.usage.unordered_access);

    // LIFO aliasing: register a second dual resource (R32_TYPELESS) at the same VA.
    let mut r32_res_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_xbox_create_placed_resource_x(
                xbox_this,
                va1 as usize,
                &r32_dual_desc as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                &mut r32_res_ptr as *mut *mut c_void as usize,
                0,
                0,
                0,
                0,
            )
        },
        S_OK
    );
    let r32_res = unsafe { ID3D12Resource::from_raw(r32_res_ptr) }.unwrap();
    let dual_r32 = r32_res.state.inner.dual_depth_uav.clone().unwrap();
    assert_eq!(
        xbox_dev
            .state
            .texture_addrs
            .resolve(va1)
            .unwrap()
            .texture_id,
        dual_r32.depth_id
    );

    // Create descriptor heaps (DSV + shader-visible CBV/SRV/UAV).
    let mut dsv_heap_ptr: *mut c_void = std::ptr::null_mut();
    let mut srv_heap_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*pc_dev.vtbl).create_descriptor_heap)(
                xbox_this,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                    num_descriptors: 4,
                    flags: 0,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut dsv_heap_ptr,
            )
        },
        S_OK
    );
    assert_eq!(
        unsafe {
            ((*pc_dev.vtbl).create_descriptor_heap)(
                xbox_this,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 16,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut srv_heap_ptr,
            )
        },
        S_OK
    );
    let dsv_heap = unsafe { crate::heap::ID3D12DescriptorHeap::from_raw(dsv_heap_ptr) }.unwrap();
    let srv_heap = unsafe { crate::heap::ID3D12DescriptorHeap::from_raw(srv_heap_ptr) }.unwrap();
    let dsv_cpu0 = unsafe { ((*dsv_heap.vtbl).get_cpu_handle)(dsv_heap_ptr) };
    let srv_cpu0 = unsafe { ((*srv_heap.vtbl).get_cpu_handle)(srv_heap_ptr) };
    let srv_gpu0 = unsafe { ((*srv_heap.vtbl).get_gpu_handle)(srv_heap_ptr) };
    let srv_inc = unsafe {
        ((*pc_dev.vtbl).get_descriptor_handle_increment_size)(
            xbox_this,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        )
    } as usize;

    // Create an Xbox command list and verify Barrier(-> UAV) before companion exists is safe.
    let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
    let mut list_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*pc_dev.vtbl).create_command_allocator)(
                xbox_this,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            )
        },
        S_OK
    );
    assert_eq!(
        unsafe {
            ((*pc_dev.vtbl).create_command_list)(
                xbox_this,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut list_ptr,
            )
        },
        S_OK
    );
    let list = unsafe { crate::cmdlist::ID3D12GraphicsCommandList::from_raw(list_ptr) }.unwrap();
    let b_uav_before_companion = D3D12_RESOURCE_BARRIER::transition(
        r16_res_ptr,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    unsafe {
        ((*list.vtbl).resource_barrier)(list_ptr, 1, &b_uav_before_companion);
    }
    assert!(
        host.ops().barriers.is_empty(),
        "barrier to UAV without companion must not emit invalid barrier on depth_id"
    );

    // 4. Views: DSV (array slice 2..3), UAV unknown (rejected), UAV R16_UNORM (locks companion),
    //    UAV R16_UINT (rejected), depth SRV (Cube), color SRV (R16_UNORM), slot 70/71 routed.
    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_D16_UNORM,
        view_dimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
        flags: 0,
        mip_slice: 0,
        first_array_slice: 2,
        array_size: 1,
    };
    let uav_unknown = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 5,
        first_element_or_mip: 2u64 << 32,
        num_elements_or_plane: 1,
        structure_byte_stride: 0,
    };
    let uav_r16_unorm = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R16_UNORM,
        view_dimension: 5,
        first_element_or_mip: 2u64 << 32,
        num_elements_or_plane: 1,
        structure_byte_stride: 0,
    };
    let uav_r16_uint = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R16_UINT,
        view_dimension: 5,
        first_element_or_mip: 2u64 << 32,
        num_elements_or_plane: 1,
        structure_byte_stride: 0,
    };
    let srv_depth_cube = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_D16_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 1u64 << 32,
        num_elements_or_mips: 0,
        structure_byte_stride: 0,
    };
    let srv_color_array = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R16_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 1u64 << 32,
        num_elements_or_mips: 1,
        structure_byte_stride: 3,
    };
    let srv_x_r32_color = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        format: DXGI_FORMAT_R32_FLOAT,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 2u64 << 32,
        num_elements_or_mips: 0,
        structure_byte_stride: 6,
        gpu_virtual_address: va1,
        ..Default::default()
    };
    let uav_x_r32_uint = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_R32_UINT,
        view_dimension: 5,
        first_element_or_mip: 0,
        num_elements_or_plane: 6,
        gpu_virtual_address: va1,
        ..Default::default()
    };
    let uav_x_r32_float = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_R32_FLOAT,
        view_dimension: 5,
        first_element_or_mip: 0,
        num_elements_or_plane: 6,
        gpu_virtual_address: va1,
        ..Default::default()
    };

    let (_, views) = with_captured_depth_uav_views(|| unsafe {
        ((*pc_dev.vtbl).create_depth_stencil_view)(xbox_this, r16_res_ptr, &dsv_desc, dsv_cpu0);
        ((*pc_dev.vtbl).create_unordered_access_view)(
            xbox_this,
            r16_res_ptr,
            std::ptr::null_mut(),
            &uav_unknown,
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: srv_cpu0.ptr },
        );
        ((*pc_dev.vtbl).create_unordered_access_view)(
            xbox_this,
            r16_res_ptr,
            std::ptr::null_mut(),
            &uav_r16_unorm,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: srv_cpu0.ptr + srv_inc,
            },
        );
        ((*pc_dev.vtbl).create_unordered_access_view)(
            xbox_this,
            r16_res_ptr,
            std::ptr::null_mut(),
            &uav_r16_uint,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: srv_cpu0.ptr + srv_inc * 2,
            },
        );
        ((*pc_dev.vtbl).create_shader_resource_view)(
            xbox_this,
            r16_res_ptr,
            &srv_depth_cube,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: srv_cpu0.ptr + srv_inc * 3,
            },
        );
        ((*pc_dev.vtbl).create_shader_resource_view)(
            xbox_this,
            r16_res_ptr,
            &srv_color_array,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: srv_cpu0.ptr + srv_inc * 4,
            },
        );
        // Slot 70/71 routed through placed VA (resolves LIFO top = r32_res!).
        let _ = dev_xbox_create_shader_resource_view_x(
            xbox_this,
            &r32_dual_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
            &srv_x_r32_color as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
            (srv_cpu0.ptr + srv_inc * 5) as *const D3D12_RESOURCE_DESC1,
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
        );
        dev_xbox_create_unordered_access_view_x(
            xbox_this,
            &r32_dual_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
            &uav_x_r32_uint as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: srv_cpu0.ptr + srv_inc * 6,
            },
        );
        dev_xbox_create_unordered_access_view_x(
            xbox_this,
            &r32_dual_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
            &uav_x_r32_float as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: srv_cpu0.ptr + srv_inc * 7,
            },
        );
    });

    assert_eq!(views[0].status, "ok");
    assert_eq!(views[0].backing, Some("depth"));
    assert_eq!((views[0].base_layer, views[0].layer_count), (2, 1));
    assert_eq!(views[1].status, "unknown_uav_format");
    assert_eq!(views[2].status, "ok");
    assert_eq!(views[2].backing, Some("storage"));
    assert_eq!(views[3].status, "storage_format_conflict");
    assert_eq!(views[4].status, "ok");
    assert_eq!(views[4].backing, Some("depth"));
    assert_eq!((views[4].base_layer, views[4].layer_count), (0, 6));
    assert_eq!(views[5].status, "ok");
    assert_eq!(views[5].backing, Some("storage"));
    assert_eq!((views[5].base_layer, views[5].layer_count), (1, 3));
    assert_eq!(views[6].status, "ok");
    assert_eq!(views[6].backing, Some("storage"));
    assert_eq!(views[7].status, "storage_format_conflict");
    assert_eq!(views[8].status, "ok");
    assert_eq!(views[8].backing, Some("storage"));

    let (r16_storage_id, r16_storage_fmt) =
        dual_r16.storage_for_aspect(TextureAspect::Depth).unwrap();
    assert_eq!(r16_storage_fmt, Format::R16Unorm);
    assert!(dual_r16.has_depth_srv.load(Ordering::Acquire));
    assert!(dual_r16.has_storage_srv_for_aspect(TextureAspect::Depth));
    let (r32_storage_id, r32_storage_fmt) =
        dual_r32.storage_for_aspect(TextureAspect::Depth).unwrap();
    assert_eq!(r32_storage_fmt, Format::R32Float);

    // Verify slot 2 did NOT silently overwrite slot 2's descriptor (still Empty).
    {
        let slots = srv_heap.state.entry.slots.read().unwrap();
        assert!(matches!(slots[2], CpuDescriptorSlot::Empty));
    }

    // 5. Coherence round-trip on slice 2: ClearDSV -> Barrier(UAV) -> ClearUAV -> Barrier(DSV)
    //    -> Barrier(SRV) -> Barrier(UAV) + UAV barrier.
    host.ops().barriers.clear();
    host.ops().copies.clear();
    let clear_val = [0.5f32, 0.0, 0.0, 0.0];
    let b_to_uav = D3D12_RESOURCE_BARRIER::transition(
        r16_res_ptr,
        2,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let b_to_dsv = D3D12_RESOURCE_BARRIER::transition(
        r16_res_ptr,
        2,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let b_to_srv = D3D12_RESOURCE_BARRIER::transition(
        r16_res_ptr,
        2,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    );
    let b_uav_only = D3D12_RESOURCE_BARRIER::uav(r16_res_ptr);

    let xbox_vtbl = unsafe {
        &*(list.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl
            as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl)
    };
    let (_, sync_ops) = with_captured_depth_uav_sync_ops(|| unsafe {
        (xbox_vtbl.clear_depth_stencil_view)(list_ptr, dsv_cpu0, 1, 1.0, 0, 0, std::ptr::null());
        (xbox_vtbl.resource_barrier)(list_ptr, 1, &b_to_uav);
        (xbox_vtbl.clear_unordered_access_view_float)(
            list_ptr,
            crate::types::D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: srv_gpu0.ptr + srv_inc as u64,
            },
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: srv_cpu0.ptr + srv_inc,
            },
            r16_res_ptr,
            &clear_val,
            0,
            std::ptr::null(),
        );
        (xbox_vtbl.resource_barrier)(list_ptr, 1, &b_to_dsv);
        (xbox_vtbl.resource_barrier)(list_ptr, 1, &b_to_srv);
        (xbox_vtbl.resource_barrier)(list_ptr, 1, &b_uav_only);
    });

    {
        let ops = host.ops();
        assert_eq!(
            ops.copies.len(),
            3,
            "expected d->s, s->d, d->s copies: {:?}",
            ops.copies
        );
        assert_eq!(ops.copies[0].src.texture, dual_r16.depth_id);
        assert_eq!(ops.copies[0].dst.texture, r16_storage_id);
        assert_eq!(ops.copies[0].src.subresource.base_layer, 2);
        assert_eq!(ops.copies[1].src.texture, r16_storage_id);
        assert_eq!(ops.copies[1].dst.texture, dual_r16.depth_id);
        assert_eq!(ops.copies[1].src.subresource.base_layer, 2);
        assert_eq!(ops.copies[2].src.texture, dual_r16.depth_id);
        assert_eq!(ops.copies[2].dst.texture, r16_storage_id);
        assert_eq!(ops.copies[2].src.subresource.base_layer, 2);

        // ClearDSV targeted depth_id view, ClearUAV targeted storage_id (NOT depth_id).
        assert_eq!(ops.clear_depths.len(), 1);
        assert_eq!(ops.clear_colors.len(), 1);
        assert_eq!(ops.clear_colors[0].0, r16_storage_id);

        // UAV barrier targeted storage_id ONLY, never depth_id.
        let uav_barriers: Vec<_> = ops
            .barriers
            .iter()
            .filter(|b| {
                matches!(b.target, BarrierTarget::Texture { .. })
                    && b.before == ResourceState::UnorderedAccess
                    && b.after == ResourceState::UnorderedAccess
            })
            .collect();
        assert!(!uav_barriers.is_empty());
        for b in uav_barriers {
            if let BarrierTarget::Texture { texture, .. } = b.target {
                assert_eq!(texture, r16_storage_id);
                assert_ne!(texture, dual_r16.depth_id);
            }
        }
    }
    assert!(sync_ops.iter().any(|s| s.sync_dir == "depth_to_storage"));
    assert!(sync_ops.iter().any(|s| s.sync_dir == "storage_to_depth"));
    assert_eq!(
        dual_r16.coherence.lock().unwrap()[2].depth_plane.dirty,
        DirtyState::Clean
    );
    // Untouched slice 0 remained Clean throughout.
    assert_eq!(
        dual_r16.coherence.lock().unwrap()[0].depth_plane.dirty,
        DirtyState::Clean
    );

    // 6. CopyTextureRegion decodes subresource index (mip 1, layer 3 -> index 1 + 3 * 2 = 7).
    host.ops().copies.clear();
    let src_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(r32_res_ptr, 7);
    let dst_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(r32_res_ptr, 5);
    unsafe {
        (xbox_vtbl.copy_texture_region)(list_ptr, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
    }
    {
        let ops = host.ops();
        let copy = ops.copies.last().unwrap();
        assert_eq!(
            (
                copy.src.subresource.base_mip,
                copy.src.subresource.base_layer
            ),
            (1, 3)
        );
        assert_eq!(
            (
                copy.dst.subresource.base_mip,
                copy.dst.subresource.base_layer
            ),
            (1, 2)
        );
        assert_eq!((copy.extent.width, copy.extent.height), (384, 384));
    }

    // 7. Initial layout clamping: UNORDERED_ACCESS (3) and RENDER_TARGET (2) clamp the
    //    primary depth backing to Common, preserve GetDesc verbatim, keep DualDepthUavState
    //    tracked state in sync, and emit valid barriers (never before = UnorderedAccess).
    {
        use crate::types::{
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        };
        use gantry_host_api::command::BarrierTarget;

        let va_uav = 0x5100_0000u64;
        let mut r16_uav_init_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                dev_xbox_create_placed_resource_x(
                    xbox_this,
                    va_uav as usize,
                    &r16_dual_desc as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut r16_uav_init_ptr as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        let r16_uav_res = unsafe { ID3D12Resource::from_raw(r16_uav_init_ptr) }.unwrap();
        let mut got_uav_desc = D3D12_RESOURCE_DESC::default();
        unsafe {
            ((*r16_uav_res.vtbl).get_desc)(
                r16_uav_init_ptr,
                &mut got_uav_desc as *mut D3D12_RESOURCE_DESC as *mut c_void,
            );
        }
        assert_eq!(got_uav_desc, r16_dual_desc);
        let dual_uav = r16_uav_res.state.inner.dual_depth_uav.clone().unwrap();
        let uav_primary = host.texture_desc(dual_uav.depth_id).unwrap();
        assert_eq!(uav_primary.format, Format::D16Unorm);
        assert_eq!(uav_primary.initial_state, ResourceState::Common);
        assert!(!uav_primary.usage.unordered_access);
        for sub in dual_uav.coherence.lock().unwrap().iter() {
            assert_eq!(sub.depth_plane.dirty, DirtyState::Clean);
            assert_eq!(sub.stencil_plane.dirty, DirtyState::Clean);
            assert_eq!(sub.depth_state, ResourceState::Common);
            assert_eq!(sub.depth_plane.storage_state, ResourceState::Common);
            assert_eq!(sub.stencil_plane.storage_state, ResourceState::Common);
        }

        // Barrier UNORDERED_ACCESS -> DEPTH_WRITE on depth_id must start from Common.
        host.ops().barriers.clear();
        let b_uav_to_dw = D3D12_RESOURCE_BARRIER::transition(
            r16_uav_init_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        );
        unsafe {
            ((*list.vtbl).resource_barrier)(list_ptr, 1, &b_uav_to_dw);
        }
        {
            let barriers = &host.ops().barriers;
            assert_eq!(barriers.len(), 6);
            for b in barriers {
                assert!(matches!(
                    b.target,
                    BarrierTarget::Texture { texture, .. } if texture == dual_uav.depth_id
                ));
                assert_eq!(b.before, ResourceState::Common);
                assert_eq!(b.after, ResourceState::DepthStencilWrite);
            }
        }

        // Fresh R32_TYPELESS dual resource created in UNORDERED_ACCESS: transition directly
        // UNORDERED_ACCESS -> SHADER_RESOURCE must also start from Common.
        let va_uav_r32 = 0x5200_0000u64;
        let mut r32_uav_init_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                dev_xbox_create_placed_resource_x(
                    xbox_this,
                    va_uav_r32 as usize,
                    &r32_dual_desc as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut r32_uav_init_ptr as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        let r32_uav_res = unsafe { ID3D12Resource::from_raw(r32_uav_init_ptr) }.unwrap();
        let dual_uav_r32 = r32_uav_res.state.inner.dual_depth_uav.clone().unwrap();
        assert_eq!(
            host.texture_desc(dual_uav_r32.depth_id)
                .unwrap()
                .initial_state,
            ResourceState::Common
        );
        host.ops().barriers.clear();
        let b_uav_to_sr = D3D12_RESOURCE_BARRIER::transition(
            r32_uav_init_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        );
        unsafe {
            ((*list.vtbl).resource_barrier)(list_ptr, 1, &b_uav_to_sr);
        }
        {
            let barriers = &host.ops().barriers;
            assert_eq!(barriers.len(), 12);
            for b in barriers {
                assert!(matches!(
                    b.target,
                    BarrierTarget::Texture { texture, .. } if texture == dual_uav_r32.depth_id
                ));
                assert_eq!(b.before, ResourceState::Common);
                assert_eq!(b.after, ResourceState::ShaderResource);
            }
        }

        // Storage companion created lazily must start in Common.
        let (sid, _) = dual_uav.ensure_storage(&*host, Format::R16Unorm).unwrap();
        assert_eq!(
            host.texture_desc(sid).unwrap().initial_state,
            ResourceState::Common
        );

        // RENDER_TARGET layout is also clamped to Common; DEPTH_STENCIL_WRITE is preserved.
        let mut r16_rt_init_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                dev_xbox_create_placed_resource_x(
                    xbox_this,
                    0x5300_0000usize,
                    &r16_dual_desc as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_RENDER_TARGET as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut r16_rt_init_ptr as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        let r16_rt_res = unsafe { ID3D12Resource::from_raw(r16_rt_init_ptr) }.unwrap();
        let dual_rt = r16_rt_res.state.inner.dual_depth_uav.clone().unwrap();
        assert_eq!(
            host.texture_desc(dual_rt.depth_id).unwrap().initial_state,
            ResourceState::Common
        );
        let mut r16_dw_init_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                dev_xbox_create_placed_resource_x(
                    xbox_this,
                    0x5400_0000usize,
                    &r16_dual_desc as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut r16_dw_init_ptr as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        let r16_dw_res = unsafe { ID3D12Resource::from_raw(r16_dw_init_ptr) }.unwrap();
        let dual_dw = r16_dw_res.state.inner.dual_depth_uav.clone().unwrap();
        assert_eq!(
            host.texture_desc(dual_dw.depth_id).unwrap().initial_state,
            ResourceState::DepthStencilWrite
        );
        assert_eq!(
            dual_dw.coherence.lock().unwrap()[0].depth_state,
            ResourceState::DepthStencilWrite
        );

        let release_extra = |ptr: *mut c_void| unsafe {
            let vtbl = *(ptr as *const *const crate::com::IUnknownVtbl);
            ((*vtbl).release)(ptr);
        };
        release_extra(r16_dw_init_ptr);
        release_extra(r16_rt_init_ptr);
        release_extra(r32_uav_init_ptr);
        release_extra(r16_uav_init_ptr);
    }

    // 8. Drop cleanup: releasing r32_res pops LIFO VA back to r16_res, removes registry entry,
    //    and destroys both storage companion and primary depth texture.
    let release_com = |ptr: *mut c_void| unsafe {
        let vtbl = *(ptr as *const *const crate::com::IUnknownVtbl);
        ((*vtbl).release)(ptr);
    };
    let pending_before = xbox_dev.state.deferred_texture_reaper.pending_count();
    release_com(r32_res_ptr);
    assert_eq!(
        xbox_dev
            .state
            .texture_addrs
            .resolve(va1)
            .unwrap()
            .texture_id,
        dual_r16.depth_id
    );
    assert!(
        !xbox_dev
            .state
            .dual_depth_uav_textures
            .read()
            .unwrap()
            .contains_key(&dual_r32.depth_id)
    );
    assert!(host.ops().destroyed_textures.is_empty());
    assert_eq!(
        xbox_dev.state.deferred_texture_reaper.pending_count(),
        pending_before + 1
    );

    release_com(r16_res_ptr);
    assert!(xbox_dev.state.texture_addrs.resolve(va1).is_none());
    assert!(
        xbox_dev
            .state
            .dual_depth_uav_textures
            .read()
            .unwrap()
            .is_empty()
    );
    assert!(host.ops().destroyed_textures.is_empty());
    assert_eq!(
        xbox_dev.state.deferred_texture_reaper.pending_count(),
        pending_before + 2
    );

    release_com(list_ptr);
    release_com(alloc_ptr);
    release_com(dsv_heap_ptr);
    release_com(srv_heap_ptr);
    drop(xbox_dev);
    {
        let destroyed = &host.ops().destroyed_textures;
        assert!(destroyed.contains(&r32_storage_id));
        assert!(destroyed.contains(&dual_r32.depth_id));
        assert!(destroyed.contains(&r16_storage_id));
        assert!(destroyed.contains(&dual_r16.depth_id));
    }
}

#[test]
fn depth_stencil_plane_srv_aspect_selection_slot18_and_slot70() {
    use std::collections::HashMap as StdHashMap;
    use std::sync::Mutex as StdMutex;

    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, ClearColor, CommandListKind, DescriptorTable,
        DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants,
        RootDescriptor, SubmitDesc, TextureCopy, VertexBufferView,
    };
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{
        ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, RootSignatureDesc,
    };
    use gantry_host_api::resource::{SubresourceRange, TextureDesc as GTextureDesc};
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        CommandListId, ComputePipelineId, FenceId, GraphicsPipelineId, HeapId, SwapchainId,
    };

    use crate::com::IID_ID3D12RESOURCE;
    use crate::trace::with_captured_depth_uav_views;
    use crate::types::{
        D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_COMMON,
        D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_X,
        D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_SAMPLE_DESC,
    };

    struct SinglePlaneSrvHost {
        inner: MockHost,
        views: StdMutex<StdHashMap<TextureViewId, TextureViewDesc>>,
        written: StdMutex<Vec<(u32, TextureAspect, Format)>>,
    }

    impl SinglePlaneSrvHost {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: MockHost::new(),
                views: StdMutex::new(StdHashMap::new()),
                written: StdMutex::new(Vec::new()),
            })
        }

        fn written(&self) -> Vec<(u32, TextureAspect, Format)> {
            self.written
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone()
        }

        fn clear_written(&self) {
            self.written
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clear();
        }
    }

    impl HostGpu for SinglePlaneSrvHost {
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
        fn create_texture(&self, desc: &GTextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<GTextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            let id = self.inner.create_texture_view(desc)?;
            self.views
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(id, *desc);
            Ok(id)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.views
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&view);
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
            // Mirror Gantry's write_image_slot contract: combined DepthStencil is rejected.
            for (i, desc) in descriptors.iter().enumerate() {
                if let Descriptor::Texture(view_id) = desc {
                    let views = self.views.lock().unwrap_or_else(|p| p.into_inner());
                    let view_desc = views
                        .get(view_id)
                        .ok_or_else(|| GpuError::InvalidArgument("missing view".into()))?;
                    if view_desc.aspect == TextureAspect::DepthStencil {
                        return Err(GpuError::InvalidArgument(
                            "sampled image view cannot use combined DepthStencil aspect".into(),
                        ));
                    }
                    self.written
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .push((first + i as u32, view_desc.aspect, view_desc.format));
                }
            }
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
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn create_graphics_pipeline_ex(
            &self,
            desc: &GraphicsPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline_ex(desc)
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
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissor)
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
        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            self.inner.create_heap(desc)
        }
        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }
        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
    }

    // Pure helper checks.
    assert_eq!(
        srv_aspect_for_format(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, Format::D32FloatS8Uint),
        TextureAspect::Depth
    );
    assert_eq!(
        srv_aspect_for_format(DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, Format::D32FloatS8Uint),
        TextureAspect::Stencil
    );
    assert_eq!(
        srv_aspect_for_format(DXGI_FORMAT_UNKNOWN, Format::D32FloatS8Uint),
        TextureAspect::Depth
    );
    assert_eq!(
        srv_aspect_for_format(DXGI_FORMAT_R24_UNORM_X8_TYPELESS, Format::D24UnormS8Uint),
        TextureAspect::Depth
    );
    assert_eq!(
        srv_aspect_for_format(DXGI_FORMAT_X24_TYPELESS_G8_UINT, Format::D24UnormS8Uint),
        TextureAspect::Stencil
    );
    assert_eq!(
        srv_aspect_for_format(DXGI_FORMAT_UNKNOWN, Format::D24UnormS8Uint),
        TextureAspect::Depth
    );
    assert_eq!(
        srv_aspect_for_format(DXGI_FORMAT_R16_UNORM_X8_TYPELESS, Format::D32FloatS8Uint),
        TextureAspect::Depth
    );
    assert_eq!(
        srv_aspect_for_format(DXGI_FORMAT_X16_TYPELESS_G8_UINT, Format::D32FloatS8Uint),
        TextureAspect::Stencil
    );
    assert_eq!(
        depth_stencil_plane_srv_format(DXGI_FORMAT_R16_UNORM_X8_TYPELESS, Format::D32FloatS8Uint),
        Some(Format::D32FloatS8Uint)
    );
    assert_eq!(
        depth_stencil_plane_srv_format(DXGI_FORMAT_X16_TYPELESS_G8_UINT, Format::D32FloatS8Uint),
        Some(Format::D32FloatS8Uint)
    );
    assert_eq!(
        depth_stencil_plane_srv_format(DXGI_FORMAT_R16_UNORM_X8_TYPELESS, Format::D24UnormS8Uint),
        None
    );
    assert_eq!(
        depth_stencil_plane_srv_format(DXGI_FORMAT_X16_TYPELESS_G8_UINT, Format::D24UnormS8Uint),
        None
    );

    let d16s8_tex_desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 1024,
        height: 1024,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_D16_UNORM_S8_UINT,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    };
    assert_eq!(
        dxgi_to_format(DXGI_FORMAT_D16_UNORM_S8_UINT),
        Some(Format::D32FloatS8Uint)
    );
    assert_eq!(
        dxgi_resource_to_format(
            DXGI_FORMAT_D16_UNORM_S8_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ),
        Some(Format::D32FloatS8Uint)
    );
    for fmt in [
        DXGI_FORMAT_D16_UNORM_S8_UINT,
        DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
        DXGI_FORMAT_X16_TYPELESS_G8_UINT,
    ] {
        assert_eq!(dxgi_format_block_info(fmt), Some((1, 4)));
        assert_eq!(xbox_fallback_format_block_info(fmt), Some((1, 4)));
    }
    let (s1, s2) = format_support_for_dxgi(DXGI_FORMAT_D16_UNORM_S8_UINT);
    assert_ne!(s1 & D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL, 0);
    assert_eq!(s2, 0);
    assert_eq!(
        format_support_for_dxgi(DXGI_FORMAT_D16_UNORM_S8_UINT),
        format_support_for_dxgi(DXGI_FORMAT_D32_FLOAT_S8X24_UINT)
    );
    let d16s8_dual_desc = D3D12_RESOURCE_DESC {
        flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
            | crate::types::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..d16s8_tex_desc
    };
    assert!(matches!(
        xbox_slot133_dual_depth_uav_desc(&d16s8_dual_desc, ResourceState::Undefined),
        Some(Ok(GantryResourceDesc::Texture(_, Format::D32FloatS8Uint)))
    ));
    assert_eq!(
        srv_aspect_for_format(DXGI_FORMAT_R32_FLOAT, Format::R32Float),
        TextureAspect::Color
    );

    let host = SinglePlaneSrvHost::new();
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let dev = create_device_with_callbacks_and_origin(
        dyn_host,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let dev_ptr = dev.as_ptr() as *mut c_void;

    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 32,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let mut heap_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            dev_ptr,
            &heap_desc,
            &crate::com::IID_ID3D12DESCRIPTOR_HEAP,
            &mut heap_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    let heap = unsafe { ID3D12DescriptorHeap::from_raw(heap_ptr) }.unwrap();
    let cpu0 = unsafe { ((*heap.vtbl).get_cpu_handle)(heap_ptr) };
    let inc = unsafe {
        ((*dev.vtbl).get_descriptor_handle_increment_size)(
            dev_ptr,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        )
    } as usize;

    let heap_props = D3D12_HEAP_PROPERTIES {
        ty: D3D12_HEAP_TYPE_DEFAULT,
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };
    let make_tex_desc = |format: DXGI_FORMAT| D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    };
    let make_srv_desc = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
        format,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 1u64 << 32,
        num_elements_or_mips: 0,
        structure_byte_stride: 0,
    };

    let r32g8_desc = make_tex_desc(DXGI_FORMAT_R32G8X24_TYPELESS);
    let r24g8_desc = make_tex_desc(DXGI_FORMAT_R24G8_TYPELESS);
    let mut r32g8_ptr: *mut c_void = std::ptr::null_mut();
    let mut r24g8_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_committed_resource)(
                dev_ptr,
                &heap_props,
                0,
                &r32g8_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut r32g8_ptr,
            )
        },
        S_OK
    );
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_committed_resource)(
                dev_ptr,
                &heap_props,
                0,
                &r24g8_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut r24g8_ptr,
            )
        },
        S_OK
    );

    // Slot 18: R32G8X24_TYPELESS with 21 (Depth), 22 (Stencil), 0 (Depth default),
    // and R24G8_TYPELESS with 46 (Depth), 47 (Stencil), 0 (Depth default).
    let (_, slot18_views) = with_captured_depth_uav_views(|| unsafe {
        let slot18_cases = [
            (r32g8_ptr, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS),
            (r32g8_ptr, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT),
            (r32g8_ptr, DXGI_FORMAT_UNKNOWN),
            (r24g8_ptr, DXGI_FORMAT_R24_UNORM_X8_TYPELESS),
            (r24g8_ptr, DXGI_FORMAT_X24_TYPELESS_G8_UINT),
            (r24g8_ptr, DXGI_FORMAT_UNKNOWN),
        ];
        for (slot, (res_ptr, view_fmt)) in slot18_cases.into_iter().enumerate() {
            let srv = make_srv_desc(view_fmt);
            ((*dev.vtbl).create_shader_resource_view)(
                dev_ptr,
                res_ptr,
                &srv,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu0.ptr + inc * slot,
                },
            );
        }
    });
    assert_eq!(slot18_views.len(), 6);
    for v in &slot18_views {
        assert_eq!(v.status, "ok", "unexpected slot 18 failure: {:?}", v);
    }
    assert_eq!(
        host.written(),
        vec![
            (0, TextureAspect::Depth, Format::D32FloatS8Uint),
            (1, TextureAspect::Stencil, Format::D32FloatS8Uint),
            (2, TextureAspect::Depth, Format::D32FloatS8Uint),
            (3, TextureAspect::Depth, Format::D24UnormS8Uint),
            (4, TextureAspect::Stencil, Format::D24UnormS8Uint),
            (5, TextureAspect::Depth, Format::D24UnormS8Uint),
        ]
    );

    // Slot 70 parity: CreateShaderResourceViewX for the same plane formats plus mismatched
    // plane rejection.
    host.clear_written();
    let make_srv_x = |guest_va: u64, format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        format,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        gpu_virtual_address: guest_va,
        first_element_or_mip: 1u64 << 32,
        num_elements_or_mips: 0,
        structure_byte_stride: 0,
        ..Default::default()
    };
    let va_r32g8 = 0x5000_0000u64;
    let va_r24g8 = 0x6000_0000u64;
    let (_, slot70_views) = with_captured_depth_uav_views(|| unsafe {
        let slot70_cases = [
            (
                6,
                &r32g8_desc,
                va_r32g8,
                DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
            ),
            (
                7,
                &r32g8_desc,
                va_r32g8,
                DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
            ),
            (8, &r32g8_desc, va_r32g8, DXGI_FORMAT_UNKNOWN),
            (9, &r24g8_desc, va_r24g8, DXGI_FORMAT_R24_UNORM_X8_TYPELESS),
            (10, &r24g8_desc, va_r24g8, DXGI_FORMAT_X24_TYPELESS_G8_UINT),
            (11, &r24g8_desc, va_r24g8, DXGI_FORMAT_UNKNOWN),
            // Mismatched plane formats must be rejected with unsupported_format.
            (12, &r32g8_desc, va_r32g8, DXGI_FORMAT_X24_TYPELESS_G8_UINT),
            (
                13,
                &r24g8_desc,
                va_r24g8,
                DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
            ),
        ];
        for (slot, rd, va, view_fmt) in slot70_cases {
            let srv_x = make_srv_x(va, view_fmt);
            let hr = dev_xbox_create_shader_resource_view_x(
                dev_ptr,
                rd as *const D3D12_RESOURCE_DESC as *mut c_void,
                &srv_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                (cpu0.ptr + inc * slot) as *const D3D12_RESOURCE_DESC1,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            assert_eq!(hr, S_OK);
        }
    });
    assert_eq!(slot70_views.len(), 8);
    for v in &slot70_views[..6] {
        assert_eq!(v.status, "ok", "unexpected slot 70 failure: {:?}", v);
    }
    assert_eq!(slot70_views[6].status, "unsupported_format");
    assert_eq!(slot70_views[7].status, "unsupported_format");
    assert_eq!(
        host.written(),
        vec![
            (6, TextureAspect::Depth, Format::D32FloatS8Uint),
            (7, TextureAspect::Stencil, Format::D32FloatS8Uint),
            (8, TextureAspect::Depth, Format::D32FloatS8Uint),
            (9, TextureAspect::Depth, Format::D24UnormS8Uint),
            (10, TextureAspect::Stencil, Format::D24UnormS8Uint),
            (11, TextureAspect::Depth, Format::D24UnormS8Uint),
        ]
    );

    // Non-dual D16Unorm / D32Float depth SRV aliasing: R16_UNORM (56), R32_FLOAT (41), and
    // UNKNOWN (0) must map to the depth backing format with TextureAspect::Depth in both
    // slot 18 and slot 70.
    use crate::types::DXGI_FORMAT_R16_UNORM;
    let r16_ds_desc = make_tex_desc(DXGI_FORMAT_R16_TYPELESS);
    let r32_ds_desc = make_tex_desc(DXGI_FORMAT_R32_TYPELESS);
    let mut r16_ds_ptr: *mut c_void = std::ptr::null_mut();
    let mut r32_ds_ptr: *mut c_void = std::ptr::null_mut();
    for (desc, out) in [
        (&r16_ds_desc, &mut r16_ds_ptr),
        (&r32_ds_desc, &mut r32_ds_ptr),
    ] {
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_committed_resource)(
                    dev_ptr,
                    &heap_props,
                    0,
                    desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    out,
                )
            },
            S_OK
        );
    }
    let r16_ds_res = unsafe { ID3D12Resource::from_raw(r16_ds_ptr) }.unwrap();
    let r32_ds_res = unsafe { ID3D12Resource::from_raw(r32_ds_ptr) }.unwrap();
    let (r16_ds_id, r16_ds_fmt) = match r16_ds_res.state.inner.handle {
        ResourceHandle::Texture { id, format } => (id, format),
        _ => panic!("expected texture"),
    };
    let (r32_ds_id, r32_ds_fmt) = match r32_ds_res.state.inner.handle {
        ResourceHandle::Texture { id, format } => (id, format),
        _ => panic!("expected texture"),
    };
    assert_eq!(r16_ds_fmt, Format::D16Unorm);
    assert_eq!(r32_ds_fmt, Format::D32Float);
    let va_r16_ds = 0x7000_0000u64;
    let va_r32_ds = 0x8000_0000u64;
    for (va, id, fmt) in [
        (va_r16_ds, r16_ds_id, r16_ds_fmt),
        (va_r32_ds, r32_ds_id, r32_ds_fmt),
    ] {
        dev.state.texture_addrs.insert(
            va,
            TextureVaEntry {
                texture_id: id,
                format: fmt,
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 64,
                height: 64,
                depth_or_array: 1,
                mip_levels: 1,
            },
        );
    }

    host.clear_written();
    let (_, non_dual_s18) = with_captured_depth_uav_views(|| unsafe {
        for (slot, res_ptr, view_fmt) in [
            (16, r16_ds_ptr, DXGI_FORMAT_R16_UNORM),
            (17, r16_ds_ptr, DXGI_FORMAT_UNKNOWN),
            (18, r32_ds_ptr, DXGI_FORMAT_R32_FLOAT),
            (19, r32_ds_ptr, DXGI_FORMAT_UNKNOWN),
        ] {
            let srv = make_srv_desc(view_fmt);
            ((*dev.vtbl).create_shader_resource_view)(
                dev_ptr,
                res_ptr,
                &srv,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu0.ptr + inc * slot,
                },
            );
        }
    });
    assert_eq!(non_dual_s18.len(), 4);
    for v in &non_dual_s18 {
        assert_eq!(
            v.status, "ok",
            "unexpected non-dual slot 18 failure: {:?}",
            v
        );
    }
    assert_eq!(
        host.written(),
        vec![
            (16, TextureAspect::Depth, Format::D16Unorm),
            (17, TextureAspect::Depth, Format::D16Unorm),
            (18, TextureAspect::Depth, Format::D32Float),
            (19, TextureAspect::Depth, Format::D32Float),
        ]
    );

    host.clear_written();
    let (_, non_dual_s70) = with_captured_depth_uav_views(|| unsafe {
        for (slot, rd, va, view_fmt) in [
            (20, &r16_ds_desc, va_r16_ds, DXGI_FORMAT_R16_UNORM),
            (21, &r16_ds_desc, va_r16_ds, DXGI_FORMAT_UNKNOWN),
            (22, &r32_ds_desc, va_r32_ds, DXGI_FORMAT_R32_FLOAT),
            (23, &r32_ds_desc, va_r32_ds, DXGI_FORMAT_UNKNOWN),
        ] {
            let srv_x = make_srv_x(va, view_fmt);
            let hr = dev_xbox_create_shader_resource_view_x(
                dev_ptr,
                rd as *const D3D12_RESOURCE_DESC as *mut c_void,
                &srv_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                (cpu0.ptr + inc * slot) as *const D3D12_RESOURCE_DESC1,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            assert_eq!(hr, S_OK);
        }
    });
    assert_eq!(non_dual_s70.len(), 4);
    for v in &non_dual_s70 {
        assert_eq!(
            v.status, "ok",
            "unexpected non-dual slot 70 failure: {:?}",
            v
        );
    }
    assert_eq!(
        host.written(),
        vec![
            (20, TextureAspect::Depth, Format::D16Unorm),
            (21, TextureAspect::Depth, Format::D16Unorm),
            (22, TextureAspect::Depth, Format::D32Float),
            (23, TextureAspect::Depth, Format::D32Float),
        ]
    );

    let release_com = |ptr: *mut c_void| unsafe {
        let vtbl = *(ptr as *const *const crate::com::IUnknownVtbl);
        ((*vtbl).release)(ptr);
    };

    // Xbox-extended DXGI_FORMAT_D16_UNORM_S8_UINT (118): slot 25 / slot 108 allocation info,
    // slot 133 creation, DSV creation (118 and UNKNOWN), and slot 18 / slot 70 plane SRVs
    // (119 Depth, 120 Stencil, UNKNOWN Depth, 118 Depth, plus mismatch rejection on R24G8).
    {
        use crate::types::{
            D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_DEPTH_STENCIL_VIEW_DESC,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            D3D12_DSV_DIMENSION_TEXTURE2D, D3D12_RESOURCE_ALLOCATION_INFO,
            D3D12_RESOURCE_ALLOCATION_INFO1,
        };

        // Slot 25 GetResourceAllocationInfo.
        let mut alloc_s25 = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let s25_ret = unsafe {
            ((*dev.vtbl).get_resource_allocation_info)(
                dev_ptr,
                &mut alloc_s25 as *mut D3D12_RESOURCE_ALLOCATION_INFO as *mut c_void,
                0,
                1,
                &d16s8_tex_desc,
            )
        };
        assert!(!s25_ret.is_null());
        assert_ne!(alloc_s25.size_in_bytes, u64::MAX);
        assert_eq!(alloc_s25.size_in_bytes, 1024 * 1024 * 4);
        assert_eq!(alloc_s25.alignment, 65536);

        // Slot 108 Xbox GetResourceAllocationInfo1.
        let mut alloc_s108 = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let mut info1 = D3D12_RESOURCE_ALLOCATION_INFO1::default();
        let s108_ret = unsafe {
            dev_xbox_get_resource_allocation_info1(
                dev_ptr,
                &mut alloc_s108 as *mut D3D12_RESOURCE_ALLOCATION_INFO as *mut c_void,
                0,
                1,
                &d16s8_tex_desc,
                &mut info1,
            )
        };
        assert!(!s108_ret.is_null());
        assert_ne!(alloc_s108.size_in_bytes, u64::MAX);
        assert_eq!(alloc_s108.size_in_bytes, 1024 * 1024 * 4);
        assert_eq!(alloc_s108.alignment, 65536);
        assert_eq!(info1.size_in_bytes, 1024 * 1024 * 4);
        assert_eq!(info1.alignment, 65536);

        // Slot 133 XboxCreatePlacedResourceX.
        let mut d16s8_ptr: *mut c_void = std::ptr::null_mut();
        let va_d16s8 = 0x7000_0000usize;
        let hr = unsafe {
            dev_xbox_create_placed_resource_x(
                dev_ptr,
                va_d16s8,
                &d16s8_tex_desc as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                &mut d16s8_ptr as *mut *mut c_void as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!d16s8_ptr.is_null());
        let d16s8_res = unsafe { ID3D12Resource::from_raw(d16s8_ptr) }.unwrap();
        assert_eq!(
            d16s8_res.state.inner.desc.format,
            DXGI_FORMAT_D16_UNORM_S8_UINT
        );
        match d16s8_res.state.inner.handle {
            ResourceHandle::Texture { id, format } => {
                assert_eq!(format, Format::D32FloatS8Uint);
                assert_eq!(
                    host.inner.texture_desc(id).unwrap().format,
                    Format::D32FloatS8Uint
                );
            }
            _ => panic!("expected texture resource"),
        }

        // DSV creation with 118 and UNKNOWN.
        let dsv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        };
        let mut dsv_heap_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_descriptor_heap)(
                    dev_ptr,
                    &dsv_heap_desc,
                    &crate::com::IID_ID3D12DESCRIPTOR_HEAP,
                    &mut dsv_heap_ptr,
                )
            },
            S_OK
        );
        let dsv_heap = unsafe { ID3D12DescriptorHeap::from_raw(dsv_heap_ptr) }.unwrap();
        let dsv_cpu0 = unsafe { ((*dsv_heap.vtbl).get_cpu_handle)(dsv_heap_ptr) };
        let dsv_inc = unsafe {
            ((*dev.vtbl).get_descriptor_handle_increment_size)(
                dev_ptr,
                D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            )
        } as usize;
        let (_, dsv_traces) = with_captured_depth_uav_views(|| unsafe {
            for (slot, fmt) in [
                (0usize, DXGI_FORMAT_D16_UNORM_S8_UINT),
                (1usize, DXGI_FORMAT_UNKNOWN),
            ] {
                let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
                    format: fmt,
                    view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                    flags: 0,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 0,
                };
                ((*dev.vtbl).create_depth_stencil_view)(
                    dev_ptr,
                    d16s8_ptr,
                    &dsv_desc,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: dsv_cpu0.ptr + dsv_inc * slot,
                    },
                );
            }
        });
        assert_eq!(dsv_traces.len(), 2);
        for v in &dsv_traces {
            assert_eq!(v.status, "ok", "unexpected DSV failure: {:?}", v);
            assert_eq!(v.resolved_fmt, "D32FloatS8Uint");
        }
        for slot in 0..2 {
            let h = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: dsv_cpu0.ptr + dsv_inc * slot,
            };
            let resolved = resolve_descriptor_destination(&dev, h, D3D12_DESCRIPTOR_HEAP_TYPE_DSV)
                .expect("dsv slot");
            let slots = resolved
                .entry
                .slots
                .read()
                .unwrap_or_else(|p| p.into_inner());
            match slots[resolved.slot as usize] {
                CpuDescriptorSlot::Dsv { view, .. } => {
                    let views = host.views.lock().unwrap_or_else(|p| p.into_inner());
                    let vd = views.get(&view).expect("dsv view desc");
                    assert_eq!(vd.format, Format::D32FloatS8Uint);
                    assert_eq!(vd.aspect, TextureAspect::DepthStencil);
                }
                _ => panic!("expected Dsv slot"),
            }
        }

        // Slot 18 SRVs: 119 (Depth), 120 (Stencil), UNKNOWN (Depth).
        host.clear_written();
        let (_, d16s8_s18) = with_captured_depth_uav_views(|| unsafe {
            for (slot, fmt) in [
                (24usize, DXGI_FORMAT_R16_UNORM_X8_TYPELESS),
                (25usize, DXGI_FORMAT_X16_TYPELESS_G8_UINT),
                (26usize, DXGI_FORMAT_UNKNOWN),
            ] {
                let srv = make_srv_desc(fmt);
                ((*dev.vtbl).create_shader_resource_view)(
                    dev_ptr,
                    d16s8_ptr,
                    &srv,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: cpu0.ptr + inc * slot,
                    },
                );
            }
        });
        assert_eq!(d16s8_s18.len(), 3);
        for v in &d16s8_s18 {
            assert_eq!(v.status, "ok", "unexpected d16s8 slot 18 failure: {:?}", v);
        }
        assert_eq!(
            host.written(),
            vec![
                (24, TextureAspect::Depth, Format::D32FloatS8Uint),
                (25, TextureAspect::Stencil, Format::D32FloatS8Uint),
                (26, TextureAspect::Depth, Format::D32FloatS8Uint),
            ]
        );

        // Slot 70 SRVs: 119 (Depth), 120 (Stencil), UNKNOWN (Depth), 118 (Depth),
        // plus mismatched 119/120 on R24G8 rejected with unsupported_format.
        host.clear_written();
        let (_, d16s8_s70) = with_captured_depth_uav_views(|| unsafe {
            for (slot, rd, va, fmt) in [
                (
                    27usize,
                    &d16s8_tex_desc,
                    va_d16s8 as u64,
                    DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
                ),
                (
                    28usize,
                    &d16s8_tex_desc,
                    va_d16s8 as u64,
                    DXGI_FORMAT_X16_TYPELESS_G8_UINT,
                ),
                (
                    29usize,
                    &d16s8_tex_desc,
                    va_d16s8 as u64,
                    DXGI_FORMAT_UNKNOWN,
                ),
                (
                    30usize,
                    &d16s8_tex_desc,
                    va_d16s8 as u64,
                    DXGI_FORMAT_D16_UNORM_S8_UINT,
                ),
                (
                    31usize,
                    &r24g8_desc,
                    va_r24g8,
                    DXGI_FORMAT_X16_TYPELESS_G8_UINT,
                ),
            ] {
                let srv_x = make_srv_x(va, fmt);
                let hr = dev_xbox_create_shader_resource_view_x(
                    dev_ptr,
                    rd as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &srv_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                    (cpu0.ptr + inc * slot) as *const D3D12_RESOURCE_DESC1,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                );
                assert_eq!(hr, S_OK);
            }
        });
        assert_eq!(d16s8_s70.len(), 5);
        for v in &d16s8_s70[..4] {
            assert_eq!(v.status, "ok", "unexpected d16s8 slot 70 failure: {:?}", v);
        }
        assert_eq!(d16s8_s70[4].status, "unsupported_format");
        assert_eq!(
            host.written(),
            vec![
                (27, TextureAspect::Depth, Format::D32FloatS8Uint),
                (28, TextureAspect::Stencil, Format::D32FloatS8Uint),
                (29, TextureAspect::Depth, Format::D32FloatS8Uint),
                (30, TextureAspect::Depth, Format::D32FloatS8Uint),
            ]
        );

        release_com(d16s8_ptr);
        release_com(dsv_heap_ptr);
    }

    release_com(r16_ds_ptr);
    release_com(r32_ds_ptr);
    release_com(r32g8_ptr);
    release_com(r24g8_ptr);
    release_com(heap_ptr);
}

#[test]
fn dual_depth_stencil_uav_routing_staging_sync_and_drop() {
    use std::sync::Mutex as StdMutex;

    use crate::com::IID_ID3D12RESOURCE;
    use crate::resource::DirtyState;
    use crate::trace::with_captured_depth_uav_views;
    use crate::types::{
        D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_BARRIER,
        D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R32_SINT,
    };
    use gantry_host_api::command::{
        Barrier, BarrierTarget, BufferCopy, BufferTextureCopy, ClearColor, CommandListKind,
        DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc,
        RootConstants, RootDescriptor, SubmitDesc, TextureCopy, VertexBufferView,
    };
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{
        ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, RootSignatureDesc,
    };
    use gantry_host_api::resource::SubresourceRange;
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

    #[derive(Clone, Debug)]
    enum HostOp {
        Barrier(Barrier),
        CopyTexToBuf(BufferTextureCopy),
        CopyBufToTex(BufferTextureCopy),
        CopyTex,
    }

    #[derive(Default)]
    struct Recorded {
        created_buffers: Vec<(BufferId, BufferDesc)>,
        destroyed_buffers: Vec<BufferId>,
        destroyed_textures: Vec<TextureId>,
        created_views: Vec<(TextureViewId, TextureViewDesc)>,
        clear_colors: Vec<(TextureId, ClearColor)>,
        clear_ds_planes: Vec<(TextureViewId, Option<f32>, Option<u8>)>,
        ops: Vec<HostOp>,
    }

    struct StagedSyncHost {
        inner: MockHost,
        features: Features,
        rec: StdMutex<Recorded>,
    }

    impl StagedSyncHost {
        fn new() -> Arc<Self> {
            let inner = MockHost::new();
            let mut features = *inner.features();
            features.placed_resources = true;
            features.transfer_clears_and_resolve = true;
            features.selective_depth_stencil_clears = true;
            Arc::new(Self {
                inner,
                features,
                rec: StdMutex::new(Recorded::default()),
            })
        }

        fn rec(&self) -> std::sync::MutexGuard<'_, Recorded> {
            self.rec.lock().unwrap_or_else(|p| p.into_inner())
        }
    }

    impl HostGpu for StagedSyncHost {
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
            self.rec().created_buffers.push((id, *desc));
            Ok(id)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.rec().destroyed_buffers.push(buffer);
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
        fn create_texture(
            &self,
            desc: &gantry_host_api::resource::TextureDesc,
        ) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.rec().destroyed_textures.push(texture);
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(
            &self,
            texture: TextureId,
        ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            let id = self.inner.create_texture_view(desc)?;
            self.rec().created_views.push((id, *desc));
            Ok(id)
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
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn create_graphics_pipeline_ex(
            &self,
            desc: &GraphicsPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline_ex(desc)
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
            self.inner.barriers(list, barriers)?;
            for b in barriers {
                self.rec().ops.push(HostOp::Barrier(*b));
            }
            Ok(())
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)?;
            self.rec().ops.push(HostOp::CopyTex);
            Ok(())
        }
        fn copy_buffer_to_texture(
            &self,
            _list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            let src_desc = self.inner.buffer_desc(copy.buffer)?;
            let dst_desc = self.inner.texture_desc(copy.texture.texture)?;
            assert!(src_desc.usage.copy_source);
            assert!(dst_desc.usage.copy_dest);
            self.rec().ops.push(HostOp::CopyBufToTex(*copy));
            Ok(())
        }
        fn copy_texture_to_buffer(
            &self,
            _list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            let src_desc = self.inner.texture_desc(copy.texture.texture)?;
            let dst_desc = self.inner.buffer_desc(copy.buffer)?;
            assert!(src_desc.usage.copy_source);
            assert!(dst_desc.usage.copy_dest);
            self.rec().ops.push(HostOp::CopyTexToBuf(*copy));
            Ok(())
        }
        fn clear_color_texture(
            &self,
            _list: CommandListId,
            texture: TextureId,
            _subresource: SubresourceRange,
            color: ClearColor,
        ) -> GpuResult<()> {
            let _ = self.inner.texture_desc(texture)?;
            self.rec().clear_colors.push((texture, color));
            Ok(())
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
        fn clear_depth_stencil_planes(
            &self,
            _list: CommandListId,
            view: TextureViewId,
            depth: Option<f32>,
            stencil: Option<u8>,
        ) -> GpuResult<()> {
            self.rec().clear_ds_planes.push((view, depth, stencil));
            Ok(())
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
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissor)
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
        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            self.inner.create_heap(desc)
        }
        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }
        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
    }

    // 1. Storage sync aspect matrix.
    for (depth, storage, expected) in [
        (
            Format::D16Unorm,
            Format::R16Unorm,
            Some(TextureAspect::Depth),
        ),
        (
            Format::D16Unorm,
            Format::R16Uint,
            Some(TextureAspect::Depth),
        ),
        (
            Format::D16Unorm,
            Format::R16Float,
            Some(TextureAspect::Depth),
        ),
        (Format::D16Unorm, Format::R32Float, None),
        (
            Format::D32Float,
            Format::R32Float,
            Some(TextureAspect::Depth),
        ),
        (
            Format::D32Float,
            Format::R32Uint,
            Some(TextureAspect::Depth),
        ),
        (
            Format::D32Float,
            Format::R32Sint,
            Some(TextureAspect::Depth),
        ),
        (Format::D32Float, Format::R16Unorm, None),
        (
            Format::D32FloatS8Uint,
            Format::R32Float,
            Some(TextureAspect::Depth),
        ),
        (
            Format::D32FloatS8Uint,
            Format::R32Uint,
            Some(TextureAspect::Depth),
        ),
        (
            Format::D32FloatS8Uint,
            Format::R32Sint,
            Some(TextureAspect::Depth),
        ),
        (
            Format::D32FloatS8Uint,
            Format::R8Uint,
            Some(TextureAspect::Stencil),
        ),
        (
            Format::D32FloatS8Uint,
            Format::R8Unorm,
            Some(TextureAspect::Stencil),
        ),
        (
            Format::D32FloatS8Uint,
            Format::R8Sint,
            Some(TextureAspect::Stencil),
        ),
        (Format::D32FloatS8Uint, Format::R16Unorm, None),
        (
            Format::D24UnormS8Uint,
            Format::R32Uint,
            Some(TextureAspect::Depth),
        ),
        (Format::D24UnormS8Uint, Format::R32Float, None),
        (
            Format::D24UnormS8Uint,
            Format::R8Uint,
            Some(TextureAspect::Stencil),
        ),
        (
            Format::D24UnormS8Uint,
            Format::R8Unorm,
            Some(TextureAspect::Stencil),
        ),
        (
            Format::D24UnormS8Uint,
            Format::R8Sint,
            Some(TextureAspect::Stencil),
        ),
    ] {
        assert_eq!(
            DualDepthUavState::storage_sync_aspect(depth, storage),
            expected,
            "aspect({depth:?}, {storage:?})"
        );
        assert_eq!(
            DualDepthUavState::compatible_storage_format(depth, storage),
            expected.is_some()
        );
    }

    let host = StagedSyncHost::new();
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let dev = create_device_with_callbacks_and_origin(
        dyn_host,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let dev_ptr = dev.as_ptr() as *mut c_void;
    let release_com = |p: *mut c_void| unsafe {
        let vtbl = *(p as *const *const IUnknownVtbl);
        ((*vtbl).release)(p);
    };

    let make_heap =
        |ty: u32, count: u32, flags: u32| -> (*mut c_void, D3D12_CPU_DESCRIPTOR_HANDLE, usize) {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                ty,
                num_descriptors: count,
                flags,
                node_mask: 0,
            };
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let hr = unsafe {
                ((*dev.vtbl).create_descriptor_heap)(
                    dev_ptr,
                    &desc,
                    &crate::com::IID_ID3D12DESCRIPTOR_HEAP,
                    &mut ptr,
                )
            };
            assert_eq!(hr, S_OK);
            let heap = unsafe { ID3D12DescriptorHeap::from_raw(ptr) }.unwrap();
            let cpu0 = unsafe { ((*heap.vtbl).get_cpu_handle)(ptr) };
            let inc =
                unsafe { ((*dev.vtbl).get_descriptor_handle_increment_size)(dev_ptr, ty) } as usize;
            (ptr, cpu0, inc)
        };
    let (srv_heap, srv_cpu0, srv_inc) = make_heap(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        32,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let (dsv_heap, dsv_cpu0, dsv_inc) = make_heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 8, 0);

    let dual_flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
        | crate::types::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let make_dual = |va: u64,
                     fmt: DXGI_FORMAT,
                     w: u64,
                     h: u32,
                     layers: u16,
                     mips: u16|
     -> (*mut c_void, D3D12_RESOURCE_DESC) {
        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: w,
            height: h,
            depth_or_array_size: layers,
            mip_levels: mips,
            format: fmt,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: dual_flags,
        };
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            dev_xbox_create_placed_resource_x(
                dev_ptr,
                va as usize,
                &rd as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                &mut ptr as *mut *mut c_void as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, S_OK);
        (ptr, rd)
    };

    let make_srv_x = |va: u64, fmt: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        format: fmt,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 1u64 << 32,
        num_elements_or_mips: 0,
        structure_byte_stride: 0,
        gpu_virtual_address: va,
        ..Default::default()
    };
    let make_uav_x = |va: u64, fmt: DXGI_FORMAT| D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: fmt,
        view_dimension: 4,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        gpu_virtual_address: va,
        ..Default::default()
    };

    // 2. DSV (slot 21) + depth/stencil SRVs (slots 18 & 70) route to depth_id with ZERO
    //    storage or staging allocation.
    let va_d32s8_depth = 0x6000_0000u64;
    let (res_d32s8_depth, rd_d32s8_depth) =
        make_dual(va_d32s8_depth, DXGI_FORMAT_R32G8X24_TYPELESS, 16, 16, 2, 2);
    let dual_d32s8_depth = unsafe { ID3D12Resource::from_raw(res_d32s8_depth) }
        .unwrap()
        .state
        .inner
        .dual_depth_uav
        .clone()
        .unwrap();

    let va_d16s8_stencil = 0x6100_0000u64;
    let (res_d16s8_stencil, rd_d16s8_stencil) =
        make_dual(va_d16s8_stencil, DXGI_FORMAT_D16_UNORM_S8_UINT, 8, 8, 1, 1);
    let dual_d16s8_stencil = unsafe { ID3D12Resource::from_raw(res_d16s8_stencil) }
        .unwrap()
        .state
        .inner
        .dual_depth_uav
        .clone()
        .unwrap();

    let va_d24s8 = 0x6200_0000u64;
    let (res_d24s8, rd_d24s8) = make_dual(va_d24s8, DXGI_FORMAT_R24G8_TYPELESS, 8, 8, 1, 1);
    let dual_d24s8 = unsafe { ID3D12Resource::from_raw(res_d24s8) }
        .unwrap()
        .state
        .inner
        .dual_depth_uav
        .clone()
        .unwrap();

    let (_, dsv_views) = with_captured_depth_uav_views(|| {
        for (slot, res_ptr, fmt) in [
            (0usize, res_d32s8_depth, DXGI_FORMAT_D32_FLOAT_S8X24_UINT),
            (1usize, res_d16s8_stencil, DXGI_FORMAT_D16_UNORM_S8_UINT),
            (2usize, res_d24s8, DXGI_FORMAT_D24_UNORM_S8_UINT),
        ] {
            let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
                format: fmt,
                view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                flags: 0,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            };
            unsafe {
                ((*dev.vtbl).create_depth_stencil_view)(
                    dev_ptr,
                    res_ptr,
                    &dsv,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: dsv_cpu0.ptr + dsv_inc * slot,
                    },
                );
            }
        }
    });
    assert_eq!(dsv_views.len(), 3);
    for v in &dsv_views {
        assert_eq!(v.status, "ok");
        assert_eq!(v.backing, Some("depth"));
    }

    host.rec().created_views.clear();
    let (_, srv_views) = with_captured_depth_uav_views(|| {
        for (slot, res_ptr, fmt) in [
            (0usize, res_d32s8_depth, DXGI_FORMAT_UNKNOWN),
            (
                1usize,
                res_d32s8_depth,
                DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
            ),
            (2usize, res_d32s8_depth, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT),
            (3usize, res_d16s8_stencil, DXGI_FORMAT_R16_UNORM_X8_TYPELESS),
            (4usize, res_d16s8_stencil, DXGI_FORMAT_X16_TYPELESS_G8_UINT),
            (5usize, res_d24s8, DXGI_FORMAT_R24_UNORM_X8_TYPELESS),
            (6usize, res_d24s8, DXGI_FORMAT_X24_TYPELESS_G8_UINT),
        ] {
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                format: fmt,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                shader_4_component_mapping: 0x1688,
                first_element_or_mip: 1u64 << 32,
                num_elements_or_mips: 0,
                structure_byte_stride: 0,
            };
            unsafe {
                ((*dev.vtbl).create_shader_resource_view)(
                    dev_ptr,
                    res_ptr,
                    &srv,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc * slot,
                    },
                );
            }
        }
        for (slot, rd, va, fmt) in [
            (7usize, &rd_d32s8_depth, va_d32s8_depth, DXGI_FORMAT_UNKNOWN),
            (
                8usize,
                &rd_d32s8_depth,
                va_d32s8_depth,
                DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
            ),
            (
                9usize,
                &rd_d32s8_depth,
                va_d32s8_depth,
                DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
            ),
            (
                10usize,
                &rd_d16s8_stencil,
                va_d16s8_stencil,
                DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
            ),
            (
                11usize,
                &rd_d16s8_stencil,
                va_d16s8_stencil,
                DXGI_FORMAT_X16_TYPELESS_G8_UINT,
            ),
            (
                12usize,
                &rd_d24s8,
                va_d24s8,
                DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
            ),
            (
                13usize,
                &rd_d24s8,
                va_d24s8,
                DXGI_FORMAT_X24_TYPELESS_G8_UINT,
            ),
        ] {
            let srv_x = make_srv_x(va, fmt);
            let hr = unsafe {
                dev_xbox_create_shader_resource_view_x(
                    dev_ptr,
                    rd as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &srv_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                    (srv_cpu0.ptr + srv_inc * slot) as *const D3D12_RESOURCE_DESC1,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(hr, S_OK);
        }
    });
    assert_eq!(srv_views.len(), 14);
    for v in &srv_views {
        assert_eq!(v.status, "ok");
        assert_eq!(v.backing, Some("depth"));
    }
    assert!(!dual_d32s8_depth.has_any_storage());
    assert!(dual_d32s8_depth.staging_buffer.lock().unwrap().is_none());
    assert!(!dual_d16s8_stencil.has_any_storage());
    assert!(dual_d16s8_stencil.staging_buffer.lock().unwrap().is_none());
    assert!(!dual_d24s8.has_any_storage());
    assert!(dual_d24s8.staging_buffer.lock().unwrap().is_none());
    let expected_aspects = [
        TextureAspect::Depth,
        TextureAspect::Stencil,
        TextureAspect::Depth,
        TextureAspect::Stencil,
        TextureAspect::Depth,
        TextureAspect::Stencil,
    ];
    {
        // All 14 SRV calls succeed across slots 18 and 70, deduplicating to 6 distinct
        // (depth_id, aspect) views (depth + stencil for each of the 3 dual textures).
        let created = &host.rec().created_views;
        assert_eq!(created.len(), 6);
        for (i, (_, vd)) in created.iter().enumerate() {
            assert_eq!(vd.aspect, expected_aspects[i], "srv view {i}");
        }
    }

    // 3. UAV routing on slots 19 & 71 (alias mapping + UNKNOWN before/after lock).
    let (_, uav_views) = with_captured_depth_uav_views(|| {
        let uav_unknown = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 4,
            first_element_or_mip: 0,
            num_elements_or_plane: 0,
            structure_byte_stride: 0,
        };
        unsafe {
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_d32s8_depth,
                std::ptr::null_mut(),
                &uav_unknown,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 14,
                },
            );
        }
        let uav_unknown_x = make_uav_x(va_d32s8_depth, DXGI_FORMAT_UNKNOWN);
        unsafe {
            dev_xbox_create_unordered_access_view_x(
                dev_ptr,
                &rd_d32s8_depth as *const D3D12_RESOURCE_DESC as *mut c_void,
                &uav_unknown_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 15,
                },
            );
        }
        // Slot 19: R32_FLOAT_X8X24_TYPELESS -> R32Float on D32FloatS8Uint.
        let uav_d32_alias = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
            view_dimension: 4,
            first_element_or_mip: 0,
            num_elements_or_plane: 0,
            structure_byte_stride: 0,
        };
        unsafe {
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_d32s8_depth,
                std::ptr::null_mut(),
                &uav_d32_alias,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 16,
                },
            );
        }
        // Slot 71: UNKNOWN after lock resolves to R32Float.
        unsafe {
            dev_xbox_create_unordered_access_view_x(
                dev_ptr,
                &rd_d32s8_depth as *const D3D12_RESOURCE_DESC as *mut c_void,
                &uav_unknown_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 17,
                },
            );
        }
        // Slot 71: X16_TYPELESS_G8_UINT -> R8Uint on D32FloatS8Uint.
        let uav_d16s8_stencil_alias =
            make_uav_x(va_d16s8_stencil, DXGI_FORMAT_X16_TYPELESS_G8_UINT);
        unsafe {
            dev_xbox_create_unordered_access_view_x(
                dev_ptr,
                &rd_d16s8_stencil as *const D3D12_RESOURCE_DESC as *mut c_void,
                &uav_d16s8_stencil_alias as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X
                    as *mut c_void,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 18,
                },
            );
        }
        // Slot 19: X24_TYPELESS_G8_UINT -> R8Uint on D24UnormS8Uint.
        let uav_d24_stencil_alias = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_X24_TYPELESS_G8_UINT,
            view_dimension: 4,
            first_element_or_mip: 0,
            num_elements_or_plane: 0,
            structure_byte_stride: 0,
        };
        unsafe {
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_d24s8,
                std::ptr::null_mut(),
                &uav_d24_stencil_alias,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 19,
                },
            );
        }
        // Slot 71: different plane (depth R32_UINT alongside stencil R8_UINT) on D24UnormS8Uint succeeds!
        let uav_d24_depth_coexist = make_uav_x(va_d24s8, DXGI_FORMAT_R32_UINT);
        unsafe {
            dev_xbox_create_unordered_access_view_x(
                dev_ptr,
                &rd_d24s8 as *const D3D12_RESOURCE_DESC as *mut c_void,
                &uav_d24_depth_coexist as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 20,
                },
            );
        }
        // Slot 71: SAME-plane conflict on locked D32FloatS8Uint depth plane (R32Uint vs R32Float) fails.
        let uav_depth_conflict = make_uav_x(va_d32s8_depth, DXGI_FORMAT_R32_UINT);
        unsafe {
            dev_xbox_create_unordered_access_view_x(
                dev_ptr,
                &rd_d32s8_depth as *const D3D12_RESOURCE_DESC as *mut c_void,
                &uav_depth_conflict as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 23,
                },
            );
        }
        // Slot 71: SAME-plane conflict on locked D24UnormS8Uint stencil plane (R8Sint vs R8Uint) fails.
        let uav_stencil_conflict = make_uav_x(va_d24s8, crate::types::DXGI_FORMAT_R8_SINT);
        unsafe {
            dev_xbox_create_unordered_access_view_x(
                dev_ptr,
                &rd_d24s8 as *const D3D12_RESOURCE_DESC as *mut c_void,
                &uav_stencil_conflict as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 24,
                },
            );
        }
    });
    assert_eq!(uav_views.len(), 9);
    assert_eq!(uav_views[0].status, "unknown_uav_format");
    assert_eq!(uav_views[1].status, "unknown_uav_format");
    assert_eq!(uav_views[2].status, "ok");
    assert_eq!(uav_views[2].resolved_fmt, "R32Float");
    assert_eq!(uav_views[3].status, "ok");
    assert_eq!(uav_views[3].resolved_fmt, "R32Float");
    assert_eq!(uav_views[4].status, "ok");
    assert_eq!(uav_views[4].resolved_fmt, "R8Uint");
    assert_eq!(uav_views[5].status, "ok");
    assert_eq!(uav_views[5].resolved_fmt, "R8Uint");
    assert_eq!(uav_views[6].status, "ok");
    assert_eq!(uav_views[6].resolved_fmt, "R32Uint");
    assert_eq!(uav_views[7].status, "storage_format_conflict");
    assert_eq!(uav_views[8].status, "storage_format_conflict");
    assert_eq!(
        resolve_dual_uav_storage_format(&dual_d32s8_depth, DXGI_FORMAT_R16_UNORM_X8_TYPELESS),
        Ok(Format::R32Float)
    );
    assert_eq!(
        resolve_dual_uav_storage_format(&dual_d32s8_depth, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT),
        Ok(Format::R8Uint)
    );
    assert_eq!(
        resolve_dual_uav_storage_format(&dual_d32s8_depth, DXGI_FORMAT_R32_SINT),
        Ok(Format::R32Sint)
    );
    assert_eq!(
        resolve_dual_uav_storage_format(&dual_d16s8_stencil, DXGI_FORMAT_R8_UINT),
        Ok(Format::R8Uint)
    );
    assert_eq!(
        resolve_dual_uav_storage_format(&dual_d24s8, DXGI_FORMAT_R24_UNORM_X8_TYPELESS),
        Ok(Format::R32Uint)
    );
    // Slot 19 & slot 71: R24_UNORM_X8_TYPELESS -> R32Uint on D24UnormS8Uint.
    let va_d24s8_depth = 0x6300_0000u64;
    let (res_d24s8_depth, rd_d24s8_depth) =
        make_dual(va_d24s8_depth, DXGI_FORMAT_D24_UNORM_S8_UINT, 8, 8, 1, 1);
    let dual_d24s8_depth = unsafe { ID3D12Resource::from_raw(res_d24s8_depth) }
        .unwrap()
        .state
        .inner
        .dual_depth_uav
        .clone()
        .unwrap();
    let (_, d24_depth_uavs) = with_captured_depth_uav_views(|| {
        let uav_d24_depth_alias = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
            view_dimension: 4,
            first_element_or_mip: 0,
            num_elements_or_plane: 0,
            structure_byte_stride: 0,
        };
        unsafe {
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_d24s8_depth,
                std::ptr::null_mut(),
                &uav_d24_depth_alias,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 21,
                },
            );
        }
        let uav_d24_depth_alias_x = make_uav_x(va_d24s8_depth, DXGI_FORMAT_R24_UNORM_X8_TYPELESS);
        unsafe {
            dev_xbox_create_unordered_access_view_x(
                dev_ptr,
                &rd_d24s8_depth as *const D3D12_RESOURCE_DESC as *mut c_void,
                &uav_d24_depth_alias_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 22,
                },
            );
        }
    });
    assert_eq!(d24_depth_uavs.len(), 2);
    assert_eq!(d24_depth_uavs[0].status, "ok");
    assert_eq!(d24_depth_uavs[0].resolved_fmt, "R32Uint");
    assert_eq!(d24_depth_uavs[1].status, "ok");
    assert_eq!(d24_depth_uavs[1].resolved_fmt, "R32Uint");
    assert_eq!(
        dual_d24s8_depth
            .storage_for_aspect(TextureAspect::Depth)
            .map(|(_, f)| f),
        Some(Format::R32Uint)
    );
    assert!(dual_d24s8_depth.staging_buffer.lock().unwrap().is_none());
    release_com(res_d24s8_depth);
    // Staging buffer stays unallocated until first dirty sync.
    assert!(dual_d32s8_depth.staging_buffer.lock().unwrap().is_none());
    assert!(dual_d16s8_stencil.staging_buffer.lock().unwrap().is_none());
    assert!(dual_d24s8.staging_buffer.lock().unwrap().is_none());

    let (d32s8_storage_id, _) = dual_d32s8_depth
        .storage_for_aspect(TextureAspect::Depth)
        .unwrap();
    let (d16s8_storage_id, _) = dual_d16s8_stencil
        .storage_for_aspect(TextureAspect::Stencil)
        .unwrap();
    let (d24s8_storage_id, _) = dual_d24s8
        .storage_for_aspect(TextureAspect::Stencil)
        .unwrap();
    let (d24s8_depth_storage_id, _) = dual_d24s8.storage_for_aspect(TextureAspect::Depth).unwrap();
    assert_ne!(d24s8_storage_id, d24s8_depth_storage_id);

    // 4. Bidirectional staging-buffer sync + replay + drop cleanup.
    let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_allocator)(
                dev_ptr,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &crate::com::IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            )
        },
        S_OK
    );
    let mut list_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                std::ptr::null_mut(),
                &crate::com::IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut list_ptr,
            )
        },
        S_OK
    );
    let list = unsafe { crate::cmdlist::ID3D12GraphicsCommandList::from_raw(list_ptr) }.unwrap();

    // Clean transition must NOT allocate staging buffer.
    let clean_b = D3D12_RESOURCE_BARRIER::transition(
        res_d32s8_depth,
        0,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    );
    unsafe { ((*list.vtbl).resource_barrier)(list_ptr, 1, &clean_b) };
    assert!(dual_d32s8_depth.staging_buffer.lock().unwrap().is_none());

    // Depth-dirty -> storage (D32FloatS8Uint, Depth aspect, 16x16x4 = 1024 bytes).
    host.rec().ops.clear();
    host.rec().created_buffers.clear();
    {
        let mut coh = dual_d32s8_depth.coherence.lock().unwrap();
        coh[0].depth_plane.dirty = DirtyState::DepthDirty;
        coh[0].depth_state = ResourceState::DepthStencilWrite;
        coh[0].depth_plane.storage_state = ResourceState::Common;
    }
    let dw_to_uav = D3D12_RESOURCE_BARRIER::transition(
        res_d32s8_depth,
        0,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    unsafe { ((*list.vtbl).resource_barrier)(list_ptr, 1, &dw_to_uav) };
    let staging_depth_id = dual_d32s8_depth.staging_buffer.lock().unwrap().unwrap();
    {
        let rec = host.rec();
        assert_eq!(rec.created_buffers.len(), 1);
        assert_eq!(rec.created_buffers[0].0, staging_depth_id);
        assert_eq!(rec.created_buffers[0].1.size, 16 * 16 * 4);
        assert_eq!(rec.created_buffers[0].1.memory, MemoryClass::Device);
        assert!(rec.created_buffers[0].1.usage.copy_source);
        assert!(rec.created_buffers[0].1.usage.copy_dest);
        assert_eq!(
            rec.created_buffers[0].1.initial_state,
            ResourceState::Common
        );
        assert!(!rec.ops.iter().any(|op| matches!(op, HostOp::CopyTex)));
        // Verify texture pre-barrier uses DepthStencil on depth_id and Color on storage_id.
        assert!(matches!(
            rec.ops[0],
            HostOp::Barrier(Barrier {
                target: BarrierTarget::Texture { texture, subresource },
                before: ResourceState::DepthStencilWrite,
                after: ResourceState::CopySource,
            }) if texture == dual_d32s8_depth.depth_id && subresource.aspect == TextureAspect::DepthStencil
        ));
        assert!(matches!(
            rec.ops[1],
            HostOp::Barrier(Barrier {
                target: BarrierTarget::Texture { texture, subresource },
                before: ResourceState::Common,
                after: ResourceState::CopyDest,
            }) if texture == d32s8_storage_id && subresource.aspect == TextureAspect::Color
        ));
        // Verify staging buffer sequence: Common->CopyDest, CopyTexToBuf, CopyDest->CopySource, CopyBufToTex, CopySource->Common.
        assert!(matches!(
            rec.ops[2],
            HostOp::Barrier(Barrier {
                target: BarrierTarget::Buffer(buffer),
                before: ResourceState::Common,
                after: ResourceState::CopyDest,
            }) if buffer == staging_depth_id
        ));
        assert!(matches!(
            rec.ops[3],
            HostOp::CopyTexToBuf(c) if c.buffer == staging_depth_id
                && c.texture.texture == dual_d32s8_depth.depth_id
                && c.texture.subresource.aspect == TextureAspect::Depth
                && c.row_pitch == 16 * 4
                && c.slice_pitch == 16 * 16 * 4
        ));
        assert!(matches!(
            rec.ops[4],
            HostOp::Barrier(Barrier {
                target: BarrierTarget::Buffer(buffer),
                before: ResourceState::CopyDest,
                after: ResourceState::CopySource,
            }) if buffer == staging_depth_id
        ));
        assert!(matches!(
            rec.ops[5],
            HostOp::CopyBufToTex(c) if c.buffer == staging_depth_id
                && c.texture.texture == d32s8_storage_id
                && c.texture.subresource.aspect == TextureAspect::Color
                && c.row_pitch == 16 * 4
                && c.slice_pitch == 16 * 16 * 4
        ));
        assert!(matches!(
            rec.ops[6],
            HostOp::Barrier(Barrier {
                target: BarrierTarget::Buffer(buffer),
                before: ResourceState::CopySource,
                after: ResourceState::Common,
            }) if buffer == staging_depth_id
        ));
    }

    // Storage-dirty -> depth (D16_UNORM_S8_UINT, Stencil aspect, staging sized for max plane = 8x8x4 = 256 bytes).
    host.rec().ops.clear();
    host.rec().created_buffers.clear();
    {
        let mut coh = dual_d16s8_stencil.coherence.lock().unwrap();
        coh[0].stencil_plane.dirty = DirtyState::StorageDirty;
        coh[0].depth_state = ResourceState::Common;
        coh[0].stencil_plane.storage_state = ResourceState::UnorderedAccess;
    }
    let uav_to_dw = D3D12_RESOURCE_BARRIER::transition(
        res_d16s8_stencil,
        0,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    unsafe { ((*list.vtbl).resource_barrier)(list_ptr, 1, &uav_to_dw) };
    let staging_stencil_id = dual_d16s8_stencil.staging_buffer.lock().unwrap().unwrap();
    {
        let rec = host.rec();
        assert_eq!(rec.created_buffers.len(), 1);
        assert_eq!(rec.created_buffers[0].1.size, 8 * 8 * 4);
        assert!(matches!(
            rec.ops[3],
            HostOp::CopyTexToBuf(c) if c.buffer == staging_stencil_id
                && c.texture.texture == d16s8_storage_id
                && c.texture.subresource.aspect == TextureAspect::Color
                && c.row_pitch == 8
                && c.slice_pitch == 64
        ));
        assert!(matches!(
            rec.ops[5],
            HostOp::CopyBufToTex(c) if c.buffer == staging_stencil_id
                && c.texture.texture == dual_d16s8_stencil.depth_id
                && c.texture.subresource.aspect == TextureAspect::Stencil
                && c.row_pitch == 8
                && c.slice_pitch == 64
        ));
    }

    // Verify command-list replay reproduces both staging copy sequences
    // (CopyTextureToBuffer + CopyBufferToTexture + staging buffer barriers).
    assert_eq!(unsafe { ((*list.vtbl).close)(list_ptr) }, S_OK);
    host.rec().ops.clear();
    let replayed = list
        .state
        .materialize_replay_segments()
        .expect("replay staged dual sync");
    assert!(!replayed.is_empty());
    {
        let rec = host.rec();
        let replay_to_buf = rec
            .ops
            .iter()
            .filter(|op| matches!(op, HostOp::CopyTexToBuf(_)))
            .count();
        let replay_to_tex = rec
            .ops
            .iter()
            .filter(|op| matches!(op, HostOp::CopyBufToTex(_)))
            .count();
        assert_eq!(replay_to_buf, 2);
        assert_eq!(replay_to_tex, 2);
    }
    for cmd_id in replayed {
        host.destroy_command_list(cmd_id);
    }

    // Drop retires depth_id, storage_id, and staging_buffer until DeviceState::drop quiesces.
    let pending_before = dev.state.deferred_texture_reaper.pending_count();
    release_com(res_d32s8_depth);
    release_com(res_d16s8_stencil);
    release_com(res_d24s8);
    {
        let rec = host.rec();
        assert!(rec.destroyed_textures.is_empty());
        assert!(!rec.destroyed_buffers.contains(&staging_depth_id));
        assert!(!rec.destroyed_buffers.contains(&staging_stencil_id));
    }
    assert_eq!(
        dev.state.deferred_texture_reaper.pending_count(),
        pending_before + 3
    );

    // 5. Lossless R16_UNORM / R16_UNORM_X8_TYPELESS -> R32Float promotion on D16_UNORM_S8_UINT.
    {
        use crate::types::{
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16_SINT,
            DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R16_UNORM,
        };

        assert_eq!(
            srv_aspect_for_format(DXGI_FORMAT_R16_UNORM, Format::R32Float),
            TextureAspect::Color
        );
        assert_eq!(
            srv_aspect_for_format(DXGI_FORMAT_R16_UNORM_X8_TYPELESS, Format::R32Float),
            TextureAspect::Color
        );

        let (promo_heap, cpu0, inc) = make_heap(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            32,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        );
        let make_promo_dual = |va: u64, fmt: DXGI_FORMAT| make_dual(va, fmt, 8, 8, 1, 1);
        let make_srv = |fmt: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: fmt,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 1u64 << 32,
            num_elements_or_mips: 0,
            structure_byte_stride: 0,
        };
        let make_uav = |fmt: DXGI_FORMAT| D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: fmt,
            view_dimension: 4,
            first_element_or_mip: 0,
            num_elements_or_plane: 0,
            structure_byte_stride: 0,
        };

        let va_d16s8_uav_first = 0x6400_0000u64;
        let (res_uav_first, rd_uav_first) =
            make_promo_dual(va_d16s8_uav_first, DXGI_FORMAT_D16_UNORM_S8_UINT);
        let dual_uav_first = unsafe { ID3D12Resource::from_raw(res_uav_first) }
            .unwrap()
            .state
            .inner
            .dual_depth_uav
            .clone()
            .unwrap();
        assert_eq!(
            dual_uav_first.guest_dxgi_format,
            DXGI_FORMAT_D16_UNORM_S8_UINT
        );

        let va_d16s8_srv_first = 0x6500_0000u64;
        let (res_srv_first, rd_srv_first) =
            make_promo_dual(va_d16s8_srv_first, DXGI_FORMAT_D16_UNORM_S8_UINT);
        let dual_srv_first = unsafe { ID3D12Resource::from_raw(res_srv_first) }
            .unwrap()
            .state
            .inner
            .dual_depth_uav
            .clone()
            .unwrap();

        let va_d32s8 = 0x6600_0000u64;
        let (res_d32s8, rd_d32s8) = make_promo_dual(va_d32s8, DXGI_FORMAT_D32_FLOAT_S8X24_UINT);
        let dual_d32s8 = unsafe { ID3D12Resource::from_raw(res_d32s8) }
            .unwrap()
            .state
            .inner
            .dual_depth_uav
            .clone()
            .unwrap();

        let va_d16 = 0x6700_0000u64;
        let (res_d16, rd_d16) = make_promo_dual(va_d16, DXGI_FORMAT_R16_TYPELESS);
        let dual_d16 = unsafe { ID3D12Resource::from_raw(res_d16) }
            .unwrap()
            .state
            .inner
            .dual_depth_uav
            .clone()
            .unwrap();

        host.rec().created_views.clear();
        let (_, views) = with_captured_depth_uav_views(|| unsafe {
            let slot_handle = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu0.ptr + inc * slot,
            };
            // 0..=5: UAV-first D16_UNORM_S8_UINT shares one R32Float storage companion across
            // slots 19/71 UAV(56), UAV(119), and slots 18/70 color-SRV(56).
            let uav_r16 = make_uav(DXGI_FORMAT_R16_UNORM);
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_uav_first,
                std::ptr::null_mut(),
                &uav_r16,
                slot_handle(0),
            );
            let uav_r16_x = make_uav_x(va_d16s8_uav_first, DXGI_FORMAT_R16_UNORM);
            dev_xbox_create_unordered_access_view_x(
                dev_ptr,
                &rd_uav_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                &uav_r16_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                slot_handle(1),
            );
            let uav_119 = make_uav(DXGI_FORMAT_R16_UNORM_X8_TYPELESS);
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_uav_first,
                std::ptr::null_mut(),
                &uav_119,
                slot_handle(2),
            );
            let uav_119_x = make_uav_x(va_d16s8_uav_first, DXGI_FORMAT_R16_UNORM_X8_TYPELESS);
            dev_xbox_create_unordered_access_view_x(
                dev_ptr,
                &rd_uav_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                &uav_119_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                slot_handle(3),
            );
            let srv_r16 = make_srv(DXGI_FORMAT_R16_UNORM);
            ((*dev.vtbl).create_shader_resource_view)(
                dev_ptr,
                res_uav_first,
                &srv_r16,
                slot_handle(4),
            );
            let srv_r16_x = make_srv_x(va_d16s8_uav_first, DXGI_FORMAT_R16_UNORM);
            assert_eq!(
                dev_xbox_create_shader_resource_view_x(
                    dev_ptr,
                    &rd_uav_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &srv_r16_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                    slot_handle(5).ptr as *const D3D12_RESOURCE_DESC1,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                ),
                S_OK
            );
            // 6..=7: Depth-plane SRV(119) on slots 18 & 70 still views depth_id (Depth aspect).
            let srv_119 = make_srv(DXGI_FORMAT_R16_UNORM_X8_TYPELESS);
            ((*dev.vtbl).create_shader_resource_view)(
                dev_ptr,
                res_uav_first,
                &srv_119,
                slot_handle(6),
            );
            let srv_119_x = make_srv_x(va_d16s8_uav_first, DXGI_FORMAT_R16_UNORM_X8_TYPELESS);
            assert_eq!(
                dev_xbox_create_shader_resource_view_x(
                    dev_ptr,
                    &rd_uav_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &srv_119_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                    slot_handle(7).ptr as *const D3D12_RESOURCE_DESC1,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                ),
                S_OK
            );

            // 8..=10: SRV-first D16_UNORM_S8_UINT locks R32Float via slot 70 SRV(56), then
            // slots 19 & 71 UAV(56) reuse it with zero conflict.
            let srv_first_x = make_srv_x(va_d16s8_srv_first, DXGI_FORMAT_R16_UNORM);
            assert_eq!(
                dev_xbox_create_shader_resource_view_x(
                    dev_ptr,
                    &rd_srv_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &srv_first_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                    slot_handle(8).ptr as *const D3D12_RESOURCE_DESC1,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                ),
                S_OK
            );
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_srv_first,
                std::ptr::null_mut(),
                &uav_r16,
                slot_handle(9),
            );
            let srv_first_uav_x = make_uav_x(va_d16s8_srv_first, DXGI_FORMAT_R16_UNORM);
            dev_xbox_create_unordered_access_view_x(
                dev_ptr,
                &rd_srv_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                &srv_first_uav_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                slot_handle(10),
            );

            // 11..=14: Non-regression rejects R16_UINT/R16_SINT/R16_FLOAT on D16_UNORM_S8_UINT.
            let uav_uint = make_uav(DXGI_FORMAT_R16_UINT);
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_uav_first,
                std::ptr::null_mut(),
                &uav_uint,
                slot_handle(11),
            );
            let uav_sint_x = make_uav_x(va_d16s8_uav_first, DXGI_FORMAT_R16_SINT);
            dev_xbox_create_unordered_access_view_x(
                dev_ptr,
                &rd_uav_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                &uav_sint_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                slot_handle(12),
            );
            let uav_float = make_uav(DXGI_FORMAT_R16_FLOAT);
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_uav_first,
                std::ptr::null_mut(),
                &uav_float,
                slot_handle(13),
            );
            let srv_uint_x = make_srv_x(va_d16s8_uav_first, DXGI_FORMAT_R16_UINT);
            assert_eq!(
                dev_xbox_create_shader_resource_view_x(
                    dev_ptr,
                    &rd_uav_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &srv_uint_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                    slot_handle(14).ptr as *const D3D12_RESOURCE_DESC1,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                ),
                S_OK
            );

            // 15..=18: Non-regression rejects R16_UNORM on D32_FLOAT_S8X24_UINT across all 4 slots.
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_d32s8,
                std::ptr::null_mut(),
                &uav_r16,
                slot_handle(15),
            );
            let uav_d32_r16_x = make_uav_x(va_d32s8, DXGI_FORMAT_R16_UNORM);
            dev_xbox_create_unordered_access_view_x(
                dev_ptr,
                &rd_d32s8 as *const D3D12_RESOURCE_DESC as *mut c_void,
                &uav_d32_r16_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                slot_handle(16),
            );
            ((*dev.vtbl).create_shader_resource_view)(
                dev_ptr,
                res_d32s8,
                &srv_r16,
                slot_handle(17),
            );
            let srv_d32_r16_x = make_srv_x(va_d32s8, DXGI_FORMAT_R16_UNORM);
            assert_eq!(
                dev_xbox_create_shader_resource_view_x(
                    dev_ptr,
                    &rd_d32s8 as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &srv_d32_r16_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                    slot_handle(18).ptr as *const D3D12_RESOURCE_DESC1,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                ),
                S_OK
            );

            // 19..=20: Non-regression keeps R16_TYPELESS (D16Unorm) on Format::R16Unorm directly.
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_d16,
                std::ptr::null_mut(),
                &uav_r16,
                slot_handle(19),
            );
            let srv_d16_x = make_srv_x(va_d16, DXGI_FORMAT_R16_UNORM);
            assert_eq!(
                dev_xbox_create_shader_resource_view_x(
                    dev_ptr,
                    &rd_d16 as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &srv_d16_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                    slot_handle(20).ptr as *const D3D12_RESOURCE_DESC1,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                ),
                S_OK
            );
        });

        assert_eq!(views.len(), 21);
        for (i, v) in views[0..=5].iter().enumerate() {
            assert_eq!(v.status, "ok", "view {i}");
            assert_eq!(v.backing, Some("storage"), "view {i}");
            assert_eq!(v.resolved_fmt, "R32Float", "view {i}");
        }
        for (i, v) in views[6..=7].iter().enumerate() {
            assert_eq!(v.status, "ok", "view {}", i + 6);
            assert_eq!(v.backing, Some("depth"), "view {}", i + 6);
        }
        for (i, v) in views[8..=10].iter().enumerate() {
            assert_eq!(v.status, "ok", "view {}", i + 8);
            assert_eq!(v.backing, Some("storage"), "view {}", i + 8);
            assert_eq!(v.resolved_fmt, "R32Float", "view {}", i + 8);
        }
        assert_eq!(views[11].status, "incompatible_storage_format");
        assert_eq!(views[12].status, "incompatible_storage_format");
        assert_eq!(views[13].status, "incompatible_storage_format");
        assert_eq!(views[14].status, "incompatible_view_format");
        assert_eq!(views[15].status, "incompatible_storage_format");
        assert_eq!(views[16].status, "incompatible_storage_format");
        assert_eq!(views[17].status, "incompatible_view_format");
        assert_eq!(views[18].status, "incompatible_view_format");
        for (i, v) in views[19..=20].iter().enumerate() {
            assert_eq!(v.status, "ok", "view {}", i + 19);
            assert_eq!(v.backing, Some("storage"), "view {}", i + 19);
            assert_eq!(v.resolved_fmt, "R16Unorm", "view {}", i + 19);
        }

        let (uav_first_sid, uav_first_fmt) = dual_uav_first
            .storage_for_aspect(TextureAspect::Depth)
            .unwrap();
        assert_eq!(uav_first_fmt, Format::R32Float);
        assert!(dual_uav_first.has_storage_srv_for_aspect(TextureAspect::Depth));
        assert!(dual_uav_first.has_depth_srv.load(Ordering::Acquire));
        assert_eq!(
            dual_srv_first
                .storage_for_aspect(TextureAspect::Depth)
                .map(|(_, f)| f),
            Some(Format::R32Float)
        );
        assert!(!dual_d32s8.has_any_storage());
        assert_eq!(
            dual_d16
                .storage_for_aspect(TextureAspect::Depth)
                .map(|(_, f)| f),
            Some(Format::R16Unorm)
        );

        {
            // 13 admitted SRV/UAV calls deduplicate per (TextureId, TextureViewCacheKey)
            // down to 7 distinct host views (separating SRV vs UAV and distinct textures).
            let created = &host.rec().created_views;
            assert_eq!(created.len(), 7);
            for (_, vd) in &created[0..=1] {
                assert_eq!(vd.texture, uav_first_sid);
                assert_eq!(vd.format, Format::R32Float);
                assert_eq!(vd.aspect, TextureAspect::Color);
            }
            assert_eq!(created[2].1.texture, dual_uav_first.depth_id);
            assert_eq!(created[2].1.format, Format::D32FloatS8Uint);
            assert_eq!(created[2].1.aspect, TextureAspect::Depth);
            for (_, vd) in &created[3..=4] {
                assert_eq!(vd.format, Format::R32Float);
                assert_eq!(vd.aspect, TextureAspect::Color);
            }
            for (_, vd) in &created[5..=6] {
                assert_eq!(vd.format, Format::R16Unorm);
                assert_eq!(vd.aspect, TextureAspect::Color);
            }
        }

        // DSV -> UAV and UAV -> DSV barrier sync via StagedSubresourceCopy (f32 Depth <-> Color).
        let mut promo_list_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_command_list)(
                    dev_ptr,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc_ptr,
                    std::ptr::null_mut(),
                    &crate::com::IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut promo_list_ptr,
                )
            },
            S_OK
        );
        let promo_list =
            unsafe { crate::cmdlist::ID3D12GraphicsCommandList::from_raw(promo_list_ptr) }.unwrap();

        host.rec().ops.clear();
        {
            let mut coh = dual_uav_first.coherence.lock().unwrap();
            coh[0].depth_plane.dirty = DirtyState::DepthDirty;
            coh[0].depth_state = ResourceState::DepthStencilWrite;
            coh[0].depth_plane.storage_state = ResourceState::Common;
        }
        let dw_to_uav = D3D12_RESOURCE_BARRIER::transition(
            res_uav_first,
            0,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        unsafe { ((*promo_list.vtbl).resource_barrier)(promo_list_ptr, 1, &dw_to_uav) };
        let staging_id = dual_uav_first.staging_buffer.lock().unwrap().unwrap();
        {
            let rec = host.rec();
            assert!(rec.ops.iter().any(|op| matches!(
                op,
                HostOp::CopyTexToBuf(c) if c.buffer == staging_id
                    && c.texture.texture == dual_uav_first.depth_id
                    && c.texture.subresource.aspect == TextureAspect::Depth
                    && c.row_pitch == 8 * 4
                    && c.slice_pitch == 8 * 8 * 4
            )));
            assert!(rec.ops.iter().any(|op| matches!(
                op,
                HostOp::CopyBufToTex(c) if c.buffer == staging_id
                    && c.texture.texture == uav_first_sid
                    && c.texture.subresource.aspect == TextureAspect::Color
                    && c.row_pitch == 8 * 4
                    && c.slice_pitch == 8 * 8 * 4
            )));
        }

        host.rec().ops.clear();
        {
            let mut coh = dual_uav_first.coherence.lock().unwrap();
            coh[0].depth_plane.dirty = DirtyState::StorageDirty;
            coh[0].depth_state = ResourceState::DepthStencilWrite;
            coh[0].depth_plane.storage_state = ResourceState::UnorderedAccess;
        }
        let uav_to_dw = D3D12_RESOURCE_BARRIER::transition(
            res_uav_first,
            0,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        );
        unsafe { ((*promo_list.vtbl).resource_barrier)(promo_list_ptr, 1, &uav_to_dw) };
        {
            let rec = host.rec();
            assert!(rec.ops.iter().any(|op| matches!(
                op,
                HostOp::Barrier(Barrier {
                    target: BarrierTarget::Buffer(buffer),
                    before: ResourceState::CopyDest,
                    after: ResourceState::CopySource,
                }) if *buffer == staging_id
            )));
            assert!(rec.ops.iter().any(|op| matches!(
                op,
                HostOp::CopyTexToBuf(c) if c.buffer == staging_id
                    && c.texture.texture == uav_first_sid
                    && c.texture.subresource.aspect == TextureAspect::Color
                    && c.row_pitch == 8 * 4
                    && c.slice_pitch == 8 * 8 * 4
            )));
            assert!(rec.ops.iter().any(|op| matches!(
                op,
                HostOp::CopyBufToTex(c) if c.buffer == staging_id
                    && c.texture.texture == dual_uav_first.depth_id
                    && c.texture.subresource.aspect == TextureAspect::Depth
                    && c.row_pitch == 8 * 4
                    && c.slice_pitch == 8 * 8 * 4
            )));
        }

        assert_eq!(unsafe { ((*promo_list.vtbl).close)(promo_list_ptr) }, S_OK);
        release_com(res_d16);
        release_com(res_d32s8);
        release_com(res_srv_first);
        release_com(res_uav_first);
        release_com(promo_list_ptr);
        release_com(promo_heap);
    }

    // 6. Dual-plane coexistence, independent coherence, ClearUAV routing, selective ClearDSV,
    //    and stencil-first -> depth-second staging buffer sizing (#468).
    let deferred_plane_check = {
        use crate::types::{
            D3D12_GPU_DESCRIPTOR_HANDLE, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R8_SINT,
            DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R32_FLOAT,
        };

        let (plane_heap, plane_cpu0, _plane_inc) = make_heap(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            32,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        );
        let plane_heap_obj =
            unsafe { crate::heap::ID3D12DescriptorHeap::from_raw(plane_heap) }.unwrap();
        let plane_gpu0 = unsafe { ((*plane_heap_obj.vtbl).get_gpu_handle)(plane_heap) };
        let cpu_slot = |idx: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: plane_cpu0.ptr + srv_inc * idx,
        };
        let gpu_slot = |idx: usize| D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: plane_gpu0.ptr + (srv_inc * idx) as u64,
        };

        // (a) D16_UNORM_S8_UINT: stencil-first (R8_UINT) then depth (R16_UNORM -> R32Float).
        let (res_s_first, _rd_s_first) =
            make_dual(0x8000_0000, DXGI_FORMAT_D16_UNORM_S8_UINT, 8, 8, 1, 1);
        let dual_s_first = unsafe { ID3D12Resource::from_raw(res_s_first) }
            .unwrap()
            .state
            .inner
            .dual_depth_uav
            .clone()
            .unwrap();

        // (b) D16_UNORM_S8_UINT: depth-first (R16_UNORM -> R32Float) then stencil (R8_UINT).
        let (res_d_first, _rd_d_first) =
            make_dual(0x8100_0000, DXGI_FORMAT_D16_UNORM_S8_UINT, 8, 8, 1, 1);
        let dual_d_first = unsafe { ID3D12Resource::from_raw(res_d_first) }
            .unwrap()
            .state
            .inner
            .dual_depth_uav
            .clone()
            .unwrap();

        // (c) D32_FLOAT_S8X24_UINT (20) with depth (R32_FLOAT) + stencil (R8_UINT).
        let (res_d32s8_both, _rd_d32s8_both) =
            make_dual(0x8200_0000, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 8, 8, 1, 1);
        let dual_d32s8_both = unsafe { ID3D12Resource::from_raw(res_d32s8_both) }
            .unwrap()
            .state
            .inner
            .dual_depth_uav
            .clone()
            .unwrap();

        // (d) R32G8X24_TYPELESS (19) with depth (R32_FLOAT) + stencil (R8_UINT).
        let (res_r32g8_both, _rd_r32g8_both) =
            make_dual(0x8300_0000, DXGI_FORMAT_R32G8X24_TYPELESS, 8, 8, 1, 1);
        let dual_r32g8_both = unsafe { ID3D12Resource::from_raw(res_r32g8_both) }
            .unwrap()
            .state
            .inner
            .dual_depth_uav
            .clone()
            .unwrap();

        let uav_2d = |fmt: DXGI_FORMAT| D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: fmt,
            view_dimension: 4,
            first_element_or_mip: 0,
            num_elements_or_plane: 0,
            structure_byte_stride: 0,
        };

        let (_, dual_views) = with_captured_depth_uav_views(|| unsafe {
            // D16S8 order A: stencil (slot 0), then depth (slot 1).
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_s_first,
                std::ptr::null_mut(),
                &uav_2d(DXGI_FORMAT_R8_UINT),
                cpu_slot(0),
            );
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_s_first,
                std::ptr::null_mut(),
                &uav_2d(DXGI_FORMAT_R16_UNORM),
                cpu_slot(1),
            );
            // Same-plane conflicts on D16S8 order A (slots 2, 3) + UNKNOWN ambiguous (slot 4).
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_s_first,
                std::ptr::null_mut(),
                &uav_2d(DXGI_FORMAT_R32_UINT),
                cpu_slot(2),
            );
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_s_first,
                std::ptr::null_mut(),
                &uav_2d(DXGI_FORMAT_R8_SINT),
                cpu_slot(3),
            );
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_s_first,
                std::ptr::null_mut(),
                &uav_2d(DXGI_FORMAT_UNKNOWN),
                cpu_slot(4),
            );

            // D16S8 order B: depth (slot 5), then stencil (slot 6).
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_d_first,
                std::ptr::null_mut(),
                &uav_2d(DXGI_FORMAT_R16_UNORM),
                cpu_slot(5),
            );
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_d_first,
                std::ptr::null_mut(),
                &uav_2d(DXGI_FORMAT_R8_UINT),
                cpu_slot(6),
            );

            // D32_FLOAT_S8X24_UINT: depth (slot 7) + stencil (slot 8).
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_d32s8_both,
                std::ptr::null_mut(),
                &uav_2d(DXGI_FORMAT_R32_FLOAT),
                cpu_slot(7),
            );
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_d32s8_both,
                std::ptr::null_mut(),
                &uav_2d(DXGI_FORMAT_R8_UINT),
                cpu_slot(8),
            );

            // R32G8X24_TYPELESS: stencil (slot 9) + depth (slot 10).
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_r32g8_both,
                std::ptr::null_mut(),
                &uav_2d(DXGI_FORMAT_R8_UINT),
                cpu_slot(9),
            );
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                res_r32g8_both,
                std::ptr::null_mut(),
                &uav_2d(DXGI_FORMAT_R32_FLOAT),
                cpu_slot(10),
            );
        });

        assert_eq!(dual_views.len(), 11);
        assert_eq!(dual_views[0].status, "ok");
        assert_eq!(dual_views[0].resolved_fmt, "R8Uint");
        assert_eq!(dual_views[1].status, "ok");
        assert_eq!(dual_views[1].resolved_fmt, "R32Float");
        assert_eq!(dual_views[2].status, "storage_format_conflict");
        assert_eq!(dual_views[3].status, "storage_format_conflict");
        assert_eq!(dual_views[4].status, "unknown_uav_format");
        assert_eq!(dual_views[5].status, "ok");
        assert_eq!(dual_views[5].resolved_fmt, "R32Float");
        assert_eq!(dual_views[6].status, "ok");
        assert_eq!(dual_views[6].resolved_fmt, "R8Uint");
        assert_eq!(dual_views[7].status, "ok");
        assert_eq!(dual_views[7].resolved_fmt, "R32Float");
        assert_eq!(dual_views[8].status, "ok");
        assert_eq!(dual_views[8].resolved_fmt, "R8Uint");
        assert_eq!(dual_views[9].status, "ok");
        assert_eq!(dual_views[9].resolved_fmt, "R8Uint");
        assert_eq!(dual_views[10].status, "ok");
        assert_eq!(dual_views[10].resolved_fmt, "R32Float");

        let (sf_depth_id, sf_depth_fmt) = dual_s_first
            .storage_for_aspect(TextureAspect::Depth)
            .unwrap();
        let (sf_stencil_id, sf_stencil_fmt) = dual_s_first
            .storage_for_aspect(TextureAspect::Stencil)
            .unwrap();
        assert_eq!(sf_depth_fmt, Format::R32Float);
        assert_eq!(sf_stencil_fmt, Format::R8Uint);
        assert_ne!(sf_depth_id, sf_stencil_id);

        let (df_depth_id, _) = dual_d_first
            .storage_for_aspect(TextureAspect::Depth)
            .unwrap();
        let (df_stencil_id, _) = dual_d_first
            .storage_for_aspect(TextureAspect::Stencil)
            .unwrap();
        assert_ne!(df_depth_id, df_stencil_id);

        let (d32_depth_id, d32_depth_fmt) = dual_d32s8_both
            .storage_for_aspect(TextureAspect::Depth)
            .unwrap();
        let (d32_stencil_id, d32_stencil_fmt) = dual_d32s8_both
            .storage_for_aspect(TextureAspect::Stencil)
            .unwrap();
        assert_eq!(d32_depth_fmt, Format::R32Float);
        assert_eq!(d32_stencil_fmt, Format::R8Uint);
        assert_ne!(d32_depth_id, d32_stencil_id);

        let (r32g8_depth_id, r32g8_depth_fmt) = dual_r32g8_both
            .storage_for_aspect(TextureAspect::Depth)
            .unwrap();
        let (r32g8_stencil_id, r32g8_stencil_fmt) = dual_r32g8_both
            .storage_for_aspect(TextureAspect::Stencil)
            .unwrap();
        assert_eq!(r32g8_depth_fmt, Format::R32Float);
        assert_eq!(r32g8_stencil_fmt, Format::R8Uint);
        assert_ne!(r32g8_depth_id, r32g8_stencil_id);

        let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            format: DXGI_FORMAT_D16_UNORM_S8_UINT,
            view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            flags: 0,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        };
        unsafe {
            ((*dev.vtbl).create_depth_stencil_view)(
                dev_ptr,
                res_s_first,
                &dsv_desc,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: dsv_cpu0.ptr + dsv_inc * 3,
                },
            );
        }

        let mut plane_list_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_command_list)(
                    dev_ptr,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc_ptr,
                    std::ptr::null_mut(),
                    &crate::com::IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut plane_list_ptr,
                )
            },
            S_OK
        );
        let plane_list =
            unsafe { crate::cmdlist::ID3D12GraphicsCommandList::from_raw(plane_list_ptr) }.unwrap();

        let xbox_plane_vtbl = unsafe {
            &*(plane_list.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl
                as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl)
        };

        // ClearUAVUint on stencil slot (0) targets ONLY stencil_storage & marks ONLY stencil_plane StorageDirty.
        host.rec().ops.clear();
        host.rec().created_buffers.clear();
        host.rec().clear_colors.clear();
        {
            let mut coh = dual_s_first.coherence.lock().unwrap();
            coh[0].depth_state = ResourceState::DepthStencilWrite;
            coh[0].depth_plane.dirty = DirtyState::Clean;
            coh[0].stencil_plane.dirty = DirtyState::DepthDirty;
            coh[0].stencil_plane.storage_state = ResourceState::Common;
        }
        let clear_u = [7u32, 0, 0, 0];
        unsafe {
            (xbox_plane_vtbl.clear_unordered_access_view_uint)(
                plane_list_ptr,
                gpu_slot(0),
                cpu_slot(0),
                res_s_first,
                &clear_u,
                0,
                std::ptr::null(),
            );
        }
        // Stencil-first sync MUST allocate a single staging buffer sized for max plane (4 B/px = 256 bytes).
        let plane_staging_id = dual_s_first.staging_buffer.lock().unwrap().unwrap();
        {
            let rec = host.rec();
            assert_eq!(rec.created_buffers.len(), 1);
            assert_eq!(rec.created_buffers[0].0, plane_staging_id);
            assert_eq!(rec.created_buffers[0].1.size, 8 * 8 * 4);
            assert_eq!(rec.clear_colors.len(), 1);
            assert_eq!(rec.clear_colors[0].0, sf_stencil_id);
            assert!(rec.ops.iter().any(|op| matches!(
                op,
                HostOp::CopyTexToBuf(c) if c.buffer == plane_staging_id
                    && c.texture.texture == dual_s_first.depth_id
                    && c.texture.subresource.aspect == TextureAspect::Stencil
            )));
        }
        {
            let coh = dual_s_first.coherence.lock().unwrap();
            assert_eq!(coh[0].depth_plane.dirty, DirtyState::Clean);
            assert_eq!(coh[0].stencil_plane.dirty, DirtyState::StorageDirty);
        }

        // ClearUAVFloat on depth slot (1) targets ONLY depth_storage, reuses the SAME staging buffer
        // with 4 B/px depth copy pitches, and preserves stencil_plane StorageDirty!
        host.rec().ops.clear();
        host.rec().created_buffers.clear();
        host.rec().clear_colors.clear();
        {
            let mut coh = dual_s_first.coherence.lock().unwrap();
            coh[0].depth_plane.dirty = DirtyState::DepthDirty;
            coh[0].depth_plane.storage_state = ResourceState::Common;
        }
        let clear_f = [0.25f32, 0.0, 0.0, 0.0];
        unsafe {
            (xbox_plane_vtbl.clear_unordered_access_view_float)(
                plane_list_ptr,
                gpu_slot(1),
                cpu_slot(1),
                res_s_first,
                &clear_f,
                0,
                std::ptr::null(),
            );
        }
        {
            let rec = host.rec();
            assert!(
                rec.created_buffers.is_empty(),
                "must reuse max-plane staging buffer"
            );
            assert_eq!(rec.clear_colors.len(), 1);
            assert_eq!(rec.clear_colors[0].0, sf_depth_id);
            assert!(rec.ops.iter().any(|op| matches!(
                op,
                HostOp::CopyTexToBuf(c) if c.buffer == plane_staging_id
                    && c.texture.texture == dual_s_first.depth_id
                    && c.texture.subresource.aspect == TextureAspect::Depth
                    && c.row_pitch == 8 * 4
                    && c.slice_pitch == 8 * 8 * 4
            )));
        }
        {
            let coh = dual_s_first.coherence.lock().unwrap();
            assert_eq!(coh[0].depth_plane.dirty, DirtyState::StorageDirty);
            assert_eq!(coh[0].stencil_plane.dirty, DirtyState::StorageDirty);
        }

        // Selective ClearDepthStencilView (DEPTH only) syncs back ONLY depth plane and leaves
        // stencil_plane StorageDirty intact.
        host.rec().ops.clear();
        host.rec().clear_ds_planes.clear();
        unsafe {
            (xbox_plane_vtbl.clear_depth_stencil_view)(
                plane_list_ptr,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: dsv_cpu0.ptr + dsv_inc * 3,
                },
                1, // D3D12_CLEAR_FLAG_DEPTH
                0.5,
                0,
                0,
                std::ptr::null(),
            );
        }
        {
            let rec = host.rec();
            assert_eq!(rec.clear_ds_planes.len(), 1);
            assert!(rec.ops.iter().any(|op| matches!(
                op,
                HostOp::CopyBufToTex(c) if c.texture.texture == dual_s_first.depth_id
                    && c.texture.subresource.aspect == TextureAspect::Depth
            )));
            assert!(!rec.ops.iter().any(|op| matches!(
                op,
                HostOp::CopyBufToTex(c) if c.texture.texture == dual_s_first.depth_id
                    && c.texture.subresource.aspect == TextureAspect::Stencil
            )));
        }
        {
            let coh = dual_s_first.coherence.lock().unwrap();
            assert_eq!(coh[0].depth_plane.dirty, DirtyState::DepthDirty);
            assert_eq!(coh[0].stencil_plane.dirty, DirtyState::StorageDirty);
        }

        // Selective ClearDepthStencilView (STENCIL only) syncs back ONLY stencil plane and leaves
        // depth_plane DepthDirty intact.
        host.rec().ops.clear();
        unsafe {
            (xbox_plane_vtbl.clear_depth_stencil_view)(
                plane_list_ptr,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: dsv_cpu0.ptr + dsv_inc * 3,
                },
                2, // D3D12_CLEAR_FLAG_STENCIL
                0.0,
                9,
                0,
                std::ptr::null(),
            );
        }
        {
            let rec = host.rec();
            assert!(rec.ops.iter().any(|op| matches!(
                op,
                HostOp::CopyBufToTex(c) if c.texture.texture == dual_s_first.depth_id
                    && c.texture.subresource.aspect == TextureAspect::Stencil
            )));
            assert!(!rec.ops.iter().any(|op| matches!(
                op,
                HostOp::CopyBufToTex(c) if c.texture.texture == dual_s_first.depth_id
                    && c.texture.subresource.aspect == TextureAspect::Depth
            )));
        }
        {
            let coh = dual_s_first.coherence.lock().unwrap();
            assert_eq!(coh[0].depth_plane.dirty, DirtyState::DepthDirty);
            assert_eq!(coh[0].stencil_plane.dirty, DirtyState::DepthDirty);
        }

        // Regression (#471 P1): CopyDest pre-sync + per-plane CopyTextureRegion destination
        // marking must preserve untouched plane's pending StorageDirty sync in both directions.
        {
            use crate::types::{
                D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
                D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_TEXTURE_COPY_LOCATION,
                D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            };

            let upload_props = D3D12_HEAP_PROPERTIES {
                ty: D3D12_HEAP_TYPE_UPLOAD,
                ..Default::default()
            };
            let upload_desc = D3D12_RESOURCE_DESC {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                alignment: 0,
                width: 4096,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_UNKNOWN,
                sample_desc: DXGI_SAMPLE_DESC {
                    count: 1,
                    quality: 0,
                },
                layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                flags: 0,
            };
            let mut upload_buf: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    ((*dev.vtbl).create_committed_resource)(
                        dev_ptr,
                        &upload_props,
                        0,
                        &upload_desc,
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                        std::ptr::null(),
                        &crate::com::IID_ID3D12RESOURCE,
                        &mut upload_buf,
                    )
                },
                S_OK
            );
            let src_loc_depth = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
                upload_buf,
                D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    offset: 0,
                    format: DXGI_FORMAT_R32_FLOAT,
                    width: 8,
                    height: 8,
                    depth: 1,
                    row_pitch: 256,
                },
            );
            let src_loc_stencil = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
                upload_buf,
                D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    offset: 0,
                    format: DXGI_FORMAT_R8_UINT,
                    width: 8,
                    height: 8,
                    depth: 1,
                    row_pitch: 256,
                },
            );
            let dst_loc_depth = D3D12_TEXTURE_COPY_LOCATION::subresource(res_s_first, 0);
            let dst_loc_stencil = D3D12_TEXTURE_COPY_LOCATION::subresource(res_s_first, 1);
            let to_copy_dest = D3D12_RESOURCE_BARRIER::transition(
                res_s_first,
                0,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let back_to_uav = D3D12_RESOURCE_BARRIER::transition(
                res_s_first,
                0,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );

            // (1) Stencil StorageDirty + CopyDest barrier + depth-plane CopyTextureRegion -> UAV.
            host.rec().ops.clear();
            {
                let mut coh = dual_s_first.coherence.lock().unwrap();
                coh[0].depth_state = ResourceState::DepthStencilWrite;
                coh[0].depth_plane.dirty = DirtyState::Clean;
                coh[0].depth_plane.storage_state = ResourceState::UnorderedAccess;
                coh[0].stencil_plane.dirty = DirtyState::StorageDirty;
                coh[0].stencil_plane.storage_state = ResourceState::UnorderedAccess;
            }
            unsafe {
                (xbox_plane_vtbl.resource_barrier)(plane_list_ptr, 1, &to_copy_dest);
                (xbox_plane_vtbl.copy_texture_region)(
                    plane_list_ptr,
                    &dst_loc_depth,
                    0,
                    0,
                    0,
                    &src_loc_depth,
                    std::ptr::null(),
                );
                (xbox_plane_vtbl.resource_barrier)(plane_list_ptr, 1, &back_to_uav);
            }
            {
                let rec = host.rec();
                let stencil_pull_idx = rec
                    .ops
                    .iter()
                    .position(|op| {
                        matches!(
                            op,
                            HostOp::CopyBufToTex(c)
                                if c.buffer == plane_staging_id
                                    && c.texture.texture == dual_s_first.depth_id
                                    && c.texture.subresource.aspect == TextureAspect::Stencil
                        )
                    })
                    .expect("CopyDest must pre-sync pending stencil StorageDirty -> depth_id");
                let depth_copy_idx = rec
                    .ops
                    .iter()
                    .position(|op| {
                        matches!(
                            op,
                            HostOp::CopyBufToTex(c)
                                if c.buffer != plane_staging_id
                                    && c.texture.texture == dual_s_first.depth_id
                                    && c.texture.subresource.aspect == TextureAspect::Depth
                        )
                    })
                    .expect("expected depth-plane buffer->texture CopyTextureRegion");
                assert!(
                    stencil_pull_idx < depth_copy_idx,
                    "stencil pre-sync must precede depth copy"
                );
                assert!(rec.ops[depth_copy_idx + 1..].iter().any(|op| matches!(
                    op,
                    HostOp::CopyBufToTex(c)
                        if c.buffer == plane_staging_id
                            && c.texture.texture == sf_stencil_id
                            && c.texture.subresource.aspect == TextureAspect::Color
                )));
                assert!(rec.ops[depth_copy_idx + 1..].iter().any(|op| matches!(
                    op,
                    HostOp::CopyBufToTex(c)
                        if c.buffer == plane_staging_id
                            && c.texture.texture == sf_depth_id
                            && c.texture.subresource.aspect == TextureAspect::Color
                )));
            }

            // (2) Symmetric: depth StorageDirty + CopyDest barrier + stencil-plane CopyTextureRegion -> UAV.
            host.rec().ops.clear();
            {
                let mut coh = dual_s_first.coherence.lock().unwrap();
                coh[0].depth_state = ResourceState::DepthStencilWrite;
                coh[0].depth_plane.dirty = DirtyState::StorageDirty;
                coh[0].depth_plane.storage_state = ResourceState::UnorderedAccess;
                coh[0].stencil_plane.dirty = DirtyState::Clean;
                coh[0].stencil_plane.storage_state = ResourceState::UnorderedAccess;
            }
            unsafe {
                (xbox_plane_vtbl.resource_barrier)(plane_list_ptr, 1, &to_copy_dest);
                (xbox_plane_vtbl.copy_texture_region)(
                    plane_list_ptr,
                    &dst_loc_stencil,
                    0,
                    0,
                    0,
                    &src_loc_stencil,
                    std::ptr::null(),
                );
                (xbox_plane_vtbl.resource_barrier)(plane_list_ptr, 1, &back_to_uav);
            }
            {
                let rec = host.rec();
                let depth_pull_idx = rec
                    .ops
                    .iter()
                    .position(|op| {
                        matches!(
                            op,
                            HostOp::CopyBufToTex(c)
                                if c.buffer == plane_staging_id
                                    && c.texture.texture == dual_s_first.depth_id
                                    && c.texture.subresource.aspect == TextureAspect::Depth
                        )
                    })
                    .expect("CopyDest must pre-sync pending depth StorageDirty -> depth_id");
                let stencil_copy_idx = rec
                    .ops
                    .iter()
                    .position(|op| {
                        matches!(
                            op,
                            HostOp::CopyBufToTex(c)
                                if c.buffer != plane_staging_id
                                    && c.texture.texture == dual_s_first.depth_id
                                    && c.texture.subresource.aspect == TextureAspect::Stencil
                        )
                    })
                    .expect("expected stencil-plane buffer->texture CopyTextureRegion");
                assert!(
                    depth_pull_idx < stencil_copy_idx,
                    "depth pre-sync must precede stencil copy"
                );
                assert!(rec.ops[stencil_copy_idx + 1..].iter().any(|op| matches!(
                    op,
                    HostOp::CopyBufToTex(c)
                        if c.buffer == plane_staging_id
                            && c.texture.texture == sf_depth_id
                            && c.texture.subresource.aspect == TextureAspect::Color
                )));
                assert!(rec.ops[stencil_copy_idx + 1..].iter().any(|op| matches!(
                    op,
                    HostOp::CopyBufToTex(c)
                        if c.buffer == plane_staging_id
                            && c.texture.texture == sf_stencil_id
                            && c.texture.subresource.aspect == TextureAspect::Color
                )));
            }

            // (3) Without intervening CopyDest barrier, single-plane CopyTextureRegion marks ONLY
            //     the copied plane DepthDirty and leaves the untouched plane's StorageDirty intact.
            host.rec().ops.clear();
            {
                let mut coh = dual_s_first.coherence.lock().unwrap();
                coh[0].depth_state = ResourceState::CopyDest;
                coh[0].depth_plane.dirty = DirtyState::Clean;
                coh[0].stencil_plane.dirty = DirtyState::StorageDirty;
            }
            unsafe {
                (xbox_plane_vtbl.copy_texture_region)(
                    plane_list_ptr,
                    &dst_loc_depth,
                    0,
                    0,
                    0,
                    &src_loc_depth,
                    std::ptr::null(),
                );
            }
            {
                let coh = dual_s_first.coherence.lock().unwrap();
                assert_eq!(coh[0].depth_plane.dirty, DirtyState::DepthDirty);
                assert_eq!(coh[0].stencil_plane.dirty, DirtyState::StorageDirty);
            }
            assert!(!host.rec().ops.iter().any(|op| matches!(
                op,
                HostOp::CopyTexToBuf(c) if c.texture.texture == sf_stencil_id
            )));

            host.rec().ops.clear();
            {
                let mut coh = dual_s_first.coherence.lock().unwrap();
                coh[0].depth_state = ResourceState::CopyDest;
                coh[0].depth_plane.dirty = DirtyState::StorageDirty;
                coh[0].stencil_plane.dirty = DirtyState::Clean;
            }
            unsafe {
                (xbox_plane_vtbl.copy_texture_region)(
                    plane_list_ptr,
                    &dst_loc_stencil,
                    0,
                    0,
                    0,
                    &src_loc_stencil,
                    std::ptr::null(),
                );
            }
            {
                let coh = dual_s_first.coherence.lock().unwrap();
                assert_eq!(coh[0].depth_plane.dirty, DirtyState::StorageDirty);
                assert_eq!(coh[0].stencil_plane.dirty, DirtyState::DepthDirty);
            }
            assert!(!host.rec().ops.iter().any(|op| matches!(
                op,
                HostOp::CopyTexToBuf(c) if c.texture.texture == sf_depth_id
            )));

            // (4) CopyResource destination pre-syncs pending stencil StorageDirty before copying.
            host.rec().ops.clear();
            {
                let mut coh = dual_s_first.coherence.lock().unwrap();
                coh[0].depth_state = ResourceState::Common;
                coh[0].depth_plane.dirty = DirtyState::Clean;
                coh[0].stencil_plane.dirty = DirtyState::StorageDirty;
                coh[0].stencil_plane.storage_state = ResourceState::UnorderedAccess;
            }
            unsafe {
                (xbox_plane_vtbl.copy_resource)(plane_list_ptr, res_s_first, res_d_first);
            }
            {
                let rec = host.rec();
                let stencil_pull_idx = rec
                    .ops
                    .iter()
                    .position(|op| {
                        matches!(
                            op,
                            HostOp::CopyBufToTex(c)
                                if c.buffer == plane_staging_id
                                    && c.texture.texture == dual_s_first.depth_id
                                    && c.texture.subresource.aspect == TextureAspect::Stencil
                        )
                    })
                    .expect("CopyResource dst must pre-sync pending stencil StorageDirty");
                let copy_idx = rec
                    .ops
                    .iter()
                    .position(|op| matches!(op, HostOp::CopyTex))
                    .expect("expected CopyResource CopyTex");
                assert!(
                    stencil_pull_idx < copy_idx,
                    "dst stencil pre-sync must precede CopyResource CopyTex"
                );
            }

            release_com(upload_buf);
        }

        assert_eq!(unsafe { ((*plane_list.vtbl).close)(plane_list_ptr) }, S_OK);
        release_com(plane_list_ptr);
        release_com(res_s_first);
        release_com(res_d_first);
        release_com(res_d32s8_both);
        release_com(res_r32g8_both);
        release_com(plane_heap);

        (
            dual_s_first.depth_id,
            sf_depth_id,
            sf_stencil_id,
            plane_staging_id,
            df_depth_id,
            df_stencil_id,
        )
    };

    release_com(list_ptr);
    release_com(alloc_ptr);
    release_com(dsv_heap);
    release_com(srv_heap);
    drop(dev);
    {
        let (
            dual_s_first_id,
            sf_depth_id,
            sf_stencil_id,
            plane_staging_id,
            df_depth_id,
            df_stencil_id,
        ) = deferred_plane_check;
        let rec = host.rec();
        assert!(rec.destroyed_textures.contains(&dual_d32s8_depth.depth_id));
        assert!(rec.destroyed_textures.contains(&d32s8_storage_id));
        assert!(rec.destroyed_buffers.contains(&staging_depth_id));
        assert!(
            rec.destroyed_textures
                .contains(&dual_d16s8_stencil.depth_id)
        );
        assert!(rec.destroyed_textures.contains(&d16s8_storage_id));
        assert!(rec.destroyed_buffers.contains(&staging_stencil_id));
        assert!(rec.destroyed_textures.contains(&dual_d24s8.depth_id));
        assert!(rec.destroyed_textures.contains(&d24s8_storage_id));
        assert!(rec.destroyed_textures.contains(&d24s8_depth_storage_id));
        assert!(rec.destroyed_textures.contains(&dual_s_first_id));
        assert!(rec.destroyed_textures.contains(&sf_depth_id));
        assert!(rec.destroyed_textures.contains(&sf_stencil_id));
        assert!(rec.destroyed_buffers.contains(&plane_staging_id));
        assert!(rec.destroyed_textures.contains(&df_depth_id));
        assert!(rec.destroyed_textures.contains(&df_stencil_id));
    }
}

#[test]
fn b4g4r4a4_and_b8g8r8x8_resource_views_alloc_and_pso() {
    use crate::com::{IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12PIPELINE_STATE, IID_ID3D12RESOURCE};
    use crate::types::{
        D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_DESCRIPTOR_HEAP_DESC,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_ALLOCATION_INFO,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SRV_DIMENSION_TEXTURE2D,
        D3D12_UNORDERED_ACCESS_VIEW_DESC,
    };

    let _milestone_guard = GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(ProxyHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let xbox_dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host_dyn),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let xbox_this = xbox_dev.as_void_ptr();

    let release_com = |ptr: *mut c_void| {
        if !ptr.is_null() {
            unsafe {
                let vtbl = *(ptr as *const *const IUnknownVtbl);
                ((*vtbl).release)(ptr);
            }
        }
    };

    // 1. GetResourceAllocationInfo uses 2 B/texel for DXGI_FORMAT_B4G4R4A4_UNORM (2560x1440).
    let b4444_rt_desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 2560,
        height: 1440,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_B4G4R4A4_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    };
    let mut alloc_info = D3D12_RESOURCE_ALLOCATION_INFO::default();
    let info_ptr = unsafe {
        ((*xbox_dev.vtbl).get_resource_allocation_info)(
            xbox_this,
            &mut alloc_info as *mut _ as *mut c_void,
            0,
            1,
            &b4444_rt_desc,
        )
    };
    assert!(!info_ptr.is_null());
    // A render target takes whole 64 KiB blocks, of 256x128 texels at 2 B/texel.
    let expected_2b_aligned = 2560u64.next_multiple_of(256) * 1440u64.next_multiple_of(128) * 2;
    assert_eq!(alloc_info.size_in_bytes, expected_2b_aligned);
    assert_eq!(alloc_info.alignment, 65536);

    // 2. GetCopyableFootprints preserves DXGI_FORMAT_B4G4R4A4_UNORM and 2 B/texel row size.
    let mut fp_desc = b4444_rt_desc;
    fp_desc.width = 4;
    fp_desc.height = 2;
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut num_rows = 0u32;
    let mut row_size = 0u64;
    let mut total_bytes = 0u64;
    unsafe {
        ((*xbox_dev.vtbl).get_copyable_footprints)(
            xbox_this,
            &fp_desc,
            0,
            1,
            0,
            &mut fp,
            &mut num_rows,
            &mut row_size,
            &mut total_bytes,
        );
    }
    assert_eq!(fp.format, DXGI_FORMAT_B4G4R4A4_UNORM);
    assert_eq!(fp.row_pitch, 256);
    assert_eq!(num_rows, 2);
    assert_eq!(row_size, 8);
    assert_eq!(total_bytes, 256 + 8);

    // 3. Slot 133 accepts 2560x1440 B4G4R4A4_UNORM ALLOW_RENDER_TARGET and preserves GetDesc.
    let mut b4444_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_xbox_create_placed_resource_x(
                xbox_this,
                0x6000_0000,
                &b4444_rt_desc as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET as usize,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                &mut b4444_ptr as *mut *mut c_void as usize,
                0,
                0,
                0,
                0,
            )
        },
        S_OK
    );
    let b4444_res = unsafe { ID3D12Resource::from_raw(b4444_ptr) }.unwrap();
    assert_eq!(
        b4444_res.state.inner.desc.format,
        DXGI_FORMAT_B4G4R4A4_UNORM
    );
    assert!(matches!(
        b4444_res.state.inner.handle,
        ResourceHandle::Texture {
            format: Format::B8G8R8A8Unorm,
            ..
        }
    ));

    // 4. Format support queries report expected color RT support for 115, 88, and 93.
    for fmt in [
        DXGI_FORMAT_B4G4R4A4_UNORM,
        DXGI_FORMAT_B8G8R8X8_UNORM,
        DXGI_FORMAT_B8G8R8X8_UNORM_SRGB,
    ] {
        let (s1, _) = format_support_for_dxgi(fmt);
        assert_ne!(s1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET, 0);
    }

    // 5. RTV, SRV, UAV creation and graphics PSO creation succeed for 115, 88, and 93.
    let mut rtv_heap: *mut c_void = std::ptr::null_mut();
    let rtv_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 4,
        flags: 0,
        node_mask: 0,
    };
    assert_eq!(
        unsafe {
            ((*xbox_dev.vtbl).create_descriptor_heap)(
                xbox_this,
                &rtv_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut rtv_heap,
            )
        },
        S_OK
    );
    let mut srv_heap: *mut c_void = std::ptr::null_mut();
    let srv_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 8,
        flags: 0,
        node_mask: 0,
    };
    assert_eq!(
        unsafe {
            ((*xbox_dev.vtbl).create_descriptor_heap)(
                xbox_this,
                &srv_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut srv_heap,
            )
        },
        S_OK
    );
    let rtv_heap_obj = unsafe { ID3D12DescriptorHeap::from_raw(rtv_heap) }.unwrap();
    let rtv_cpu = unsafe { ((*rtv_heap_obj.vtbl).get_cpu_handle)(rtv_heap) };
    let srv_heap_obj = unsafe { ID3D12DescriptorHeap::from_raw(srv_heap) }.unwrap();
    let srv_cpu = unsafe { ((*srv_heap_obj.vtbl).get_cpu_handle)(srv_heap) };

    let rtv_view = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_B4G4R4A4_UNORM,
        view_dimension: 4, // TEXTURE2D
        mip_slice: 0,
        plane_slice: 0,
    };
    unsafe {
        ((*xbox_dev.vtbl).create_render_target_view)(xbox_this, b4444_ptr, &rtv_view, rtv_cpu);
    }
    assert!(matches!(
        rtv_heap_obj.state.entry.slots.read().unwrap()[0],
        CpuDescriptorSlot::Rtv {
            format: Format::B8G8R8A8Unorm,
            width: 2560,
            height: 1440,
            ..
        }
    ));
    let srv_view = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_B4G4R4A4_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 0,
        num_elements_or_mips: 1,
        structure_byte_stride: 0,
    };
    unsafe {
        ((*xbox_dev.vtbl).create_shader_resource_view)(xbox_this, b4444_ptr, &srv_view, srv_cpu);
    }
    assert!(matches!(
        srv_heap_obj.state.entry.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(Descriptor::Texture(_))
    ));

    // Verify UAV creation with B4G4R4A4_UNORM resource.
    let b4444_uav_desc = D3D12_RESOURCE_DESC {
        width: 16,
        height: 16,
        flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..b4444_rt_desc
    };
    let mut b4444_uav_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_xbox_create_placed_resource_x(
                xbox_this,
                0x6100_0000,
                &b4444_uav_desc as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET as usize,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                &mut b4444_uav_ptr as *mut *mut c_void as usize,
                0,
                0,
                0,
                0,
            )
        },
        S_OK
    );
    let uav_view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_B4G4R4A4_UNORM,
        view_dimension: 4, // TEXTURE2D
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };
    let uav_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: srv_cpu.ptr + 32,
    };
    unsafe {
        ((*xbox_dev.vtbl).create_unordered_access_view)(
            xbox_this,
            b4444_uav_ptr,
            std::ptr::null_mut(),
            &uav_view,
            uav_cpu,
        );
    }
    assert!(matches!(
        srv_heap_obj.state.entry.slots.read().unwrap()[1],
        CpuDescriptorSlot::Shader(Descriptor::StorageTexture(_))
    ));

    // Verify graphics PSO creation for all three formats.
    let rs_id = host_dyn
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let rs = new_root_signature(Arc::clone(&host_dyn), rs_id, Vec::new(), Vec::new());
    let minimal_spirv: Vec<u8> = [0x0723_0203u32, 0x0001_0600, 0, 1, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    for fmt in [
        DXGI_FORMAT_B4G4R4A4_UNORM,
        DXGI_FORMAT_B8G8R8X8_UNORM,
        DXGI_FORMAT_B8G8R8X8_UNORM_SRGB,
    ] {
        let mut pso_desc: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
        pso_desc.root_signature = rs.as_ptr() as *mut c_void;
        pso_desc.vs = D3D12_SHADER_BYTECODE {
            shader_bytecode: minimal_spirv.as_ptr() as *const c_void,
            byte_length: minimal_spirv.len(),
        };
        pso_desc.ps = D3D12_SHADER_BYTECODE {
            shader_bytecode: minimal_spirv.as_ptr() as *const c_void,
            byte_length: minimal_spirv.len(),
        };
        pso_desc.num_render_targets = 1;
        pso_desc.rtv_formats[0] = fmt;
        pso_desc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pso_desc.sample_desc = DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        };
        let mut pso_out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*xbox_dev.vtbl).create_graphics_pipeline_state)(
                xbox_this,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_out,
            )
        };
        assert_eq!(hr, S_OK, "graphics PSO failed for DXGI_FORMAT {fmt}");
        assert!(!pso_out.is_null());
        release_com(pso_out);
    }

    release_com(b4444_uav_ptr);
    release_com(b4444_ptr);
    release_com(rtv_heap);
    release_com(srv_heap);
}

#[test]
fn xbox_placed_texture_alloc_info_initial_upload_map_unmap_and_barriers() {
    let _milestone_guard = GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    use crate::cmdlist::ID3D12GraphicsCommandList;
    use crate::com::{
        IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12RESOURCE,
        IUnknownVtbl,
    };
    use crate::types::{
        D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_BARRIER,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        D3D12_RESOURCE_BARRIER_UNION, D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_TRANSITION_BARRIER,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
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
    use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
    use gantry_host_api::resource::{
        BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, TextureDesc as GTextureDesc,
        TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuResult,
        GraphicsPipelineId, HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
    };
    use std::sync::Mutex as StdMutex;

    unsafe fn release_com(ptr: *mut c_void) {
        let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
        let release = unsafe { (*vtbl).release };
        unsafe { release(ptr) };
    }

    #[derive(Default)]
    struct TexOps {
        barriers: Vec<Barrier>,
        b2t_copies: Vec<BufferTextureCopy>,
        wait_idle_calls: usize,
    }

    struct TexRecordingHost {
        inner: MockHost,
        ops: StdMutex<TexOps>,
    }

    impl TexRecordingHost {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: MockHost::new(),
                ops: StdMutex::new(TexOps::default()),
            })
        }

        fn ops(&self) -> std::sync::MutexGuard<'_, TexOps> {
            self.ops.lock().unwrap_or_else(|p| p.into_inner())
        }
    }

    impl HostGpu for TexRecordingHost {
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
        fn create_texture(&self, desc: &GTextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<GTextureDesc> {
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
            self.ops().barriers.extend_from_slice(barriers);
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
            self.ops().b2t_copies.push(*copy);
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
            self.inner.submit(desc)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.ops().wait_idle_calls += 1;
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
        fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_reserved_buffer(desc)
        }
        fn create_reserved_texture(&self, desc: &GTextureDesc) -> GpuResult<TextureId> {
            self.inner.create_reserved_texture(desc)
        }
        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            self.inner.create_heap(desc)
        }
        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }
        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
        fn create_placed_texture(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &GTextureDesc,
        ) -> GpuResult<TextureId> {
            self.inner.create_placed_texture(heap, offset, desc)
        }
    }

    let host = TexRecordingHost::new();
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let pc_dev = create_device(Arc::clone(&host_dyn));

    // 1. Allocation info: linear layouts align row pitch to 256 per mip; non-linear stays tight.
    let linear_rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 4,
        height: 2,
        depth_or_array_size: 1,
        mip_levels: 2,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut row_major_rd = linear_rd;
    row_major_rd.layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    assert_eq!(estimate_texture_size(&linear_rd), Some(512 + 256));
    assert_eq!(estimate_texture_size(&row_major_rd), Some(512 + 256));

    let small_160x90 = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0x1000,
        width: 160,
        height: 90,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let (small_size, small_align) =
        resource_alloc_info_for_desc(host_dyn.as_ref(), DeviceOrigin::Xbox, &small_160x90).unwrap();
    assert_eq!(small_align, 0x1000);
    assert_eq!(small_size, 15 * 0x1000); // 160*90*4 = 57600 -> 61440 (<= 64 KiB)

    // 2. Guest-backed Xbox device.
    let guest_zero = vec![0u8; 4096];
    let mut guest_nonzero = vec![0u8; 4096];
    guest_nonzero[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let mut guest_rt = vec![0u8; 4096];
    guest_rt[0..4].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
    let ranges = vec![
        (guest_zero.as_ptr() as usize, guest_zero.len()),
        (guest_nonzero.as_ptr() as usize, guest_nonzero.len()),
        (guest_rt.as_ptr() as usize, guest_rt.len()),
    ];
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        ranges.iter().find_map(|&(base, len)| {
            (addr >= base && addr < base + len).then_some(crate::exports::GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: len,
                region_base: base,
                region_size: len,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        })
    });
    let xbox_dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host_dyn),
        None,
        Some(query),
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let xbox_this = xbox_dev.as_void_ptr();

    // GetResourceAllocationInfo1 matches 256-byte linear pitch sizing.
    let mut alloc_info = D3D12_RESOURCE_ALLOCATION_INFO::default();
    let mut alloc_info1 = D3D12_RESOURCE_ALLOCATION_INFO1::default();
    let ret_ptr = unsafe {
        dev_xbox_get_resource_allocation_info1(
            xbox_this,
            (&mut alloc_info as *mut D3D12_RESOURCE_ALLOCATION_INFO).cast(),
            0,
            1,
            &linear_rd,
            &mut alloc_info1,
        )
    };
    assert_eq!(ret_ptr, std::ptr::addr_of_mut!(alloc_info));
    assert_eq!(alloc_info.alignment, 0x1_0000);
    assert_eq!(alloc_info.size_in_bytes, 0x1_0000);
    assert_eq!(alloc_info1.size_in_bytes, 0x1_0000);

    // Windows-origin default texture Map still returns E_INVALIDARG.
    let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let mut pc_tex: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*pc_dev.vtbl).create_committed_resource)(
                pc_dev.as_void_ptr(),
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &linear_rd,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut pc_tex,
            )
        },
        S_OK
    );
    let pc_res = unsafe { ID3D12Resource::from_raw(pc_tex) }.unwrap();
    let mut mapped_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { ((*pc_res.vtbl).map)(pc_tex, 0, std::ptr::null(), &mut mapped_ptr) },
        E_INVALIDARG
    );
    unsafe { release_com(pc_tex) };

    // Helper calling slot 133 with unused trailing ABI slots zeroed.
    let create_placed_x = |guest_ptr: *const u8,
                           desc: &D3D12_RESOURCE_DESC,
                           layout: D3D12_BARRIER_LAYOUT,
                           out: &mut *mut c_void|
     -> HRESULT {
        unsafe {
            dev_xbox_create_placed_resource_x(
                xbox_this,
                guest_ptr as usize,
                desc as *const D3D12_RESOURCE_DESC as usize,
                layout as usize,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                out as *mut *mut c_void as usize,
                0,
                0,
                0,
                0,
            )
        }
    };

    // MSAA and depth-stencil Xbox placed textures reject Map with E_INVALIDARG.
    let mut msaa_rd = linear_rd;
    msaa_rd.layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    msaa_rd.mip_levels = 1;
    msaa_rd.sample_desc.count = 4;
    let mut msaa_tex: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        create_placed_x(
            guest_zero.as_ptr(),
            &msaa_rd,
            D3D12_BARRIER_LAYOUT_COMMON,
            &mut msaa_tex
        ),
        S_OK
    );
    let msaa_res = unsafe { ID3D12Resource::from_raw(msaa_tex) }.unwrap();
    assert_eq!(
        unsafe { ((*msaa_res.vtbl).map)(msaa_tex, 0, std::ptr::null(), &mut mapped_ptr) },
        E_INVALIDARG
    );
    unsafe { release_com(msaa_tex) };

    let mut ds_rd = linear_rd;
    ds_rd.layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    ds_rd.mip_levels = 1;
    ds_rd.format = DXGI_FORMAT_D32_FLOAT;
    ds_rd.flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    let mut ds_tex: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        create_placed_x(
            guest_zero.as_ptr(),
            &ds_rd,
            D3D12_BARRIER_LAYOUT_COMMON,
            &mut ds_tex
        ),
        S_OK
    );
    let ds_res = unsafe { ID3D12Resource::from_raw(ds_tex) }.unwrap();
    assert_eq!(
        unsafe { ((*ds_res.vtbl).map)(ds_tex, 0, std::ptr::null(), &mut mapped_ptr) },
        E_INVALIDARG
    );
    unsafe { release_com(ds_tex) };

    // Zero-initialized placed texture skips initial upload.
    host.ops().b2t_copies.clear();
    let mut zero_tex: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        create_placed_x(
            guest_zero.as_ptr(),
            &linear_rd,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            &mut zero_tex
        ),
        S_OK
    );
    assert!(host.ops().b2t_copies.is_empty());
    unsafe { release_com(zero_tex) };

    // Render-target placed texture with non-zero bytes skips initial upload.
    let mut rt_rd = linear_rd;
    rt_rd.flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    let mut rt_tex: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        create_placed_x(
            guest_rt.as_ptr(),
            &rt_rd,
            D3D12_BARRIER_LAYOUT_COMMON,
            &mut rt_tex
        ),
        S_OK
    );
    assert!(host.ops().b2t_copies.is_empty());
    unsafe { release_com(rt_tex) };

    // Non-zero placed texture defers its initial upload onto `UploadTracker::first_uploads`
    // and transitions Undefined -> CopyDest -> Common when flushed.
    host.ops().b2t_copies.clear();
    host.ops().barriers.clear();
    let mut live_tex: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        create_placed_x(
            guest_nonzero.as_ptr(),
            &linear_rd,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            &mut live_tex
        ),
        S_OK
    );
    assert!(host.ops().b2t_copies.is_empty());
    xbox_dev
        .state
        .upload_tracker
        .flush_first_uploads(&xbox_dev.state.host);
    assert_eq!(host.ops().b2t_copies.len(), 2);
    assert_eq!(host.ops().barriers[0].before, ResourceState::Undefined);
    assert_eq!(host.ops().barriers[0].after, ResourceState::CopyDest);
    assert_eq!(host.ops().barriers[2].before, ResourceState::CopyDest);
    assert_eq!(host.ops().barriers[2].after, ResourceState::Common);
    assert_eq!(host.ops().wait_idle_calls, 0);

    // Record a ResourceBarrier transition Common -> ShaderResource, then Reset WITHOUT
    // executing: tracked state MUST stay at Common.
    let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*xbox_dev.vtbl).create_command_allocator)(
                xbox_this,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            )
        },
        S_OK
    );
    let mut list_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*xbox_dev.vtbl).create_command_list)(
                xbox_this,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut list_ptr,
            )
        },
        S_OK
    );
    let list = unsafe { ID3D12GraphicsCommandList::from_raw(list_ptr) }.unwrap();
    let barrier = D3D12_RESOURCE_BARRIER {
        ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        flags: 0,
        u: D3D12_RESOURCE_BARRIER_UNION {
            transition: D3D12_RESOURCE_TRANSITION_BARRIER {
                resource: live_tex,
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: D3D12_RESOURCE_STATE_COMMON,
                state_after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            },
        },
    };
    unsafe { ((*list.vtbl).resource_barrier)(list_ptr, 1, &barrier) };

    // Unmap before ExecuteCommandLists MUST still see Common (not unsubmitted ShaderResource).
    host.ops().b2t_copies.clear();
    host.ops().barriers.clear();
    let live_res = unsafe { ID3D12Resource::from_raw(live_tex) }.unwrap();
    assert_eq!(
        unsafe { ((*live_res.vtbl).map)(live_tex, 0, std::ptr::null(), &mut mapped_ptr) },
        S_OK
    );
    assert_eq!(mapped_ptr as usize, guest_nonzero.as_ptr() as usize);
    guest_nonzero[0..4].copy_from_slice(&[0x01, 0x02, 0x03, 0x04]);
    unsafe { ((*live_res.vtbl).unmap)(live_tex, 0, std::ptr::null()) };
    assert!(host.ops().b2t_copies.is_empty());
    xbox_dev
        .state
        .upload_tracker
        .flush_first_uploads(&xbox_dev.state.host);
    assert_eq!(host.ops().b2t_copies.len(), 2);
    assert_eq!(host.ops().barriers[0].before, ResourceState::Common);
    assert_eq!(host.ops().barriers[0].after, ResourceState::CopyDest);
    assert_eq!(host.ops().barriers[2].before, ResourceState::CopyDest);
    assert_eq!(host.ops().barriers[2].after, ResourceState::Common);

    // Close and Reset discards pending barrier transitions completely.
    assert_eq!(unsafe { ((*list.vtbl).close)(list_ptr) }, S_OK);
    assert_eq!(
        unsafe { ((*list.vtbl).reset)(list_ptr, alloc_ptr, std::ptr::null_mut()) },
        S_OK
    );
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    let queue_desc = crate::types::D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    assert_eq!(
        unsafe {
            ((*xbox_dev.vtbl).create_command_queue)(
                xbox_this,
                &queue_desc,
                &crate::com::IID_ID3D12COMMAND_QUEUE,
                &mut queue_ptr,
            )
        },
        S_OK
    );
    let queue = unsafe { crate::queue::ID3D12CommandQueue::from_raw(queue_ptr) }.unwrap();

    // Execute empty reset list: state must STILL be Common.
    assert_eq!(unsafe { ((*list.vtbl).close)(list_ptr) }, S_OK);
    let lists = [list_ptr];
    unsafe { ((*queue.vtbl).execute_command_lists)(queue_ptr, 1, lists.as_ptr()) };
    host.ops().b2t_copies.clear();
    host.ops().barriers.clear();
    assert_eq!(
        unsafe { ((*live_res.vtbl).map)(live_tex, 0, std::ptr::null(), &mut mapped_ptr) },
        S_OK
    );
    unsafe { ((*live_res.vtbl).unmap)(live_tex, 0, std::ptr::null()) };
    assert!(host.ops().barriers.is_empty());
    xbox_dev
        .state
        .upload_tracker
        .flush_first_uploads(&xbox_dev.state.host);
    assert_eq!(host.ops().barriers[0].before, ResourceState::Common);
    assert_eq!(host.ops().barriers[0].after, ResourceState::CopyDest);
    assert_eq!(host.ops().barriers[2].before, ResourceState::CopyDest);
    assert_eq!(host.ops().barriers[2].after, ResourceState::Common);

    // Now record Common -> ShaderResource, Close, and ExecuteCommandLists: subsequent
    // Unmap MUST transition ShaderResource -> CopyDest -> ShaderResource.
    assert_eq!(
        unsafe { ((*list.vtbl).reset)(list_ptr, alloc_ptr, std::ptr::null_mut()) },
        S_OK
    );
    unsafe { ((*list.vtbl).resource_barrier)(list_ptr, 1, &barrier) };
    assert_eq!(unsafe { ((*list.vtbl).close)(list_ptr) }, S_OK);
    unsafe { ((*queue.vtbl).execute_command_lists)(queue_ptr, 1, lists.as_ptr()) };

    host.ops().b2t_copies.clear();
    host.ops().barriers.clear();
    assert_eq!(
        unsafe { ((*live_res.vtbl).map)(live_tex, 0, std::ptr::null(), &mut mapped_ptr) },
        S_OK
    );
    guest_nonzero[0..4].copy_from_slice(&[0x05, 0x06, 0x07, 0x08]);
    unsafe { ((*live_res.vtbl).unmap)(live_tex, 0, std::ptr::null()) };
    assert!(host.ops().b2t_copies.is_empty());
    xbox_dev
        .state
        .upload_tracker
        .flush_first_uploads(&xbox_dev.state.host);
    assert_eq!(host.ops().b2t_copies.len(), 2);
    assert_eq!(host.ops().barriers[0].before, ResourceState::ShaderResource);
    assert_eq!(host.ops().barriers[0].after, ResourceState::CopyDest);
    assert_eq!(host.ops().barriers[2].before, ResourceState::CopyDest);
    assert_eq!(host.ops().barriers[2].after, ResourceState::ShaderResource);
    assert_eq!(host.ops().wait_idle_calls, 0);

    unsafe {
        release_com(queue_ptr);
        release_com(list_ptr);
        release_com(alloc_ptr);
        release_com(live_tex);
    }
    assert_eq!(host.ops().wait_idle_calls, 0);
}

#[test]
fn placed_buffer_page_rounded_import_size_handles_alignment_and_overflow() {
    const ALIGN: u64 = 4096;
    // Exact multiple stays unchanged.
    assert_eq!(
        compute_placed_buffer_import_size(0x10_0000, 8192, Some(ALIGN)),
        Some(8192)
    );
    // Non-multiple widths round up to the enclosing alignment boundary.
    assert_eq!(
        compute_placed_buffer_import_size(0x10_0000, 460_800, Some(ALIGN)),
        Some(462_848)
    );
    assert_eq!(
        compute_placed_buffer_import_size(0x10_0000, 233_280, Some(ALIGN)),
        Some(233_472)
    );
    assert_eq!(
        compute_placed_buffer_import_size(0x10_0000, 16, Some(ALIGN)),
        Some(4096)
    );
    // Missing/zero alignment, zero base, zero size, or unaligned base return None.
    assert_eq!(compute_placed_buffer_import_size(0x10_0000, 16, None), None);
    assert_eq!(
        compute_placed_buffer_import_size(0x10_0000, 16, Some(0)),
        None
    );
    assert_eq!(compute_placed_buffer_import_size(0, 16, Some(ALIGN)), None);
    assert_eq!(
        compute_placed_buffer_import_size(0x10_0000, 0, Some(ALIGN)),
        None
    );
    assert_eq!(
        compute_placed_buffer_import_size(0x10_0010, 16, Some(ALIGN)),
        None
    );
    // Overflow in `next_multiple_of` or `resource_location + import_size` returns None.
    assert_eq!(
        compute_placed_buffer_import_size(0x10_0000, u64::MAX - 10, Some(ALIGN)),
        None
    );
    assert_eq!(
        compute_placed_buffer_import_size(u64::MAX & !(ALIGN - 1), 16, Some(ALIGN)),
        None
    );
}

#[test]
fn xbox_create_placed_resource_x_imports_non_aligned_width_zero_copy_and_falls_back() {
    use crate::com::IID_ID3D12RESOURCE;
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use crate::resource::UploadFlushOutcome;
    use std::alloc::{Layout, alloc_zeroed, dealloc};

    const ALIGN: usize = 4096;
    const LARGE_WIDTH: usize = 460_800;
    const LARGE_ROUNDED: usize = 462_848;
    const SMALL_WIDTH: usize = 16;
    const PAGE_READWRITE: u32 = 0x04;

    struct EventPin {
        events: Arc<Mutex<Vec<&'static str>>>,
    }
    impl GuestMemoryPin for EventPin {}
    impl Drop for EventPin {
        fn drop(&mut self) {
            self.events.lock().unwrap().push("pin_dropped");
        }
    }

    struct RecordingPinner {
        allow: Arc<std::sync::atomic::AtomicBool>,
        pin_calls: Arc<Mutex<Vec<(usize, usize)>>>,
        events: Arc<Mutex<Vec<&'static str>>>,
    }
    impl GuestMemoryPinner for RecordingPinner {
        fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pin_calls.lock().unwrap().push((addr, size));
            self.allow.load(Ordering::Acquire).then(|| {
                Box::new(EventPin {
                    events: Arc::clone(&self.events),
                }) as Box<dyn GuestMemoryPin>
            })
        }
    }

    struct PlacedImportTestHost {
        inner: MockHost,
        align: u64,
        import_calls: Arc<Mutex<Vec<(u64, usize)>>>,
        create_calls: Arc<Mutex<Vec<u64>>>,
        written_descriptors: Arc<Mutex<Vec<(u32, Descriptor)>>>,
        events: Arc<Mutex<Vec<&'static str>>>,
    }
    impl HostGpu for PlacedImportTestHost {
        forward_hostgpu_rest!();
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.create_calls.lock().unwrap().push(desc.size);
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.events.lock().unwrap().push("destroy_buffer");
            self.inner.destroy_buffer(buffer);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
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
            start: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            let mut written = self.written_descriptors.lock().unwrap();
            for (i, d) in descriptors.iter().enumerate() {
                written.push((start + i as u32, d.clone()));
            }
            self.inner.write_descriptors(heap, start, descriptors)
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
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
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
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
        fn host_memory_import_alignment(&self) -> Option<u64> {
            Some(self.align)
        }
        unsafe fn import_host_buffer(
            &self,
            desc: &BufferDesc,
            host_ptr: usize,
        ) -> GpuResult<BufferId> {
            self.import_calls
                .lock()
                .unwrap()
                .push((desc.size, host_ptr));
            // MockHost does not override `import_host_buffer`; allocate a mock buffer handle
            // directly on `self.inner` without touching `self.create_calls`.
            self.inner.create_buffer(desc)
        }
    }

    let layout = Layout::from_size_align(LARGE_ROUNDED + ALIGN, ALIGN).unwrap();
    // SAFETY: non-zero page-aligned layout; freed at the end of this test after all COM
    // resources have been released.
    let backing = unsafe { alloc_zeroed(layout) };
    assert!(!backing.is_null());
    let base_addr = backing as usize;
    let committed_len = Arc::new(std::sync::atomic::AtomicUsize::new(LARGE_ROUNDED));
    let query_len = Arc::clone(&committed_len);
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        let len = query_len.load(Ordering::Acquire);
        (addr >= base_addr && addr < base_addr + len).then_some(GuestVirtualAllocation {
            allocation_base: base_addr,
            allocation_size: len,
            region_base: base_addr,
            region_size: len,
            committed: true,
            protection: PAGE_READWRITE,
            is_physical: false,
        })
    });

    let allow_pin = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let pin_calls = Arc::new(Mutex::new(Vec::new()));
    let import_calls = Arc::new(Mutex::new(Vec::new()));
    let create_calls = Arc::new(Mutex::new(Vec::new()));
    let written_descriptors = Arc::new(Mutex::new(Vec::new()));
    let events = Arc::new(Mutex::new(Vec::new()));

    let host = Arc::new(PlacedImportTestHost {
        inner: MockHost::new(),
        align: ALIGN as u64,
        import_calls: Arc::clone(&import_calls),
        create_calls: Arc::clone(&create_calls),
        written_descriptors: Arc::clone(&written_descriptors),
        events: Arc::clone(&events),
    });
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(RecordingPinner {
        allow: Arc::clone(&allow_pin),
        pin_calls: Arc::clone(&pin_calls),
        events: Arc::clone(&events),
    });
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        None,
        Some(query),
        None,
        Some(pinner),
        None,
        DeviceOrigin::Xbox,
    );
    let dev_ptr = dev.as_void_ptr();
    let make_buf_desc = |width: u64| D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let create_placed = |addr: u64, width: u64| -> *mut c_void {
        let desc = make_buf_desc(width);
        let mut out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            dev_xbox_create_placed_resource_x(
                dev_ptr,
                addr as usize,
                &desc as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                &mut out as *mut *mut c_void as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        out
    };
    let release_com = |ptr: *mut c_void| unsafe {
        let vtbl = *(ptr as *const *const IUnknownVtbl);
        ((*vtbl).release)(ptr);
    };

    // 1. Page-aligned 460_800 B buffer aliases the shared UmaAutoImporter slab (rounded size
    //    462_848 B) while preserving logical GetDesc().Width, GPU VA, and zero-copy Map.
    let large_ptr = create_placed(base_addr as u64, LARGE_WIDTH as u64);
    assert_eq!(
        *import_calls.lock().unwrap(),
        vec![(LARGE_ROUNDED as u64, base_addr)]
    );
    assert_eq!(*pin_calls.lock().unwrap(), vec![(base_addr, LARGE_ROUNDED)]);
    assert!(create_calls.lock().unwrap().is_empty());
    let large_res = unsafe { ID3D12Resource::from_raw(large_ptr) }.unwrap();
    assert_eq!(large_res.state.inner.desc.width, LARGE_WIDTH as u64);
    assert_eq!(large_res.state.inner.gpu_address, base_addr as u64);
    assert_eq!(large_res.state.inner.host_buffer_offset(), 0);
    assert_eq!(
        large_res.state.inner.flush_upload_detailed().unwrap(),
        UploadFlushOutcome::default()
    );
    let (slab_id, offset, remaining) = dev
        .state
        .buffer_addrs
        .resolve_covering(base_addr as u64, LARGE_WIDTH as u64)
        .expect("registered slab span");
    assert_eq!(offset, 0);
    assert_eq!(remaining, LARGE_ROUNDED as u64);
    let mut mapped: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { ((*large_res.vtbl).map)(large_ptr, 0, std::ptr::null(), &mut mapped) },
        S_OK
    );
    assert_eq!(mapped as usize, base_addr);
    unsafe { ((*large_res.vtbl).unmap)(large_ptr, 0, std::ptr::null()) };
    // Dropping an aliased resource does NOT destroy the shared slab.
    release_com(large_ptr);
    assert!(events.lock().unwrap().is_empty());

    // 2. Page-aligned 16 B buffer AND sub-page-aligned 208 B buffer at base + 0x980 reuse the
    //    same shared slab without issuing another import_host_buffer.
    let small_ptr = create_placed(base_addr as u64, SMALL_WIDTH as u64);
    let unaligned_ptr = create_placed(base_addr as u64 + 0x980, 208);
    assert_eq!(import_calls.lock().unwrap().len(), 1);
    assert!(create_calls.lock().unwrap().is_empty());
    let small_res = unsafe { ID3D12Resource::from_raw(small_ptr) }.unwrap();
    let unaligned_res = unsafe { ID3D12Resource::from_raw(unaligned_ptr) }.unwrap();
    assert_eq!(small_res.state.inner.desc.width, SMALL_WIDTH as u64);
    assert_eq!(small_res.state.inner.host_buffer_offset(), 0);
    assert_eq!(unaligned_res.state.inner.desc.width, 208);
    assert_eq!(
        unaligned_res.state.inner.gpu_address,
        base_addr as u64 + 0x980
    );
    assert_eq!(unaligned_res.state.inner.host_buffer_offset(), 0x980);
    assert_eq!(
        unaligned_res.state.inner.flush_upload_detailed().unwrap(),
        UploadFlushOutcome::default()
    );
    let (alias_id, alias_off, alias_rem) = dev
        .state
        .buffer_addrs
        .resolve_covering(base_addr as u64 + 0x980, 208)
        .expect("aliased covering offset");
    assert_eq!(alias_id, slab_id);
    assert_eq!(alias_off, 0x980);
    assert!(alias_rem >= 208);
    let mut mapped_unaligned: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*unaligned_res.vtbl).map)(unaligned_ptr, 0, std::ptr::null(), &mut mapped_unaligned)
        },
        S_OK
    );
    assert_eq!(mapped_unaligned as usize, base_addr + 0x980);
    unsafe { ((*unaligned_res.vtbl).unmap)(unaligned_ptr, 0, std::ptr::null()) };

    // SRV and UAV created from the aliased resource carry `slab_bda + 0x980`.
    let mut heap_desc = crate::types::D3D12_DESCRIPTOR_HEAP_DESC {
        ty: crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 4,
        flags: crate::types::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let mut heap_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_descriptor_heap)(
                dev_ptr,
                &mut heap_desc as *const _ as *const _,
                &crate::com::IID_ID3D12DESCRIPTOR_HEAP,
                &mut heap_ptr,
            )
        },
        S_OK
    );
    let heap = unsafe { crate::heap::ID3D12DescriptorHeap::from_raw(heap_ptr) }.unwrap();
    let cpu_start = heap.state.entry.cpu_base();
    let stride = unsafe {
        ((*dev.vtbl).get_descriptor_handle_increment_size)(
            dev_ptr,
            crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        )
    } as usize;
    let srv_desc = crate::types::D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: crate::types::D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 0,
        num_elements_or_mips: 52,
        structure_byte_stride: 4,
    };
    let uav_desc = crate::types::D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: crate::types::D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 0,
        num_elements_or_plane: 52,
        structure_byte_stride: 4,
    };
    written_descriptors.lock().unwrap().clear();
    unsafe {
        ((*dev.vtbl).create_shader_resource_view)(
            dev_ptr,
            unaligned_ptr,
            &srv_desc,
            crate::types::D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_start },
        );
        ((*dev.vtbl).create_unordered_access_view)(
            dev_ptr,
            unaligned_ptr,
            std::ptr::null_mut(),
            &uav_desc,
            crate::types::D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu_start + stride,
            },
        );
    }
    let slab_bda = host.buffer_address(slab_id).expect("slab bda");
    let captured = written_descriptors.lock().unwrap().clone();
    let written_srv = captured
        .iter()
        .find(|(slot, _)| *slot == 0)
        .map(|(_, d)| d.clone())
        .expect("srv");
    let written_uav = captured
        .iter()
        .find(|(slot, _)| *slot == 1)
        .map(|(_, d)| d.clone())
        .expect("uav");
    match written_srv {
        Descriptor::Buffer(bv) => assert_eq!(bv.address, slab_bda + 0x980),
        other => panic!("expected buffer SRV, got {other:?}"),
    }
    match written_uav {
        Descriptor::Buffer(bv) => assert_eq!(bv.address, slab_bda + 0x980),
        other => panic!("expected buffer UAV, got {other:?}"),
    }
    release_com(heap_ptr);
    release_com(small_ptr);
    release_com(unaligned_ptr);
    // Shared slab stays alive until `dev` (and its `uma_importer`) drop.
    assert!(events.lock().unwrap().is_empty());
    drop(dev);
    assert_eq!(
        *events.lock().unwrap(),
        vec!["destroy_buffer", "pin_dropped"]
    );

    // Helper to build a fresh Xbox test device backed by `backing`.
    let make_xbox_dev = || {
        let q_len = Arc::clone(&committed_len);
        let q: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
            let len = q_len.load(Ordering::Acquire);
            (addr >= base_addr && addr < base_addr + len).then_some(GuestVirtualAllocation {
                allocation_base: base_addr,
                allocation_size: len,
                region_base: base_addr,
                region_size: len,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        });
        let p: Arc<dyn GuestMemoryPinner> = Arc::new(RecordingPinner {
            allow: Arc::clone(&allow_pin),
            pin_calls: Arc::clone(&pin_calls),
            events: Arc::clone(&events),
        });
        create_device_with_callbacks_and_origin(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            None,
            Some(q),
            None,
            Some(p),
            None,
            DeviceOrigin::Xbox,
        )
    };
    let create_placed_on = |dev_p: *mut c_void, addr: u64, width: u64| -> *mut c_void {
        let desc = make_buf_desc(width);
        let mut out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            dev_xbox_create_placed_resource_x(
                dev_p,
                addr as usize,
                &desc as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                &mut out as *mut *mut c_void as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        out
    };

    // 3. When pin_readable rejects the range, fall back cleanly to GuestVaSync.
    let dev_pin = make_xbox_dev();
    import_calls.lock().unwrap().clear();
    pin_calls.lock().unwrap().clear();
    create_calls.lock().unwrap().clear();
    allow_pin.store(false, Ordering::Release);
    let pin_fail_ptr =
        create_placed_on(dev_pin.as_void_ptr(), base_addr as u64, LARGE_WIDTH as u64);
    assert!(import_calls.lock().unwrap().is_empty());
    assert_eq!(*create_calls.lock().unwrap(), vec![LARGE_WIDTH as u64]);
    let pin_fail_res = unsafe { ID3D12Resource::from_raw(pin_fail_ptr) }.unwrap();
    assert_eq!(
        pin_fail_res.state.inner.flush_upload_detailed().unwrap(),
        UploadFlushOutcome {
            buffers: 0,
            shadow_bytes: 0,
            guest_va_sync_bytes: 0,
            skipped_clean: 1,
        }
    );
    release_com(pin_fail_ptr);
    drop(dev_pin);

    // 4. When only the logical width is committed (rounded tail uncommitted), skip pinning and
    //    fall back cleanly to GuestVaSync.
    let dev_tail = make_xbox_dev();
    import_calls.lock().unwrap().clear();
    pin_calls.lock().unwrap().clear();
    create_calls.lock().unwrap().clear();
    allow_pin.store(true, Ordering::Release);
    committed_len.store(SMALL_WIDTH, Ordering::Release);
    let tail_uncommitted_ptr =
        create_placed_on(dev_tail.as_void_ptr(), base_addr as u64, SMALL_WIDTH as u64);
    assert!(import_calls.lock().unwrap().is_empty());
    assert!(pin_calls.lock().unwrap().is_empty());
    assert_eq!(*create_calls.lock().unwrap(), vec![SMALL_WIDTH as u64]);
    release_com(tail_uncommitted_ptr);
    drop(dev_tail);

    // 5. Placed buffer at base + adjacent raw-VA UmaAutoImporter bind share the same slab with
    //    zero import_overlap.
    committed_len.store(LARGE_ROUNDED, Ordering::Release);
    let dev_share = make_xbox_dev();
    import_calls.lock().unwrap().clear();
    pin_calls.lock().unwrap().clear();
    create_calls.lock().unwrap().clear();
    let share_res = create_placed_on(
        dev_share.as_void_ptr(),
        base_addr as u64,
        SMALL_WIDTH as u64,
    );
    assert_eq!(
        *import_calls.lock().unwrap(),
        vec![(LARGE_ROUNDED as u64, base_addr)]
    );
    assert!(
        dev_share
            .state
            .uma_importer
            .resolve_or_auto_import_buffer(base_addr as u64 + 16, 128)
            .is_ok()
    );
    assert_eq!(import_calls.lock().unwrap().len(), 1);
    release_com(share_res);
    drop(dev_share);

    // 6. Standalone reservation at [base, base + ALIGN) (simulating an oversized standalone
    //    placed import) clamps subsequent adjacent UmaAutoImporter SRV/CBV binds in the same
    //    OS allocation so they succeed with zero import_overlap.
    let dev_clamp = make_xbox_dev();
    import_calls.lock().unwrap().clear();
    pin_calls.lock().unwrap().clear();
    create_calls.lock().unwrap().clear();
    let _standalone_guard = dev_clamp
        .state
        .active_host_imports
        .try_reserve(base_addr, ALIGN)
        .expect("standalone guard");
    let (cbv_bda, cbv_rem) = dev_clamp
        .state
        .uma_importer
        .resolve_or_auto_import_host_address((base_addr + ALIGN + 64) as u64, 256)
        .expect("clamped CBV bind succeeds without import_overlap");
    assert!(cbv_bda != 0);
    assert_eq!(cbv_rem, (LARGE_ROUNDED - ALIGN - 64) as u64);
    assert_eq!(
        *import_calls.lock().unwrap(),
        vec![((LARGE_ROUNDED - ALIGN) as u64, base_addr + ALIGN)]
    );
    // Dropping the standalone guard allows another non-overlapping import on [base, base + ALIGN).
    drop(_standalone_guard);
    drop(dev_clamp);

    // 7. Pre-existing UmaAutoImporter slab + subsequent CreatePlacedResourceX aliases the
    //    existing slab with zero extra import_host_buffer and zero GuestVaSync fallback.
    let dev2 = make_xbox_dev();
    import_calls.lock().unwrap().clear();
    pin_calls.lock().unwrap().clear();
    create_calls.lock().unwrap().clear();
    assert!(
        dev2.state
            .uma_importer
            .resolve_or_auto_import_buffer(base_addr as u64 + 128, 64)
            .is_ok()
    );
    let uma_import_count = import_calls.lock().unwrap().len();
    assert_eq!(uma_import_count, 1);
    let aliased_ptr = create_placed_on(dev2.as_void_ptr(), base_addr as u64, SMALL_WIDTH as u64);
    assert_eq!(import_calls.lock().unwrap().len(), uma_import_count);
    assert!(create_calls.lock().unwrap().is_empty());
    let aliased_res = unsafe { ID3D12Resource::from_raw(aliased_ptr) }.unwrap();
    assert_eq!(
        aliased_res.state.inner.flush_upload_detailed().unwrap(),
        UploadFlushOutcome::default()
    );
    release_com(aliased_ptr);
    drop(dev2);
    // SAFETY: all COM objects and host imports referencing `backing` have been dropped.
    unsafe { dealloc(backing, layout) };
}

#[test]
fn parse_pipeline_state_stream_records_reject_reasons() {
    let append_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
    let align_stream = |buf: &mut Vec<u8>, align: usize| {
        while !buf.len().is_multiple_of(align) {
            buf.push(0);
        }
    };

    // Unknown subobject 23.
    let mut unk23 = Vec::new();
    append_u32(&mut unk23, 23);
    align_stream(&mut unk23, 8);
    let mut t = CreatePipelineStateTrace::default();
    assert_eq!(
        unsafe {
            parse_pipeline_state_stream(unk23.as_ptr(), unk23.len(), DeviceOrigin::Windows, &mut t)
        }
        .err(),
        Some(E_INVALIDARG)
    );
    assert_eq!(t.reject_reason, Some("unknown_subobject"));
    assert_eq!(t.reject_subobj, Some(23));

    // DEPTH_STENCIL1 with depth_bounds_test_enable != 0 now parses and defers host/DSV gating
    // to `create_pipeline_state_inner`.
    let mut ds1 = D3D12_DEPTH_STENCIL_DESC1::default();
    ds1.depth_bounds_test_enable = 1;
    let mut bounds_stream = Vec::new();
    append_u32(
        &mut bounds_stream,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
    );
    align_stream(&mut bounds_stream, 4);
    let ds1_bytes = unsafe {
        std::slice::from_raw_parts(
            (&ds1 as *const D3D12_DEPTH_STENCIL_DESC1).cast::<u8>(),
            size_of::<D3D12_DEPTH_STENCIL_DESC1>(),
        )
    };
    bounds_stream.extend_from_slice(ds1_bytes);
    align_stream(&mut bounds_stream, STREAM_ALIGN);
    let mut t = CreatePipelineStateTrace::default();
    let parsed = unsafe {
        parse_pipeline_state_stream(
            bounds_stream.as_ptr(),
            bounds_stream.len(),
            DeviceOrigin::Windows,
            &mut t,
        )
    }
    .expect("parses DS1 prefix and defers depth-bounds gate");
    assert!(!parsed.saw_unsupported);
    assert!(parsed.depth_bounds_test);
    assert!(t.ds1_bounds);
    assert_eq!(t.reject_reason, None);
    assert_eq!(t.reject_subobj, None);

    // Unsupported IB_STRIP_CUT_VALUE.
    let mut ib_stream = Vec::new();
    append_u32(
        &mut ib_stream,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
    );
    align_stream(&mut ib_stream, 4);
    append_u32(&mut ib_stream, 2);
    align_stream(&mut ib_stream, STREAM_ALIGN);
    let mut t = CreatePipelineStateTrace::default();
    let parsed = unsafe {
        parse_pipeline_state_stream(
            ib_stream.as_ptr(),
            ib_stream.len(),
            DeviceOrigin::Windows,
            &mut t,
        )
    }
    .expect("parses with saw_unsupported");
    assert!(parsed.saw_unsupported);
    assert_eq!(t.ib_cut, 2);
    assert_eq!(t.reject_reason, Some("unsupported_ib_strip_cut"));
    assert_eq!(
        t.reject_subobj,
        Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE)
    );

    // Duplicate subobject.
    let mut dup_stream = Vec::new();
    append_u32(
        &mut dup_stream,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK,
    );
    append_u32(&mut dup_stream, 1);
    append_u32(
        &mut dup_stream,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK,
    );
    append_u32(&mut dup_stream, 1);
    let mut t = CreatePipelineStateTrace::default();
    assert_eq!(
        unsafe {
            parse_pipeline_state_stream(
                dup_stream.as_ptr(),
                dup_stream.len(),
                DeviceOrigin::Windows,
                &mut t,
            )
        }
        .err(),
        Some(E_INVALIDARG)
    );
    assert_eq!(t.reject_reason, Some("duplicate_subobject"));
    assert_eq!(
        t.reject_subobj,
        Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK)
    );

    // Patch topology and render target count tracking.
    let mut patch_rt_stream = Vec::new();
    append_u32(
        &mut patch_rt_stream,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
    );
    let rt = D3D12_RT_FORMAT_ARRAY {
        rt_formats: [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
        num_render_targets: 2,
    };
    let rt_bytes = unsafe {
        std::slice::from_raw_parts(
            (&rt as *const D3D12_RT_FORMAT_ARRAY).cast::<u8>(),
            size_of::<D3D12_RT_FORMAT_ARRAY>(),
        )
    };
    patch_rt_stream.extend_from_slice(rt_bytes);
    align_stream(&mut patch_rt_stream, STREAM_ALIGN);
    append_u32(
        &mut patch_rt_stream,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
    );
    append_u32(&mut patch_rt_stream, D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH);
    let mut t = CreatePipelineStateTrace::default();
    let parsed = unsafe {
        parse_pipeline_state_stream(
            patch_rt_stream.as_ptr(),
            patch_rt_stream.len(),
            DeviceOrigin::Windows,
            &mut t,
        )
    }
    .expect("parses with saw_unsupported");
    assert!(parsed.saw_unsupported);
    assert_eq!(t.rts_count, 2);
    assert_eq!(t.reject_reason, Some("unsupported_patch_topology"));
    assert_eq!(
        t.reject_subobj,
        Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY)
    );
    assert_eq!(t.rejected_topo, Some(D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH));

    // Console primitive topology types (0, 19, 32): accepted on Xbox, rejected on Windows.
    for topo in [
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_RECTANGLE,
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_QUAD,
    ] {
        let mut stream = Vec::new();
        append_u32(
            &mut stream,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
        );
        append_u32(&mut stream, topo);
        let mut tx = CreatePipelineStateTrace::default();
        let parsed = unsafe {
            parse_pipeline_state_stream(stream.as_ptr(), stream.len(), DeviceOrigin::Xbox, &mut tx)
        }
        .expect("Xbox must accept console primitive topology type");
        assert!(!parsed.saw_unsupported);
        assert_eq!(parsed.primitive_topology, Some(topo));
        assert_eq!(
            d3d12_topology_type_to_gantry(topo),
            gantry_host_api::pipeline::PrimitiveTopology::TriangleList
        );
        assert_eq!(tx.rejected_topo, None);

        let mut tw = CreatePipelineStateTrace::default();
        assert_eq!(
            unsafe {
                parse_pipeline_state_stream(
                    stream.as_ptr(),
                    stream.len(),
                    DeviceOrigin::Windows,
                    &mut tw,
                )
            }
            .err(),
            Some(E_INVALIDARG),
            "Windows must reject console topology {topo}"
        );
        assert_eq!(tw.reject_reason, Some("invalid_desc"));
        assert_eq!(
            tw.reject_subobj,
            Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY)
        );
        assert_eq!(tw.rejected_topo, Some(topo));
    }

    // Unknown topology values remain rejected on both Xbox and Windows with rejected_topo set.
    for bad_topo in [5u32, 18, 33, 999] {
        let mut stream = Vec::new();
        append_u32(
            &mut stream,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
        );
        append_u32(&mut stream, bad_topo);
        for origin in [DeviceOrigin::Xbox, DeviceOrigin::Windows] {
            let mut t = CreatePipelineStateTrace::default();
            assert_eq!(
                unsafe {
                    parse_pipeline_state_stream(stream.as_ptr(), stream.len(), origin, &mut t)
                }
                .err(),
                Some(E_INVALIDARG)
            );
            assert_eq!(t.reject_reason, Some("invalid_desc"));
            assert_eq!(
                t.reject_subobj,
                Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY)
            );
            assert_eq!(t.rejected_topo, Some(bad_topo));
        }
    }

    // If an earlier unsupported subobject already set reject_reason, later PATCH does not overwrite rejected_topo.
    let mut earlier_then_patch = ib_stream.clone();
    append_u32(
        &mut earlier_then_patch,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
    );
    append_u32(&mut earlier_then_patch, D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH);
    let mut t = CreatePipelineStateTrace::default();
    let parsed = unsafe {
        parse_pipeline_state_stream(
            earlier_then_patch.as_ptr(),
            earlier_then_patch.len(),
            DeviceOrigin::Xbox,
            &mut t,
        )
    }
    .expect("parses with saw_unsupported");
    assert!(parsed.saw_unsupported);
    assert_eq!(t.reject_reason, Some("unsupported_ib_strip_cut"));
    assert_eq!(t.rejected_topo, None);

    // Non-empty AS sets saw_as without setting saw_unsupported or note_first_unsupported,
    // so a following real unsupported subobject (e.g. GS) keeps its own reject reason.
    let dummy_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: 0x1000usize as *const c_void,
        byte_length: 16,
    };
    let mut as_only = Vec::new();
    append_u32(
        &mut as_only,
        crate::types::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
    );
    align_stream(&mut as_only, 8);
    let bc_bytes = unsafe {
        std::slice::from_raw_parts(
            (&dummy_bc as *const D3D12_SHADER_BYTECODE).cast::<u8>(),
            size_of::<D3D12_SHADER_BYTECODE>(),
        )
    };
    as_only.extend_from_slice(bc_bytes);
    align_stream(&mut as_only, STREAM_ALIGN);
    let mut t_as = CreatePipelineStateTrace::default();
    let parsed_as = unsafe {
        parse_pipeline_state_stream(
            as_only.as_ptr(),
            as_only.len(),
            DeviceOrigin::Xbox,
            &mut t_as,
        )
    }
    .expect("bare AS parses cleanly");
    assert!(parsed_as.saw_as);
    assert!(!parsed_as.saw_unsupported);
    assert_eq!(t_as.reject_reason, None);
    assert_eq!(t_as.reject_subobj, None);

    let mut as_then_gs = as_only.clone();
    append_u32(
        &mut as_then_gs,
        crate::types::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
    );
    align_stream(&mut as_then_gs, 8);
    as_then_gs.extend_from_slice(bc_bytes);
    align_stream(&mut as_then_gs, STREAM_ALIGN);
    let mut t_as_gs = CreatePipelineStateTrace::default();
    let parsed_as_gs = unsafe {
        parse_pipeline_state_stream(
            as_then_gs.as_ptr(),
            as_then_gs.len(),
            DeviceOrigin::Xbox,
            &mut t_as_gs,
        )
    }
    .expect("AS + GS parses with saw_unsupported");
    assert!(parsed_as_gs.saw_as);
    assert!(parsed_as_gs.saw_unsupported);
    assert_eq!(t_as_gs.reject_reason, Some("unsupported_shader_stage"));
    assert_eq!(
        t_as_gs.reject_subobj,
        Some(crate::types::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS)
    );
}

struct MirrorTestHost {
    inner: MockHost,
    writes: Mutex<Vec<(DescriptorHeapId, u32, Vec<Descriptor>)>>,
    copies: Mutex<Vec<Vec<DescriptorCopy>>>,
    flushes: Mutex<Vec<DescriptorRange>>,
}

impl MirrorTestHost {
    fn new() -> Self {
        Self {
            inner: MockHost::new(),
            writes: Mutex::new(Vec::new()),
            copies: Mutex::new(Vec::new()),
            flushes: Mutex::new(Vec::new()),
        }
    }

    fn last_write(&self, heap: DescriptorHeapId, slot: u32) -> Option<Descriptor> {
        let writes = self.writes.lock().unwrap();
        for (h, first, descs) in writes.iter().rev() {
            if *h == heap {
                let end = first.saturating_add(descs.len() as u32);
                if slot >= *first && slot < end {
                    return Some(descs[(slot - *first) as usize]);
                }
            }
        }
        None
    }

    fn write_count(&self, heap: DescriptorHeapId, slot: u32) -> usize {
        let writes = self.writes.lock().unwrap();
        writes
            .iter()
            .filter(|(h, first, descs)| {
                *h == heap && slot >= *first && slot < first.saturating_add(descs.len() as u32)
            })
            .count()
    }

    fn copy_count(&self) -> usize {
        self.copies.lock().unwrap().len()
    }
}

impl HostGpu for MirrorTestHost {
    forward_hostgpu_rest!();

    fn features(&self) -> &Features {
        self.inner.features()
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        self.inner.destroy_buffer(buffer);
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture);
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
        self.inner.write_descriptors(heap, first, descriptors)?;
        self.writes
            .lock()
            .unwrap()
            .push((heap, first, descriptors.to_vec()));
        Ok(())
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)?;
        self.copies.lock().unwrap().push(copies.to_vec());
        Ok(())
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.flushes.lock().unwrap().push(range);
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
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
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissor)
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
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct AlignedDescSlot([u64; 4]);

struct StaticPin;
impl crate::exports::GuestMemoryPin for StaticPin {}

struct RangePinner {
    base: usize,
    len: usize,
    writable: bool,
}
impl GuestMemoryPinner for RangePinner {
    fn pin_readable(
        &self,
        addr: usize,
        size: usize,
    ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
        let end = addr.checked_add(size)?;
        let my_end = self.base.checked_add(self.len)?;
        (addr >= self.base && end <= my_end)
            .then(|| Box::new(StaticPin) as Box<dyn crate::exports::GuestMemoryPin>)
    }
    fn pin_writable(
        &self,
        addr: usize,
        size: usize,
    ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
        if !self.writable {
            return None;
        }
        self.pin_readable(addr, size)
    }
}

fn make_placed_heap(
    dev: &ComPtr<ID3D12Device>,
    ty: u32,
    num_descriptors: u32,
    flags: u32,
    backing_addr: usize,
) -> ComPtr<crate::heap::ID3D12DescriptorHeap> {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty,
        num_descriptors,
        flags,
        node_mask: 0,
    };
    let mut out: *mut c_void = std::ptr::null_mut();
    let mut desc_out = None;
    let mut riid_out = None;
    let (hr, _) = create_descriptor_heap_inner_with_probe(
        dev.as_void_ptr(),
        &desc,
        std::ptr::null(),
        &mut out,
        &mut desc_out,
        &mut riid_out,
        |_| {
            Some(DescriptorPlacementExtension {
                address: backing_addr as u64,
                size: u64::from(num_descriptors) * DESCRIPTOR_HANDLE_INCREMENT as u64,
            })
        },
        |_, _| true,
    );
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    unsafe { ComPtr::from_raw_owned(out.cast::<crate::heap::ID3D12DescriptorHeap>()) }
}

fn make_owned_heap(
    dev: &ComPtr<ID3D12Device>,
    ty: u32,
    num_descriptors: u32,
    flags: u32,
) -> ComPtr<crate::heap::ID3D12DescriptorHeap> {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty,
        num_descriptors,
        flags,
        node_mask: 0,
    };
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr =
        unsafe { dev_create_descriptor_heap(dev.as_void_ptr(), &desc, std::ptr::null(), &mut out) };
    assert_eq!(hr, S_OK);
    unsafe { ComPtr::from_raw_owned(out.cast::<crate::heap::ID3D12DescriptorHeap>()) }
}

fn write_test_cbv(dev: &ComPtr<ID3D12Device>, host_addr: u64, size: u32, dest_ptr: usize) {
    let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: host_addr,
        size_in_bytes: size,
    };
    unsafe {
        dev_create_constant_buffer_view(
            dev.as_void_ptr(),
            &desc,
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dest_ptr },
        );
    }
}

#[test]
fn xbox_vs_windows_copy_descriptors_shader_visible_source() {
    for origin in [DeviceOrigin::Windows, DeviceOrigin::Xbox] {
        let host = Arc::new(MirrorTestHost::new());
        let dev = create_device_with_callbacks_and_origin(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            None,
            None,
            None,
            None,
            None,
            origin,
        );
        let sv_src = make_owned_heap(
            &dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            8,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        );
        let sv_dst = make_owned_heap(
            &dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            8,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        );
        let buf_id = host
            .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT))
            .unwrap();
        let buf_addr = host.buffer_address(buf_id).unwrap();
        dev.state.buffer_addrs.insert(buf_addr, 256, buf_id);
        write_test_cbv(&dev, buf_addr, 256, sv_src.state.entry.cpu_base());

        // Cross-heap SHADER_VISIBLE -> SHADER_VISIBLE CopyDescriptorsSimple.
        unsafe {
            dev_copy_descriptors_simple(
                dev.as_void_ptr(),
                1,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: sv_dst.state.entry.cpu_base(),
                },
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: sv_src.state.entry.cpu_base(),
                },
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        // Same-heap CopyDescriptors from slot 0 to slot 3.
        let dst_handles = [D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: sv_src.state.entry.cpu_base() + 3 * DESCRIPTOR_HANDLE_INCREMENT,
        }];
        let src_handles = [D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: sv_src.state.entry.cpu_base(),
        }];
        let sizes = [1u32];
        unsafe {
            dev_copy_descriptors(
                dev.as_void_ptr(),
                1,
                dst_handles.as_ptr().cast(),
                sizes.as_ptr(),
                1,
                src_handles.as_ptr().cast(),
                sizes.as_ptr(),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        let expected_slot = if origin == DeviceOrigin::Xbox {
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::structured(
                buf_addr, 256, 16,
            )))
        } else {
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(buf_addr, 256)))
        };
        if origin == DeviceOrigin::Windows {
            assert_eq!(host.copy_count(), 0);
            assert_eq!(
                sv_dst.state.entry.slots.read().unwrap()[0],
                CpuDescriptorSlot::Empty
            );
            assert_eq!(
                sv_src.state.entry.slots.read().unwrap()[3],
                CpuDescriptorSlot::Empty
            );
        } else {
            assert_eq!(host.copy_count(), 2);
            assert_eq!(sv_dst.state.entry.slots.read().unwrap()[0], expected_slot);
            assert_eq!(sv_src.state.entry.slots.read().unwrap()[3], expected_slot);
            let src_tok = unsafe { *(sv_src.state.entry.cpu_base() as *const [u64; 4]) };
            let dst_tok = unsafe { *(sv_dst.state.entry.cpu_base() as *const [u64; 4]) };
            let same_tok = unsafe {
                *((sv_src.state.entry.cpu_base() + 3 * DESCRIPTOR_HANDLE_INCREMENT)
                    as *const [u64; 4])
            };
            assert!(crate::heap::is_token_word(src_tok[0]));
            assert_eq!(dst_tok, src_tok);
            assert_eq!(same_tok, src_tok);
        }
        host.destroy_buffer(buf_id);
    }
}

#[test]
fn xbox_direct_memcpy_table_bindless_uav_and_clear() {
    let _milestone_guard = GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(MirrorTestHost::new());
    let mut backing = vec![AlignedDescSlot([0u64; 4]); 16];
    let base = backing.as_mut_ptr() as usize;
    let byte_len = backing.len() * size_of::<AlignedDescSlot>();
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        (addr >= base && addr < base + byte_len).then_some(crate::exports::GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: byte_len,
            region_base: base,
            region_size: byte_len,
            committed: true,
            protection: 0x04, // PAGE_READWRITE
            is_physical: false,
        })
    });
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(RangePinner {
        base,
        len: byte_len,
        writable: true,
    });
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        None,
        Some(query),
        None,
        Some(pinner),
        None,
        DeviceOrigin::Xbox,
    );
    let staging = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, 0);
    let sampler_heap = make_owned_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let placed = make_placed_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        16,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        base,
    );
    let placed_host_heap = placed.state.entry.host_heap_id().unwrap();

    let buf_id = host
        .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
        .unwrap();
    let buf_addr = host.buffer_address(buf_id).unwrap();
    dev.state.buffer_addrs.insert(buf_addr, 512, buf_id);
    let cbv_desc = Descriptor::Buffer(BufferView::structured(buf_addr, 256, 16));
    write_test_cbv(&dev, buf_addr, 256, staging.state.entry.cpu_base());

    // Create a 2D array UAV with non-zero mip/layer metadata on staging slot 1.
    let tex_id = host
        .create_texture(&TextureDesc {
            width: 8,
            height: 8,
            depth: 1,
            array_layers: 4,
            mip_levels: 3,
            format: Format::R8G8B8A8Unorm,
            sample_count: 1,
            usage: gantry_host_api::resource::TextureUsage {
                sampled: true,
                unordered_access: true,
                ..Default::default()
            },
            dimension: gantry_host_api::resource::TextureDimension::D2,
            memory: MemoryClass::Device,
            initial_state: gantry_host_api::resource::ResourceState::UnorderedAccess,
        })
        .unwrap();
    let tex_res = new_resource(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 8,
            height: 8,
            depth_or_array_size: 4,
            mip_levels: 3,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        },
        D3D12_HEAP_PROPERTIES::default(),
        0,
        MemoryClass::Device,
        0,
        &dev.state.upload_tracker,
    );
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: 5, // Texture2DArray
        first_element_or_mip: 1u64 | (2u64 << 32),
        num_elements_or_plane: 2,
        structure_byte_stride: 0,
    };
    unsafe {
        dev_create_unordered_access_view(
            dev.as_void_ptr(),
            tex_res.as_void_ptr(),
            std::ptr::null_mut(),
            &uav_desc,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: staging.state.entry.cpu_base() + DESCRIPTOR_HANDLE_INCREMENT,
            },
        );
    }
    let expected_uav_sub = Some(UavTextureSubresource {
        base_mip: 1,
        base_layer: 2,
        layer_count: 2,
    });
    assert_eq!(staging.state.entry.get_uav_subresource(1), expected_uav_sub);
    let expected_uav_slot = staging.state.entry.slots.read().unwrap()[1];

    // Create a sampler token on the sampler heap (wrong heap type for CBV/SRV/UAV).
    let samp = D3D12_SAMPLER_DESC::default();
    unsafe {
        dev_create_sampler(
            dev.as_void_ptr(),
            &samp,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: sampler_heap.state.entry.cpu_base(),
            },
        );
    }
    // Persistent CBV created directly in placed slot 4.
    write_test_cbv(&dev, buf_addr, 128, base + 4 * DESCRIPTOR_HANDLE_INCREMENT);
    let persistent_cbv = Descriptor::Buffer(BufferView::structured(buf_addr, 128, 16));

    // Direct CPU memcpy of tokens BEFORE SetGraphicsRootDescriptorTable (slots 2 and 3).
    let tok0 = unsafe { *(staging.state.entry.cpu_base() as *const [u64; 4]) };
    let tok1 = unsafe {
        *((staging.state.entry.cpu_base() + DESCRIPTOR_HANDLE_INCREMENT) as *const [u64; 4])
    };
    let samp_tok = unsafe { *(sampler_heap.state.entry.cpu_base() as *const [u64; 4]) };
    backing[2].0 = tok0;
    backing[3].0 = tok1;

    // Build a root signature with 1 table covering 4 SRV/UAV slots (2..6) and record it.
    let root_sig = new_root_signature(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        host.create_root_signature(&RootSignatureDesc::new(&[]))
            .unwrap(),
        vec![crate::root_sig::RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![gantry_host_api::pipeline::TableRange::new(
                DescriptorKind::ShaderResourceView,
                4,
            )],
        }],
        Vec::new(),
    );
    let cmd = crate::cmdlist::new_xbox_command_list(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.buffer_addrs),
        Arc::clone(&dev.state.dual_depth_uav_textures),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .unwrap();
    let queue = crate::queue::new_command_queue_for_origin_with_descriptors(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&dev.state.upload_tracker),
        Arc::clone(&dev.state.descriptors),
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Xbox,
    );
    unsafe {
        let xvtbl = &*(cmd.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl
            as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        (xvtbl.set_graphics_root_signature)(cmd.as_void_ptr(), root_sig.as_void_ptr());
        (xvtbl.set_graphics_root_descriptor_table)(
            cmd.as_void_ptr(),
            0,
            crate::heap::encode_gpu_handle(placed.state.heap_id, 2),
        );
    }
    // Case A: deferred at recording time (recorded in `bound_table_ranges`, not eagerly synced).
    assert_eq!(host.last_write(placed_host_heap, 2), None);
    assert_eq!(host.last_write(placed_host_heap, 3), None);
    assert_eq!(
        cmd.state
            .snapshot_bound_table_ranges()
            .into_iter()
            .map(|(h, s, c)| (Arc::as_ptr(&h), s, c))
            .collect::<Vec<_>>(),
        vec![(Arc::as_ptr(&placed.state.entry), 2, 4)]
    );

    // Case B: direct CPU memcpy AFTER SetGraphicsRootDescriptorTable (slot 5 inside table,
    // slot 10 bindless outside table), plus corrupted checksum (slot 11) and wrong heap type
    // (slot 12).
    backing[5].0 = tok0;
    backing[10].0 = backing[4].0;
    backing[11].0 = [tok0[0], tok0[1], tok0[2] ^ 0xFF, 0];
    backing[12].0 = samp_tok;
    let writes_before_11 = host.write_count(placed_host_heap, 11);
    let writes_before_12 = host.write_count(placed_host_heap, 12);
    unsafe {
        assert_eq!(((*cmd.vtbl).close)(cmd.as_void_ptr()), S_OK);
        let list_arr = [cmd.as_void_ptr()];
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, list_arr.as_ptr());
    }
    // Case A and Case B inside the bound table [2..6) are mirrored at `ExecuteCommandLists`;
    // slot 10 is outside the table so a non-bindless (table-only) submission MUST NOT scan it.
    assert_eq!(host.last_write(placed_host_heap, 2), Some(cbv_desc));
    assert_eq!(
        CpuDescriptorSlot::Shader(host.last_write(placed_host_heap, 3).unwrap()),
        expected_uav_slot
    );
    assert_eq!(placed.state.entry.get_uav_subresource(3), expected_uav_sub);
    assert_eq!(host.last_write(placed_host_heap, 5), Some(cbv_desc));
    assert_eq!(host.last_write(placed_host_heap, 10), None);
    assert_eq!(placed.state.entry.last_synced.get(10), Some(0));
    assert_eq!(host.write_count(placed_host_heap, 11), writes_before_11);
    assert_eq!(host.write_count(placed_host_heap, 12), writes_before_12);

    // Once a directly-indexed draw/dispatch runs on the list, the full heap scan runs and
    // picks up slot 10 while still rejecting corrupted (11) and wrong-type (12) slots.
    cmd.state.set_uses_directly_indexed_heap_for_test(true);
    unsafe {
        let list_arr = [cmd.as_void_ptr()];
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, list_arr.as_ptr());
    }
    assert_eq!(host.last_write(placed_host_heap, 10), Some(persistent_cbv));
    assert_eq!(host.write_count(placed_host_heap, 11), writes_before_11);
    assert_eq!(host.write_count(placed_host_heap, 12), writes_before_12);

    // Zeroing slot 10 clears it to a null BufferView on next directly-indexed submit.
    backing[10].0 = [0; 4];
    unsafe {
        let list_arr = [cmd.as_void_ptr()];
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, list_arr.as_ptr());
    }
    assert_eq!(
        host.last_write(placed_host_heap, 10),
        Some(Descriptor::Buffer(BufferView::raw(0, 0)))
    );
    host.destroy_buffer(buf_id);
    drop(tex_res);
}

#[test]
fn xbox_bare_set_descriptor_heaps_without_tables_or_bindless_skips_full_scan() {
    let host = Arc::new(MirrorTestHost::new());
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let staging = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, 0);
    let sv = make_owned_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        8,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let sv_host_heap = sv.state.entry.host_heap_id().unwrap();
    let buf_id = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT))
        .unwrap();
    let buf_addr = host.buffer_address(buf_id).unwrap();
    dev.state.buffer_addrs.insert(buf_addr, 256, buf_id);
    write_test_cbv(&dev, buf_addr, 128, staging.state.entry.cpu_base());
    let tok = unsafe { *(staging.state.entry.cpu_base() as *const [u64; 4]) };
    unsafe {
        std::ptr::copy_nonoverlapping(
            &tok as *const [u64; 4] as *const u8,
            sv.state.entry.cpu_base() as *mut u8,
            DESCRIPTOR_HANDLE_INCREMENT,
        );
    }

    let cmd = crate::cmdlist::new_xbox_command_list(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.buffer_addrs),
        Arc::clone(&dev.state.dual_depth_uav_textures),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .unwrap();
    let queue = crate::queue::new_command_queue_for_origin_with_descriptors(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&dev.state.upload_tracker),
        Arc::clone(&dev.state.descriptors),
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Xbox,
    );
    unsafe {
        let heap_arr = [sv.as_void_ptr()];
        ((*cmd.vtbl).set_descriptor_heaps)(cmd.as_void_ptr(), 1, heap_arr.as_ptr());
        assert_eq!(((*cmd.vtbl).close)(cmd.as_void_ptr()), S_OK);
        let list_arr = [cmd.as_void_ptr()];
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, list_arr.as_ptr());
    }
    assert!(!cmd.state.uses_directly_indexed_heap());
    assert!(!cmd.state.has_bound_table_ranges());
    assert_eq!(host.last_write(sv_host_heap, 0), None);
    assert_eq!(sv.state.entry.last_synced.get(0), Some(0));

    host.destroy_buffer(buf_id);
}

#[test]
fn xbox_chained_create_memcpy_copy_descriptors_coherent() {
    let host = Arc::new(MirrorTestHost::new());
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let stage_a = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, 0);
    let stage_b = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, 0);
    let sv_dst = make_owned_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let buf_id = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT))
        .unwrap();
    let buf_addr = host.buffer_address(buf_id).unwrap();
    dev.state.buffer_addrs.insert(buf_addr, 256, buf_id);
    write_test_cbv(&dev, buf_addr, 256, stage_a.state.entry.cpu_base());

    // Raw CPU memcpy between non-shader-visible staging heaps A -> B.
    unsafe {
        std::ptr::copy_nonoverlapping(
            stage_a.state.entry.cpu_base() as *const u8,
            stage_b.state.entry.cpu_base() as *mut u8,
            DESCRIPTOR_HANDLE_INCREMENT,
        );
        dev_copy_descriptors_simple(
            dev.as_void_ptr(),
            1,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: sv_dst.state.entry.cpu_base() + 2 * DESCRIPTOR_HANDLE_INCREMENT,
            },
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: stage_b.state.entry.cpu_base(),
            },
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    let expected = Descriptor::Buffer(BufferView::structured(buf_addr, 256, 16));
    assert_eq!(
        sv_dst.state.entry.slots.read().unwrap()[2],
        CpuDescriptorSlot::Shader(expected)
    );
    let dst_tok = unsafe {
        *((sv_dst.state.entry.cpu_base() + 2 * DESCRIPTOR_HANDLE_INCREMENT) as *const [u64; 4])
    };
    assert!(crate::heap::is_token_word(dst_tok[0]));

    // Zeroing stage_b slot 0 clears its stale Shader mirror before the next CopyDescriptors*.
    unsafe {
        std::ptr::write_bytes(
            stage_b.state.entry.cpu_base() as *mut u8,
            0,
            DESCRIPTOR_HANDLE_INCREMENT,
        );
        dev_copy_descriptors_simple(
            dev.as_void_ptr(),
            1,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: sv_dst.state.entry.cpu_base() + 3 * DESCRIPTOR_HANDLE_INCREMENT,
            },
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: stage_b.state.entry.cpu_base(),
            },
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    let null_cbv = Descriptor::Buffer(BufferView::raw(0, 0));
    assert_eq!(
        sv_dst.state.entry.slots.read().unwrap()[3],
        CpuDescriptorSlot::Shader(null_cbv)
    );
    host.destroy_buffer(buf_id);
}

#[test]
fn xbox_deferred_root_table_with_ensure_written_and_clear_uav_raw_token() {
    let host = Arc::new(MirrorTestHost::new());
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let staging = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, 0);
    let mut backing = vec![AlignedDescSlot([0u64; 4]); 8];
    let base = backing.as_mut_ptr() as usize;
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(RangePinner {
        base,
        len: backing.len() * size_of::<AlignedDescSlot>(),
        writable: true,
    });
    dev.state.descriptors.set_memory_hooks(None, Some(pinner));
    let placed = make_placed_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        8,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        base,
    );
    let placed_host_heap = placed.state.entry.host_heap_id().unwrap();

    // Create a UAV buffer view in `staging` slot 0 and raw-copy its token into `placed` slot 2.
    let buf_id = host
        .create_buffer(&BufferDesc::new(
            256,
            BufferUsage {
                unordered_access: true,
                copy_dest: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    let buf_addr = host.buffer_address(buf_id).unwrap();
    dev.state.buffer_addrs.insert(buf_addr, 256, buf_id);
    let res = new_resource(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        ResourceHandle::Buffer(buf_id),
        D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        },
        D3D12_HEAP_PROPERTIES::default(),
        0,
        MemoryClass::Device,
        buf_addr,
        &dev.state.upload_tracker,
    );
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 1, // D3D12_UAV_DIMENSION_BUFFER
        first_element_or_mip: 0,
        num_elements_or_plane: 64,
        structure_byte_stride: 4,
    };
    unsafe {
        dev_create_unordered_access_view(
            dev.as_void_ptr(),
            res.as_void_ptr(),
            std::ptr::null_mut(),
            &uav_desc,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: staging.state.entry.cpu_base(),
            },
        );
    }
    let tok = unsafe { *(staging.state.entry.cpu_base() as *const [u64; 4]) };
    backing[2].0 = tok;

    // 1. SetComputeRootDescriptorTable must NOT eagerly sync the placed heap.
    let root_sig = new_root_signature(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        host.create_root_signature(&RootSignatureDesc::new(&[]))
            .unwrap(),
        vec![crate::root_sig::RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![gantry_host_api::pipeline::TableRange::new(
                DescriptorKind::UnorderedAccessView,
                4,
            )],
        }],
        Vec::new(),
    );
    let cmd = crate::cmdlist::new_xbox_command_list(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.buffer_addrs),
        Arc::clone(&dev.state.dual_depth_uav_textures),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .unwrap();
    let queue = crate::queue::new_command_queue_for_origin_with_descriptors(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&dev.state.upload_tracker),
        Arc::clone(&dev.state.descriptors),
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Xbox,
    );
    unsafe {
        let xvtbl = &*(cmd.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl
            as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        (xvtbl.set_compute_root_signature)(cmd.as_void_ptr(), root_sig.as_void_ptr());
        (xvtbl.set_compute_root_descriptor_table)(
            cmd.as_void_ptr(),
            0,
            crate::heap::encode_gpu_handle(placed.state.heap_id, 2),
        );
    }
    assert_eq!(host.write_count(placed_host_heap, 2), 0);
    assert_eq!(
        cmd.state
            .snapshot_bound_table_ranges()
            .into_iter()
            .map(|(h, s, c)| (Arc::as_ptr(&h), s, c))
            .collect::<Vec<_>>(),
        vec![(Arc::as_ptr(&placed.state.entry), 2, 4)]
    );

    // 2. `ensure_table_ranges_written` (run by draw/dispatch before submit) fills null_desc
    //    without touching `last_synced`, so submit-time sync MUST still overwrite with the real
    //    descriptor!
    crate::cmdlist::ensure_table_ranges_written(
        &*host,
        &placed.state.entry,
        &[DescriptorRange::new(placed_host_heap, 2, 4)],
    )
    .expect("ensure_table_ranges_written");
    let null_desc = Descriptor::Buffer(BufferView::raw(0, 0));
    assert_eq!(host.last_write(placed_host_heap, 2), Some(null_desc));
    assert_eq!(placed.state.entry.last_synced.get(2), Some(0));

    // 3. ClearUnorderedAccessViewUint on a raw-token slot (slot 1 of staging, whose mirror is
    //    still `Empty`) must sync that 1 slot on demand and record the clear!
    unsafe {
        std::ptr::copy_nonoverlapping(
            staging.state.entry.cpu_base() as *const u8,
            (staging.state.entry.cpu_base() + DESCRIPTOR_HANDLE_INCREMENT) as *mut u8,
            DESCRIPTOR_HANDLE_INCREMENT,
        );
    }
    assert!(matches!(
        staging.state.entry.slots.read().unwrap()[1],
        CpuDescriptorSlot::Empty
    ));
    let clear_vals = [0x1122_3344u32; 4];
    unsafe {
        let xvtbl = &*(cmd.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl
            as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        (xvtbl.clear_unordered_access_view_uint)(
            cmd.as_void_ptr(),
            crate::heap::encode_gpu_handle(placed.state.heap_id, 2),
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: staging.state.entry.cpu_base() + DESCRIPTOR_HANDLE_INCREMENT,
            },
            res.as_void_ptr(),
            &clear_vals,
            0,
            std::ptr::null(),
        );
        assert_eq!(((*cmd.vtbl).close)(cmd.as_void_ptr()), S_OK);
        let list_arr = [cmd.as_void_ptr()];
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, list_arr.as_ptr());
    }
    let expected_uav = Descriptor::Buffer(BufferView::structured(buf_addr, 256, 4));
    assert_eq!(
        staging.state.entry.slots.read().unwrap()[1],
        CpuDescriptorSlot::Shader(expected_uav)
    );
    assert_eq!(host.last_write(placed_host_heap, 2), Some(expected_uav));
    assert!(placed.state.entry.last_synced.get(2).unwrap() != 0);
    drop(res);
    host.destroy_buffer(buf_id);
}

#[test]
fn xbox_copy_src_fast_path_skips_mirrored_and_catches_raw_memcpy() {
    let host = Arc::new(MirrorTestHost::new());
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let src = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, 0);
    let donor = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, 0);
    let dst = make_owned_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let src_host_heap = src.state.entry.host_heap_id().unwrap();

    let buf_id = host
        .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
        .unwrap();
    let buf_addr = host.buffer_address(buf_id).unwrap();
    dev.state.buffer_addrs.insert(buf_addr, 512, buf_id);
    write_test_cbv(&dev, buf_addr, 128, src.state.entry.cpu_base());
    write_test_cbv(&dev, buf_addr + 128, 128, donor.state.entry.cpu_base());

    let tex_id = host
        .create_texture(&TextureDesc {
            width: 4,
            height: 4,
            depth: 1,
            array_layers: 4,
            mip_levels: 2,
            format: Format::R8G8B8A8Unorm,
            sample_count: 1,
            usage: gantry_host_api::resource::TextureUsage {
                sampled: true,
                unordered_access: true,
                ..Default::default()
            },
            dimension: gantry_host_api::resource::TextureDimension::D2,
            memory: MemoryClass::Device,
            initial_state: gantry_host_api::resource::ResourceState::UnorderedAccess,
        })
        .unwrap();
    let tex_res = new_resource(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 4,
            height: 4,
            depth_or_array_size: 4,
            mip_levels: 2,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        },
        D3D12_HEAP_PROPERTIES::default(),
        0,
        MemoryClass::Device,
        0,
        &dev.state.upload_tracker,
    );
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: 5, // D3D12_UAV_DIMENSION_TEXTURE2DARRAY
        first_element_or_mip: 1u64 | (1u64 << 32),
        num_elements_or_plane: 2,
        structure_byte_stride: 0,
    };
    unsafe {
        dev_create_unordered_access_view(
            dev.as_void_ptr(),
            tex_res.as_void_ptr(),
            std::ptr::null_mut(),
            &uav_desc,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: src.state.entry.cpu_base() + DESCRIPTOR_HANDLE_INCREMENT,
            },
        );
    }

    let writes_before = host
        .writes
        .lock()
        .unwrap()
        .iter()
        .filter(|(h, _, _)| *h == src_host_heap)
        .count();

    // Case A: copying already-mirrored `Create*View` slots (CBV with BufferViewMeta + UAV with
    // UavTextureSubresource + Empty slots 2..4) triggers ZERO redundant `write_descriptors` calls
    // on the source staging heap.
    unsafe {
        dev_copy_descriptors_simple(
            dev.as_void_ptr(),
            4,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: dst.state.entry.cpu_base(),
            },
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: src.state.entry.cpu_base(),
            },
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    let writes_after = host
        .writes
        .lock()
        .unwrap()
        .iter()
        .filter(|(h, _, _)| *h == src_host_heap)
        .count();
    assert_eq!(writes_after, writes_before);
    assert_eq!(
        dst.state.entry.get_uav_subresource(1),
        src.state.entry.get_uav_subresource(1)
    );
    assert_eq!(
        dst.state.entry.get_buffer_view_meta(0),
        src.state.entry.get_buffer_view_meta(0)
    );

    // Case B: raw guest memcpy overwriting slot 0 with a different CBV token and zeroing slot 1
    // MUST still be detected, mirrored onto `src`, and copied into `dst`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            donor.state.entry.cpu_base() as *const u8,
            src.state.entry.cpu_base() as *mut u8,
            DESCRIPTOR_HANDLE_INCREMENT,
        );
        std::ptr::write_bytes(
            (src.state.entry.cpu_base() + DESCRIPTOR_HANDLE_INCREMENT) as *mut u8,
            0,
            DESCRIPTOR_HANDLE_INCREMENT,
        );
        dev_copy_descriptors_simple(
            dev.as_void_ptr(),
            2,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: dst.state.entry.cpu_base() + 2 * DESCRIPTOR_HANDLE_INCREMENT,
            },
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: src.state.entry.cpu_base(),
            },
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    let expected_donor = Descriptor::Buffer(BufferView::structured(buf_addr + 128, 128, 16));
    let null_cbv = Descriptor::Buffer(BufferView::raw(0, 0));
    assert_eq!(
        dst.state.entry.slots.read().unwrap()[2],
        CpuDescriptorSlot::Shader(expected_donor)
    );
    assert_eq!(
        dst.state.entry.slots.read().unwrap()[3],
        CpuDescriptorSlot::Shader(null_cbv)
    );
    assert_eq!(dst.state.entry.get_uav_subresource(3), None);
    drop(tex_res);
    host.destroy_buffer(buf_id);
}

#[test]
fn xbox_placed_uncommitted_and_readonly_ranges_skip_without_fault() {
    let host = Arc::new(MirrorTestHost::new());
    let bogus_addr = 0xDEAD_0000usize;
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        Some(crate::exports::GuestVirtualAllocation {
            allocation_base: addr & !0xFFF,
            allocation_size: 0x1000,
            region_base: addr & !0xFFF,
            region_size: 0x1000,
            committed: false,
            protection: 0x01, // PAGE_NOACCESS
            is_physical: false,
        })
    });
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        None,
        Some(query),
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let placed = make_placed_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        bogus_addr,
    );
    let buf_id = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT))
        .unwrap();
    let buf_addr = host.buffer_address(buf_id).unwrap();
    dev.state.buffer_addrs.insert(buf_addr, 256, buf_id);
    write_test_cbv(&dev, buf_addr, 256, bogus_addr);
    dev.state
        .descriptors
        .sync_heap_range(&*dev.state.host, &placed.state.entry, 0, 4, "table");
    dev.state
        .descriptors
        .sync_all_shader_visible_heaps(&*dev.state.host);

    // Read-only pinner rejects token writes without faulting.
    let mut ro_backing = vec![AlignedDescSlot([0u64; 4]); 2];
    let ro_base = ro_backing.as_mut_ptr() as usize;
    let ro_pinner: Arc<dyn GuestMemoryPinner> = Arc::new(RangePinner {
        base: ro_base,
        len: ro_backing.len() * size_of::<AlignedDescSlot>(),
        writable: false,
    });
    dev.state
        .descriptors
        .set_memory_hooks(None, Some(ro_pinner));
    let ro_placed = make_placed_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        ro_base,
    );
    let tok = dev
        .state
        .descriptors
        .intern_xbox_token(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            Descriptor::Buffer(BufferView::raw(buf_addr, 64)),
            None,
        )
        .unwrap();
    assert!(
        !dev.state
            .descriptors
            .write_xbox_slot_token(&ro_placed.state.entry, 0, tok)
    );
    assert_eq!(ro_backing[0].0, [0; 4]);

    // Query callback must NOT run under `last_synced` (same-thread re-entrant lock check).
    let placed_entry_for_cb = Arc::clone(&placed.state.entry);
    let reentrant_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        placed_entry_for_cb.set_last_synced_word(0, 0);
        Some(crate::exports::GuestVirtualAllocation {
            allocation_base: addr & !0xFFF,
            allocation_size: 0x1000,
            region_base: addr & !0xFFF,
            region_size: 0x1000,
            committed: false,
            protection: 0x01,
            is_physical: false,
        })
    });
    dev.state
        .descriptors
        .set_memory_hooks(Some(reentrant_query), None);
    dev.state
        .descriptors
        .sync_heap_range(&*dev.state.host, &placed.state.entry, 0, 4, "table");
    host.destroy_buffer(buf_id);
}

#[test]
fn augmented_root_signature_ex_fallback_space_collision_and_drop_cleanup() {
    use crate::session_host::SessionHostGpu;
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{SamplerDesc, SamplerReduction};
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{RootSignatureDesc, RootSignatureDescEx, StaticSampler};
    use gantry_host_api::{
        CommandListId, ComputePipelineId, FenceId, GpuAddress, GpuResult, GraphicsPipelineId,
        MappedRange,
    };

    struct RecordingHost {
        inner: MockHost,
        extended: bool,
        calls: Mutex<Vec<(bool, Vec<(u32, u32)>, Vec<SamplerReduction>)>>,
    }

    impl HostGpu for RecordingHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            static FEAT_EX: OnceLock<Features> = OnceLock::new();
            static FEAT_NO: OnceLock<Features> = OnceLock::new();
            if self.extended {
                FEAT_EX.get_or_init(|| {
                    let mut f = *MockHost::new().features();
                    f.extended_samplers = true;
                    f.sampler_reduction = true;
                    f
                })
            } else {
                FEAT_NO.get_or_init(|| {
                    let mut f = *MockHost::new().features();
                    f.extended_samplers = false;
                    f
                })
            }
        }
        fn create_buffer(&self, d: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(d)
        }
        fn destroy_buffer(&self, b: BufferId) {
            self.inner.destroy_buffer(b);
        }
        fn buffer_desc(&self, b: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(b)
        }
        fn buffer_address(&self, b: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(b)
        }
        fn map_buffer(&self, b: BufferId, off: u64, size: u64) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(b, off, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, d: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(d)
        }
        fn destroy_texture(&self, t: TextureId) {
            self.inner.destroy_texture(t);
        }
        fn texture_desc(&self, t: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(t)
        }
        fn create_texture_view(&self, d: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(d)
        }
        fn destroy_texture_view(&self, v: TextureViewId) {
            self.inner.destroy_texture_view(v);
        }
        fn create_descriptor_heap(&self, d: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(d)
        }
        fn destroy_descriptor_heap(&self, h: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(h);
        }
        fn write_descriptors(
            &self,
            h: DescriptorHeapId,
            first: u32,
            descs: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(h, first, descs)
        }
        fn copy_descriptors(&self, c: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(c)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(&self, d: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
            let regs = d
                .static_samplers
                .iter()
                .map(|s| (s.register_space, s.shader_register))
                .collect();
            let reds = d
                .static_samplers
                .iter()
                .map(|_| SamplerReduction::WeightedAverage)
                .collect();
            self.calls.lock().unwrap().push((false, regs, reds));
            self.inner.create_root_signature(d)
        }
        fn create_root_signature_ex(
            &self,
            d: &RootSignatureDescEx<'_>,
        ) -> GpuResult<RootSignatureId> {
            let regs = d
                .static_samplers
                .iter()
                .map(|s| (s.register_space, s.shader_register))
                .collect();
            let reds = d.static_samplers.iter().map(|s| s.desc.reduction).collect();
            self.calls.lock().unwrap().push((true, regs, reds));
            let legacy: Vec<StaticSampler> = d
                .static_samplers
                .iter()
                .map(|s| StaticSampler {
                    shader_register: s.shader_register,
                    register_space: s.register_space,
                    desc: SamplerDesc::default(),
                })
                .collect();
            self.inner.create_root_signature(
                &RootSignatureDesc::new(d.parameters).with_static_samplers(&legacy),
            )
        }
        fn destroy_root_signature(&self, id: RootSignatureId) {
            self.inner.destroy_root_signature(id);
        }
        fn create_graphics_pipeline(
            &self,
            d: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(d)
        }
        fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(id);
        }
        fn create_compute_pipeline(
            &self,
            d: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(d)
        }
        fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(id);
        }
        fn create_command_list(&self, k: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(k)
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
        fn barriers(&self, id: CommandListId, b: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(id, b)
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
        fn copy_buffer(&self, id: CommandListId, c: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(id, c)
        }
        fn copy_texture(&self, id: CommandListId, c: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(id, c)
        }
        fn copy_buffer_to_texture(
            &self,
            id: CommandListId,
            c: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(id, c)
        }
        fn copy_texture_to_buffer(
            &self,
            id: CommandListId,
            c: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(id, c)
        }
        fn begin_render_pass(&self, id: CommandListId, d: &RenderPassDesc<'_>) -> GpuResult<()> {
            self.inner.begin_render_pass(id, d)
        }
        fn end_render_pass(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(id)
        }
        fn bind_graphics_pipeline(
            &self,
            id: CommandListId,
            p: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(id, p)
        }
        fn bind_compute_pipeline(&self, id: CommandListId, p: ComputePipelineId) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(id, p)
        }
        fn set_root_constants(&self, id: CommandListId, c: RootConstants<'_>) -> GpuResult<()> {
            self.inner.set_root_constants(id, c)
        }
        fn set_root_descriptor(&self, id: CommandListId, d: RootDescriptor) -> GpuResult<()> {
            self.inner.set_root_descriptor(id, d)
        }
        fn set_descriptor_table(&self, id: CommandListId, t: DescriptorTable<'_>) -> GpuResult<()> {
            self.inner.set_descriptor_table(id, t)
        }
        fn set_viewports(&self, id: CommandListId, v: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(id, v)
        }
        fn set_scissors(&self, id: CommandListId, s: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(id, s)
        }
        fn set_vertex_buffers(
            &self,
            id: CommandListId,
            first: u32,
            v: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(id, first, v)
        }
        fn set_index_buffer(&self, id: CommandListId, v: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(id, v)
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
        fn create_fence(&self, v: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(v)
        }
        fn destroy_fence(&self, f: FenceId) {
            self.inner.destroy_fence(f);
        }
        fn fence_value(&self, f: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(f)
        }
        fn submit(&self, s: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(s)
        }
        fn wait_fence(&self, f: FenceId, v: u64, t: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(f, v, t)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(
            &self,
            d: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> GpuResult<gantry_host_api::SwapchainId> {
            self.inner.create_swapchain(d)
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
        fn resize_swapchain(
            &self,
            id: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<gantry_host_api::SwapchainInfo> {
            self.inner.resize_swapchain(id, width, height)
        }
    }

    // Base RS occupies space u32::MAX so synthetic space must pick u32::MAX - 1.
    let rs_meta = NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: vec![StaticSampler {
            shader_register: 0,
            register_space: u32::MAX,
            desc: SamplerDesc::default(),
        }],
    };

    // 1. extended_samplers = true -> uses create_root_signature_ex and preserves Min reduction.
    let rec_ex = Arc::new(RecordingHost {
        inner: MockHost::new(),
        extended: true,
        calls: Mutex::new(Vec::new()),
    });
    let session = Arc::new(SessionHostGpu::new(rec_ex.clone() as Arc<dyn HostGpu>));
    let dev = create_device(Arc::clone(&session) as Arc<dyn HostGpu>);
    let base_id = crate::root_sig_host::create_on_host(&rs_meta, dev.state.host.as_ref()).unwrap();
    let inline_min = [InlineStaticSampler {
        words: [1u32 << 29, 0, 0, 0], // Min reduction
        is_compare: false,
    }];
    let (aug1_id, aug1_owned) =
        get_or_create_augmented_root_signature(&dev, base_id, &rs_meta, &inline_min)
            .expect("augmented RS ex succeeds");
    let (aug2_id, aug2_owned) =
        get_or_create_augmented_root_signature(&dev, base_id, &rs_meta, &inline_min)
            .expect("cached augmented RS ex hits");
    assert_eq!(aug1_id, aug2_id);
    let aug1_owned = aug1_owned.expect("owned augmented root signature");
    assert!(Arc::ptr_eq(&aug1_owned, aug2_owned.as_ref().unwrap()));
    {
        let calls = rec_ex.calls.lock().unwrap();
        assert_eq!(calls.len(), 2); // base + 1 cached augmented
        assert!(calls[1].0, "expected create_root_signature_ex");
        assert_eq!(calls[1].1, vec![(u32::MAX, 0), (u32::MAX - 1, 0)]);
        assert_eq!(
            calls[1].2,
            vec![SamplerReduction::WeightedAverage, SamplerReduction::Min]
        );
    }
    // Build a GraphicsPipelineTemplate retaining the augmented RS past device drop.
    let tmpl = GraphicsPipelineTemplate::new(
        aug1_id,
        Arc::new(vec![crate::shader::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0]),
        Arc::new(vec![crate::shader::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0]),
        Vec::new(),
        Vec::new(),
        vec![RenderTargetState::new(Format::R8G8B8A8Unorm)],
        None,
        DepthState::default(),
        gantry_host_api::pipeline::RasterState::default(),
        1,
        gantry_host_api::pipeline::PrimitiveTopology::TriangleList,
        None,
        None,
        crate::pipeline::GraphicsVariantCache::new(),
        Some(Arc::clone(&aug1_owned)),
    );
    drop(aug1_owned);
    drop(aug2_owned);
    dev.state.host.destroy_root_signature(base_id);
    drop(dev);
    // Device is gone, but the live template still owns the augmented signature so
    // lazy per-topology variant creation succeeds without hitting a destroyed ID.
    assert_eq!(
        session.resource_stats().root_signatures.live,
        1,
        "augmented RootSignatureId must stay alive while referenced by a live PSO template"
    );
    let variant_id = tmpl
        .get_or_create(
            session.as_ref(),
            gantry_host_api::pipeline::PrimitiveTopology::TriangleStrip,
        )
        .expect("lazy per-topology variant succeeds after device drop");
    session.destroy_graphics_pipeline(variant_id);
    drop(tmpl);
    assert_eq!(
        session.resource_stats().root_signatures.live,
        0,
        "dropping the last referencing PSO template must destroy the augmented RootSignatureId"
    );

    // 2. extended_samplers = false with legacy-compatible sampler -> falls back to create_root_signature.
    let rec_no = Arc::new(RecordingHost {
        inner: MockHost::new(),
        extended: false,
        calls: Mutex::new(Vec::new()),
    });
    let inline_legacy = [InlineStaticSampler {
        words: [0x0000_0092, 0x00F0_0000, 0x0850_0000, 0],
        is_compare: false,
    }];
    let leg_id =
        crate::root_sig_host::create_augmented_on_host(&rs_meta, rec_no.as_ref(), &inline_legacy)
            .expect("legacy fallback succeeds");
    {
        let calls = rec_no.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(
            !calls[0].0,
            "expected lossless create_root_signature fallback"
        );
        assert_eq!(calls[0].1, vec![(u32::MAX, 0), (u32::MAX - 1, 0)]);
    }
    rec_no.destroy_root_signature(leg_id);
}

#[test]
fn owned_committed_allocation_query_enforces_exact_bounds() {
    use crate::device::resources::owned_committed_allocation_query;
    use crate::resource::is_committed_readable_guest_range;

    let base = 0x2000_0000usize;
    let size = 4096usize;
    let query = owned_committed_allocation_query(base, size);

    assert!(is_committed_readable_guest_range(
        &query,
        base as u64,
        size as u64
    ));
    assert!(is_committed_readable_guest_range(
        &query,
        base as u64 + 64,
        128
    ));
    assert!(!is_committed_readable_guest_range(&query, 0, 16));
    assert!(!is_committed_readable_guest_range(&query, base as u64, 0));
    assert!(!is_committed_readable_guest_range(
        &query,
        (base - 1) as u64,
        16
    ));
    assert!(!is_committed_readable_guest_range(
        &query,
        base as u64,
        (size + 1) as u64
    ));
    assert!(!is_committed_readable_guest_range(
        &query,
        (base + size - 16) as u64,
        32
    ));
    assert!(!is_committed_readable_guest_range(
        &query,
        (base + size) as u64,
        1
    ));
    assert!(!is_committed_readable_guest_range(&query, u64::MAX - 4, 16));

    // Zero base / zero size / overflowing extent always fail closed.
    let zero_base = owned_committed_allocation_query(0, 64);
    assert!(zero_base(0).is_none());
    let zero_size = owned_committed_allocation_query(base, 0);
    assert!(zero_size(base).is_none());
    let overflow = owned_committed_allocation_query(usize::MAX - 16, 64);
    assert!(overflow(usize::MAX - 16).is_none());
}

#[test]
fn small_resource_4k_windows_ignores_larger_host_alignment_and_checks_12bpp_fallback() {
    use gantry_host_api::resource::MemoryRequirements;

    struct LargeTexAlignHost {
        inner: MockHost,
    }
    impl HostGpu for LargeTexAlignHost {
        forward_hostgpu_rest!();

        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_memory_requirements(
            &self,
            _desc: &TextureDesc,
        ) -> GpuResult<MemoryRequirements> {
            Ok(MemoryRequirements {
                size: 0x10000,
                alignment: 0x10000,
            })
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
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissor)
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
    }

    let host = LargeTexAlignHost {
        inner: MockHost::new(),
    };
    let mut small_128x4 = D3D12_RESOURCE_DESC::texture_2d(
        crate::types::DXGI_FORMAT_R16G16B16A16_UNORM,
        128,
        4,
        D3D12_RESOURCE_FLAG_NONE,
    );
    small_128x4.alignment = 0x1000;

    // Xbox origin skips host alignment inflation and returns architectural (0x4000, 0x1000).
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &small_128x4),
        Some((0x4000, 0x1000))
    );
    // Windows origin honors host alignment/size requirements when the host requires > 4 KiB
    // (matching `alloc_info_xbox_uses_architectural_placement_while_standard_honors_inflated_host`),
    // and still returns micro-tile-padded (0x4000, 0x1000) when the host reports <= 4 KiB alignment.
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Windows, &small_128x4),
        Some((0x10000, 0x10000))
    );
    assert_eq!(
        resource_alloc_info_for_desc(&MockHost::new(), DeviceOrigin::Windows, &small_128x4),
        Some((0x4000, 0x1000))
    );

    // 12 B/px R32G32B32_UINT (7) and R32G32B32_SINT (8) report exact 12 B/px block info and
    // reject 4 KiB small-resource alignment on both origins.
    for fmt in [5u32, 6, 7, 8] {
        assert_eq!(xbox_fallback_format_block_info(fmt), Some((1, 12)));
        let mut rd = D3D12_RESOURCE_DESC::texture_2d(fmt, 16, 16, D3D12_RESOURCE_FLAG_NONE);
        rd.alignment = 0x1000;
        assert_eq!(estimate_texture_size(&rd), Some(16 * 16 * 12));
        assert_eq!(
            resource_alloc_info_for_desc(&MockHost::new(), DeviceOrigin::Windows, &rd),
            Some((0x10000, 0x10000))
        );
        assert_eq!(
            resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &rd),
            Some((0x10000, 0x10000))
        );
    }

    // Ineligible RT flag falls back to 64 KiB on both origins.
    let mut rt = small_128x4;
    rt.flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    assert_eq!(
        resource_alloc_info_for_desc(&MockHost::new(), DeviceOrigin::Windows, &rt),
        Some((0x10000, 0x10000))
    );
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &rt),
        Some((0x10000, 0x10000))
    );
}

#[test]
fn small_resource_4k_packs_sub_tile_mip_tails() {
    let host = MockHost::new();
    let make_tex = |dim: crate::types::D3D12_RESOURCE_DIMENSION,
                    fmt: DXGI_FORMAT,
                    w: u64,
                    h: u32,
                    depth_or_array: u16,
                    mip_levels: u16| {
        let mut rd = D3D12_RESOURCE_DESC::texture_2d(fmt, w, h, D3D12_RESOURCE_FLAG_NONE);
        rd.dimension = dim;
        rd.depth_or_array_size = depth_or_array;
        rd.mip_levels = mip_levels;
        rd.alignment = 0x1000;
        rd
    };

    let cases = [
        (
            "128x4 rgba16 single mip preserved",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                crate::types::DXGI_FORMAT_R16G16B16A16_UNORM,
                128,
                4,
                1,
                1,
            ),
            (0x4000, 0x1000),
        ),
        (
            "128x128 bc1 6 mips",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                crate::types::DXGI_FORMAT_BC1_UNORM,
                128,
                128,
                1,
                6,
            ),
            (0x3000, 0x1000),
        ),
        (
            "128x64 bc7 6 mips (mip 1 16x8 blocks > tail_max_w 8 -> standalone)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                crate::types::DXGI_FORMAT_BC7_UNORM,
                128,
                64,
                1,
                6,
            ),
            (0x4000, 0x1000),
        ),
        (
            "32x32 rgba8 6 mips (exact tile + tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                32,
                32,
                1,
                6,
            ),
            (0x2000, 0x1000),
        ),
        (
            "16x16 rgba8 5 mips (all in tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                16,
                16,
                1,
                5,
            ),
            (0x1000, 0x1000),
        ),
        (
            "128x4 rgba16 8 mips (4+2+1 standalone + 1 tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                crate::types::DXGI_FORMAT_R16G16B16A16_UNORM,
                128,
                4,
                1,
                8,
            ),
            (0x8000, 0x1000),
        ),
        (
            "128x4 rgba16 mips=0 full chain",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                crate::types::DXGI_FORMAT_R16G16B16A16_UNORM,
                128,
                4,
                1,
                0,
            ),
            (0x8000, 0x1000),
        ),
        (
            "64x1 rgba8 single mip (exceeds tile x axis, must not enter tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                64,
                1,
                1,
                1,
            ),
            (0x2000, 0x1000),
        ),
        (
            "16x16x16 3d r8 5 mips (exact tile + tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                crate::types::DXGI_FORMAT_R8_UNORM,
                16,
                16,
                16,
                5,
            ),
            (0x2000, 0x1000),
        ),
        (
            "8x8x8 3d r8 4 mips (all in tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                crate::types::DXGI_FORMAT_R8_UNORM,
                8,
                8,
                8,
                4,
            ),
            (0x1000, 0x1000),
        ),
        (
            "255x1 1d rgba32f 8 mips (standalone mip 0 + tail)",
            make_tex(
                crate::types::D3D12_RESOURCE_DIMENSION_TEXTURE1D,
                crate::types::DXGI_FORMAT_R32G32B32A32_FLOAT,
                255,
                1,
                1,
                8,
            ),
            (0x2000, 0x1000),
        ),
        (
            "16x16 array=16 rgba8 5 mips (at 16-tile cap)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                16,
                16,
                16,
                5,
            ),
            (0x10000, 0x1000),
        ),
    ];

    for (label, rd, expected) in cases {
        assert_eq!(
            resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &rd),
            Some(expected),
            "{label} (xbox)"
        );
        assert_eq!(
            resource_alloc_info_for_desc(&host, DeviceOrigin::Windows, &rd),
            Some(expected),
            "{label} (windows)"
        );
    }

    // 16x16 array=17 RGBA8 5 mips exceeds the 16-tile 4 KiB cap: in GFX10 `SW_4KB_S` on Xbox the
    // 17 array slices genuinely occupy 17 * 4 KiB = 0x11000 bytes (aligned to 0x20000 at 64 KiB),
    // while Windows stays on host packed sizing (0x10000, 0x10000).
    let array_17_exceeds = make_tex(
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        16,
        17,
        5,
    );
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &array_17_exceeds),
        Some((0x20000, 0x10000))
    );
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Windows, &array_17_exceeds),
        Some((0x10000, 0x10000))
    );

    // Standalone mips summing to exactly 16 tiles (12 + 4) fit at 4 KiB alignment, while adding
    // mip 2 (24x32, exceeding `tail_max_w = 16`) exceeds the 16-tile cap (17 * 4 KiB = 0x11000 ->
    // 0x20000 at 64 KiB on Xbox `SW_4KB_S`, while Windows stays on packed 0x10000).
    let mut exact_16_plus_tail = make_tex(
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        96,
        128,
        1,
        2,
    );
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &exact_16_plus_tail),
        Some((0x10000, 0x1000))
    );
    exact_16_plus_tail.mip_levels = 3;
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &exact_16_plus_tail),
        Some((0x20000, 0x10000))
    );
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Windows, &exact_16_plus_tail),
        Some((0x10000, 0x10000))
    );

    // Crafted extreme mip_levels on a 1x1 texture must terminate via the 16-tile cap in O(1).
    let extreme_mips = make_tex(
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        1,
        1,
        u16::MAX,
    );
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &extreme_mips),
        Some((0x40000, 0x10000))
    );
}

#[test]
fn small_resource_4k_gfx10_mip_tail_asymmetry_3d_shapes_and_caps() {
    use crate::types::{
        D3D12_RESOURCE_DIMENSION_TEXTURE1D, DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC5_UNORM,
        DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R16_UNORM,
        DXGI_FORMAT_R16G16B16A16_UNORM, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT,
    };

    let host = MockHost::new();
    let make_tex = |dim: crate::types::D3D12_RESOURCE_DIMENSION,
                    fmt: DXGI_FORMAT,
                    w: u64,
                    h: u32,
                    depth_or_array: u16,
                    mip_levels: u16| {
        let mut rd = D3D12_RESOURCE_DESC::texture_2d(fmt, w, h, D3D12_RESOURCE_FLAG_NONE);
        rd.dimension = dim;
        rd.depth_or_array_size = depth_or_array;
        rd.mip_levels = mip_levels;
        rd.alignment = 0x1000;
        rd
    };

    let cases = [
        // 2D wide vs tall GFX10 thin width-halving asymmetry (`SW_4KB_S` 16B: tile 16x16, tail 8x16).
        (
            "128x64 bc5 mips=5 (2+1 standalone + 1 tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_BC5_UNORM,
                128,
                64,
                1,
                5,
            ),
            (0x4000, 0x1000),
        ),
        (
            "64x128 bc5 mips=5 (tall asymmetry: 2 standalone + 1 tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_BC5_UNORM,
                64,
                128,
                1,
                5,
            ),
            (0x3000, 0x1000),
        ),
        (
            "128x64 bc7 mips=6 (2+1 standalone + 1 tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_BC7_UNORM,
                128,
                64,
                1,
                6,
            ),
            (0x4000, 0x1000),
        ),
        (
            "64x128 bc7 mips=6 (tall asymmetry: 2 standalone + 1 tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_BC7_UNORM,
                64,
                128,
                1,
                6,
            ),
            (0x3000, 0x1000),
        ),
        (
            "256x128 bc7 mips=7 (8+2+1 standalone + 1 tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_BC7_UNORM,
                256,
                128,
                1,
                7,
            ),
            (0xC000, 0x1000),
        ),
        (
            "512x64 bc1 mips=8 (4+2+1 standalone + 1 tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_BC1_UNORM,
                512,
                64,
                1,
                8,
            ),
            (0x8000, 0x1000),
        ),
        (
            "128x128 bc1 mips=6 (2 standalone + 1 tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_BC1_UNORM,
                128,
                128,
                1,
                6,
            ),
            (0x3000, 0x1000),
        ),
        // Thin `max_mips_in_tail = 8` cap (2D and 1D).
        (
            "1x1 rgba8 mips=8 (all 8 in tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                1,
                1,
                1,
                8,
            ),
            (0x1000, 0x1000),
        ),
        (
            "1x1 rgba8 mips=9 (1 standalone + 8 tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                1,
                1,
                1,
                9,
            ),
            (0x2000, 0x1000),
        ),
        (
            "1x1 rgba8 mips=10 (2 standalone + 8 tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                1,
                1,
                1,
                10,
            ),
            (0x3000, 0x1000),
        ),
        (
            "1x1 rgba8 mips=23 (15 standalone + 1 tail = 16 tiles at cap)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                1,
                1,
                1,
                23,
            ),
            (0x10000, 0x1000),
        ),
        (
            "1x1 rgba8 mips=24 (16 standalone + 1 tail = 17 tiles -> 64 KiB)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                1,
                1,
                1,
                24,
            ),
            (0x10000, 0x10000),
        ),
        (
            "128x1 1d rgba32f mips=8 (all 8 in tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE1D,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                128,
                1,
                1,
                8,
            ),
            (0x1000, 0x1000),
        ),
        (
            "128x1 1d rgba32f mips=9 (1 standalone + 8 tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE1D,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                128,
                1,
                1,
                9,
            ),
            (0x2000, 0x1000),
        ),
        // Thick 3D `max_mips_in_tail = 5` cap.
        (
            "8x8x8 3d r8 mips=5 (all 5 in tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R8_UNORM,
                8,
                8,
                8,
                5,
            ),
            (0x1000, 0x1000),
        ),
        (
            "8x8x8 3d r8 mips=6 (mip 0 standalone + mips 1..5 tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R8_UNORM,
                8,
                8,
                8,
                6,
            ),
            (0x2000, 0x1000),
        ),
        // Single-mip (`mips=1`) no-tail across 1D/2D/3D.
        (
            "128x1 1d rgba32f mips=1 (no tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE1D,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                128,
                1,
                1,
                1,
            ),
            (0x1000, 0x1000),
        ),
        (
            "256x1 1d rgba32f mips=1 (exact tile, no tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE1D,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                256,
                1,
                1,
                1,
            ),
            (0x1000, 0x1000),
        ),
        (
            "128x64 2d bc5 mips=1 (2 standalone tiles, no tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_BC5_UNORM,
                128,
                64,
                1,
                1,
            ),
            (0x2000, 0x1000),
        ),
        (
            "16x8x32 3d r8 mips=1 (2 standalone tiles, no tail)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R8_UNORM,
                16,
                8,
                32,
                1,
            ),
            (0x2000, 0x1000),
        ),
        // All five GFX10 `BLOCK_4K_3D` shapes (`1, 2, 4, 8, 16` B).
        (
            "3d 1B r8 16x16x16 mips=1 (1 tile)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R8_UNORM,
                16,
                16,
                16,
                1,
            ),
            (0x1000, 0x1000),
        ),
        (
            "3d 2B r16 8x16x16 mips=1 (BLOCK_4K_3D 1 tile)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R16_UNORM,
                8,
                16,
                16,
                1,
            ),
            (0x1000, 0x1000),
        ),
        (
            "3d 2B r16 16x16x8 mips=1 (old D3D12 shape is 2 tiles under BLOCK_4K_3D)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R16_UNORM,
                16,
                16,
                8,
                1,
            ),
            (0x2000, 0x1000),
        ),
        (
            "3d 4B r32 8x16x8 mips=1 (BLOCK_4K_3D 1 tile)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R32_FLOAT,
                8,
                16,
                8,
                1,
            ),
            (0x1000, 0x1000),
        ),
        (
            "3d 4B r32 16x8x8 mips=1 (old D3D12 shape is 2 tiles under BLOCK_4K_3D)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R32_FLOAT,
                16,
                8,
                8,
                1,
            ),
            (0x2000, 0x1000),
        ),
        (
            "3d 8B rgba16 8x8x8 mips=1 (BLOCK_4K_3D 1 tile)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R16G16B16A16_UNORM,
                8,
                8,
                8,
                1,
            ),
            (0x1000, 0x1000),
        ),
        (
            "3d 16B rgba32f 4x8x8 mips=1 (BLOCK_4K_3D 1 tile)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                4,
                8,
                8,
                1,
            ),
            (0x1000, 0x1000),
        ),
        (
            "3d 16B rgba32f 8x8x4 mips=1 (old D3D12 shape is 2 tiles under BLOCK_4K_3D)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                8,
                8,
                4,
                1,
            ),
            (0x2000, 0x1000),
        ),
        // 3D thick height-halving asymmetry (`block_size_log2 = 12`, `12 % 3 == 0`).
        (
            "32x16x16 3d r8 mips=5 (mip 1 16x8x8 enters tail -> 3 tiles)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R8_UNORM,
                32,
                16,
                16,
                5,
            ),
            (0x3000, 0x1000),
        ),
        (
            "16x32x16 3d r8 mips=5 (mip 1 8x16x8 h>8 standalone -> 4 tiles)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R8_UNORM,
                16,
                32,
                16,
                5,
            ),
            (0x4000, 0x1000),
        ),
        // Multi-depth-tile 3D packed tail (`d > tile_d`).
        (
            "16x8x32 3d r8 mips=5 (mip 0 enters tail with d=32 -> 2 tail tiles)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R8_UNORM,
                16,
                8,
                32,
                5,
            ),
            (0x2000, 0x1000),
        ),
        (
            "16x8x32 3d r8 mips=6 (2 base depth groups * (1 standalone + 1 tail) = 4 tiles)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R8_UNORM,
                16,
                8,
                32,
                6,
            ),
            (0x4000, 0x1000),
        ),
        (
            "32x16x64 3d r8 mips=5 (4 base depth groups * (2 standalone + 1 tail) = 12 tiles)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R8_UNORM,
                32,
                16,
                64,
                5,
            ),
            (0xC000, 0x1000),
        ),
        (
            "16x8x256 3d r8 mips=5 (16 depth groups * 1 tail = 16 tiles at cap)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                DXGI_FORMAT_R8_UNORM,
                16,
                8,
                256,
                5,
            ),
            (0x10000, 0x1000),
        ),
    ];

    for (label, rd, expected) in cases {
        assert_eq!(
            resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &rd),
            Some(expected),
            "{label} (xbox)"
        );
        assert_eq!(
            resource_alloc_info_for_desc(&host, DeviceOrigin::Windows, &rd),
            Some(expected),
            "{label} (windows)"
        );
    }

    // 16x8x257 3D R8 mips=5 spans 17 base depth groups (17 * 4 KiB = 0x11000 in `SW_4KB_S`):
    // exceeds the 16-tile small-resource cap on both origins, rounds to 0x20000 at 64 KiB on
    // Xbox GFX10 tiled sizing, and stays at packed 0x10000 on Windows.
    let deep_3d_17_groups = make_tex(
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        DXGI_FORMAT_R8_UNORM,
        16,
        8,
        257,
        5,
    );
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &deep_3d_17_groups),
        Some((0x20000, 0x10000))
    );
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Windows, &deep_3d_17_groups),
        Some((0x10000, 0x10000))
    );

    // Ensure `rd.width > u32::MAX` never truncates to `u32` and sneaks into the 4 KiB mip tail.
    let huge_width = make_tex(
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        (1u64 << 32) + 1,
        1,
        1,
        2,
    );
    assert_eq!(super::sync::small_resource_texture_size(&huge_width), None);
}

#[test]
fn small_resource_4k_matches_gfx10_sw4kbs_surface_layout() {
    use crate::resource::gfx10_swizzle::{Gfx10SwizzleMode, compute_gfx10_surface_layout};
    use crate::types::{
        DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC5_UNORM, DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_R8_UNORM,
        DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R16G16B16A16_UNORM,
        DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT,
    };

    // (label, is_3d, fmt, width_px, height_px, depth_or_array, mips, block_dim, elem_bytes)
    let cases: &[(&str, bool, DXGI_FORMAT, u64, u32, u16, u16, u32, u32)] = &[
        // 2D thin cases
        (
            "2d 128x64 bc5 mips=5",
            false,
            DXGI_FORMAT_BC5_UNORM,
            128,
            64,
            1,
            5,
            4,
            16,
        ),
        (
            "2d 64x128 bc5 mips=5",
            false,
            DXGI_FORMAT_BC5_UNORM,
            64,
            128,
            1,
            5,
            4,
            16,
        ),
        (
            "2d 128x64 bc7 mips=6",
            false,
            DXGI_FORMAT_BC7_UNORM,
            128,
            64,
            1,
            6,
            4,
            16,
        ),
        (
            "2d 256x128 bc7 mips=7",
            false,
            DXGI_FORMAT_BC7_UNORM,
            256,
            128,
            1,
            7,
            4,
            16,
        ),
        (
            "2d 256x128 bc7 mips=7 array=2 (exceeds 16 tiles)",
            false,
            DXGI_FORMAT_BC7_UNORM,
            256,
            128,
            2,
            7,
            4,
            16,
        ),
        (
            "2d 128x64 bc5 mips=5 array=4 (at 16 tiles)",
            false,
            DXGI_FORMAT_BC5_UNORM,
            128,
            64,
            4,
            5,
            4,
            16,
        ),
        (
            "2d 512x64 bc1 mips=8",
            false,
            DXGI_FORMAT_BC1_UNORM,
            512,
            64,
            1,
            8,
            4,
            8,
        ),
        (
            "2d 128x128 bc1 mips=6",
            false,
            DXGI_FORMAT_BC1_UNORM,
            128,
            128,
            1,
            6,
            4,
            8,
        ),
        (
            "2d 128x4 rgba16 mips=8",
            false,
            DXGI_FORMAT_R16G16B16A16_UNORM,
            128,
            4,
            1,
            8,
            1,
            8,
        ),
        (
            "2d 128x4 rgba16 mips=1",
            false,
            DXGI_FORMAT_R16G16B16A16_UNORM,
            128,
            4,
            1,
            1,
            1,
            8,
        ),
        (
            "2d 32x32 rgba8 mips=6",
            false,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            32,
            32,
            1,
            6,
            1,
            4,
        ),
        (
            "2d 16x16 rgba8 mips=5 array=16",
            false,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            16,
            16,
            16,
            5,
            1,
            4,
        ),
        (
            "2d 16x16 rgba8 mips=5 array=17",
            false,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            16,
            16,
            17,
            5,
            1,
            4,
        ),
        (
            "2d 1x1 rgba8 mips=10 (max_mips_in_tail cap)",
            false,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            1,
            1,
            1,
            10,
            1,
            4,
        ),
        (
            "2d 64x64 r8 mips=7",
            false,
            DXGI_FORMAT_R8_UNORM,
            64,
            64,
            1,
            7,
            1,
            1,
        ),
        (
            "2d 128x32 r16 mips=6",
            false,
            DXGI_FORMAT_R16_UNORM,
            128,
            32,
            1,
            6,
            1,
            2,
        ),
        (
            "2d 32x16 rgba32f mips=5",
            false,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            32,
            16,
            1,
            5,
            1,
            16,
        ),
        (
            "2d 16x32 rgba32f mips=5",
            false,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            16,
            32,
            1,
            5,
            1,
            16,
        ),
        (
            "2d 64x64 rgba32f mips=2 (exceeds 16 tiles)",
            false,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            64,
            64,
            1,
            2,
            1,
            16,
        ),
        (
            "2d 64x1024 bc1 mips=5 (>16 tiles: 31 tiles)",
            false,
            DXGI_FORMAT_BC1_UNORM,
            64,
            1024,
            1,
            5,
            4,
            8,
        ),
        (
            "2d 1024x32 bc7 mips=4 (>16 tiles: 30 tiles)",
            false,
            DXGI_FORMAT_BC7_UNORM,
            1024,
            32,
            1,
            4,
            4,
            16,
        ),
        (
            "2d 128x128x6 bc7 mips=6 (>16 tiles: 36 tiles)",
            false,
            DXGI_FORMAT_BC7_UNORM,
            128,
            128,
            6,
            6,
            4,
            16,
        ),
        (
            "2d 256x256x6 bc7 mips=7 (>16 tiles: 132 tiles)",
            false,
            DXGI_FORMAT_BC7_UNORM,
            256,
            256,
            6,
            7,
            4,
            16,
        ),
        // 3D thick `SW_4KB_S` cases (matching `compute_gfx10_surface_layout(..., true, ...)`)
        (
            "3d 16x16x16 r8 mips=5",
            true,
            DXGI_FORMAT_R8_UNORM,
            16,
            16,
            16,
            5,
            1,
            1,
        ),
        (
            "3d 8x8x8 r8 mips=6",
            true,
            DXGI_FORMAT_R8_UNORM,
            8,
            8,
            8,
            6,
            1,
            1,
        ),
        (
            "3d 32x16x16 r8 mips=5",
            true,
            DXGI_FORMAT_R8_UNORM,
            32,
            16,
            16,
            5,
            1,
            1,
        ),
        (
            "3d 16x32x16 r8 mips=5",
            true,
            DXGI_FORMAT_R8_UNORM,
            16,
            32,
            16,
            5,
            1,
            1,
        ),
        (
            "3d 16x8x32 r8 mips=5",
            true,
            DXGI_FORMAT_R8_UNORM,
            16,
            8,
            32,
            5,
            1,
            1,
        ),
        (
            "3d 16x8x32 r8 mips=6 (4 tiles = 0x4000)",
            true,
            DXGI_FORMAT_R8_UNORM,
            16,
            8,
            32,
            6,
            1,
            1,
        ),
        (
            "3d 32x16x64 r8 mips=5 (12 tiles = 0xC000)",
            true,
            DXGI_FORMAT_R8_UNORM,
            32,
            16,
            64,
            5,
            1,
            1,
        ),
        (
            "3d 16x8x256 r8 mips=5 (16 tiles = 0x10000)",
            true,
            DXGI_FORMAT_R8_UNORM,
            16,
            8,
            256,
            5,
            1,
            1,
        ),
        (
            "3d 16x8x257 r8 mips=5 (17 tiles = 0x11000, exceeds small cap)",
            true,
            DXGI_FORMAT_R8_UNORM,
            16,
            8,
            257,
            5,
            1,
            1,
        ),
        (
            "3d 8x16x16 r16 mips=1",
            true,
            DXGI_FORMAT_R16_UNORM,
            8,
            16,
            16,
            1,
            1,
            2,
        ),
        (
            "3d 8x16x8 r32 mips=1",
            true,
            DXGI_FORMAT_R32_FLOAT,
            8,
            16,
            8,
            1,
            1,
            4,
        ),
        (
            "3d 4x8x8 rgba32f mips=1",
            true,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            4,
            8,
            8,
            1,
            1,
            16,
        ),
        (
            "3d 256x32x8 r16f mips=1 (64 tiles = 0x40000, exceeds small cap)",
            true,
            DXGI_FORMAT_R16_FLOAT,
            256,
            32,
            8,
            1,
            1,
            2,
        ),
    ];

    for &(label, is_3d, fmt, w, h, depth_or_array, mips, block_dim, elem_bytes) in cases {
        let mut rd = D3D12_RESOURCE_DESC::texture_2d(fmt, w, h, D3D12_RESOURCE_FLAG_NONE);
        rd.dimension = if is_3d {
            D3D12_RESOURCE_DIMENSION_TEXTURE3D
        } else {
            D3D12_RESOURCE_DIMENSION_TEXTURE2D
        };
        rd.depth_or_array_size = depth_or_array;
        rd.mip_levels = mips;
        rd.alignment = 0x1000;

        let w_el = (w as u32).div_ceil(block_dim);
        let h_el = h.div_ceil(block_dim);
        let surf = compute_gfx10_surface_layout(
            Gfx10SwizzleMode::Sw4KBS,
            is_3d,
            w_el,
            h_el,
            u32::from(depth_or_array),
            u32::from(mips),
            elem_bytes,
        )
        .unwrap_or_else(|| panic!("compute_gfx10_surface_layout returned None for {label}"));

        // Uncapped `gfx10_tiled_texture_size` must match `compute_gfx10_surface_layout` exactly.
        assert_eq!(
            super::sync::gfx10_tiled_texture_size(Gfx10SwizzleMode::Sw4KBS, &rd, None),
            Some(surf.total_size as u64),
            "{label}: uncapped Sw4KBS gfx10 total_size = {:#x}",
            surf.total_size
        );

        let expected_small = if surf.total_size <= 0x10000 {
            Some(surf.total_size as u64)
        } else {
            None
        };
        assert_eq!(
            super::sync::small_resource_texture_size(&rd),
            expected_small,
            "{label}: small_resource_texture_size vs gfx10 total_size = {:#x}",
            surf.total_size
        );
    }
}

#[test]
fn xbox_default_alloc_info_uses_gfx10_tiled_sizing_for_large_and_explicit_swizzle_textures() {
    use crate::resource::gfx10_swizzle::{Gfx10SwizzleMode, compute_gfx10_surface_layout};
    use crate::types::{
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S, D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S,
        DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC5_UNORM, DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_R8_UNORM,
        DXGI_FORMAT_R16_FLOAT,
    };

    let host = MockHost::new();
    let make_tex = |dim: crate::types::D3D12_RESOURCE_DIMENSION,
                    fmt: DXGI_FORMAT,
                    w: u64,
                    h: u32,
                    depth_or_array: u16,
                    mip_levels: u16,
                    layout: u32,
                    alignment: u64,
                    flags: u32| {
        let mut rd = D3D12_RESOURCE_DESC::texture_2d(fmt, w, h, flags);
        rd.dimension = dim;
        rd.depth_or_array_size = depth_or_array;
        rd.mip_levels = mip_levels;
        rd.layout = layout;
        rd.alignment = alignment;
        rd
    };

    // 1. 256x32x8 3D R16_FLOAT mips=1 Layout=SW_4KB_S (0x105) Alignment=0 -> (0x40000, 0x10000).
    let vol_r16f = make_tex(
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        DXGI_FORMAT_R16_FLOAT,
        256,
        32,
        8,
        1,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
        0,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let vol_surf =
        compute_gfx10_surface_layout(Gfx10SwizzleMode::Sw4KBS, true, 256, 32, 8, 1, 2).unwrap();
    assert_eq!(vol_surf.total_size, 0x40000);
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &vol_r16f),
        Some((0x40000, 0x10000))
    );
    // Windows origin stays untouched (host packed 256*32*8*2 = 0x20000).
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Windows, &vol_r16f),
        Some((0x20000, 0x10000))
    );

    // 2. Skinny 2D & 6-face cubemap SW_4KB_S (> 16 tiles) on Xbox.
    let xbox_cases = [
        (
            "64x1024 2d bc1 mips=5 align=0x1000 (31 tiles = 0x1F000 -> 0x20000)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_BC1_UNORM,
                64,
                1024,
                1,
                5,
                D3D12_TEXTURE_LAYOUT_UNKNOWN,
                0x1000,
                D3D12_RESOURCE_FLAG_NONE,
            ),
            (0x20000, 0x10000),
        ),
        (
            "1024x32 2d bc7 mips=4 align=0x1000 (30 tiles = 0x1E000 -> 0x20000)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_BC7_UNORM,
                1024,
                32,
                1,
                4,
                D3D12_TEXTURE_LAYOUT_UNKNOWN,
                0x1000,
                D3D12_RESOURCE_FLAG_NONE,
            ),
            (0x20000, 0x10000),
        ),
        (
            "128x128x6 2d array bc7 mips=6 align=0 (36 tiles = 0x24000 -> 0x30000)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_BC7_UNORM,
                128,
                128,
                6,
                6,
                D3D12_TEXTURE_LAYOUT_UNKNOWN,
                0,
                D3D12_RESOURCE_FLAG_NONE,
            ),
            (0x30000, 0x10000),
        ),
        (
            "256x256x6 2d array bc7 mips=7 align=0 (132 tiles = 0x84000 -> 0x90000)",
            make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_BC7_UNORM,
                256,
                256,
                6,
                7,
                D3D12_TEXTURE_LAYOUT_UNKNOWN,
                0,
                D3D12_RESOURCE_FLAG_NONE,
            ),
            (0x90000, 0x10000),
        ),
    ];
    for (label, rd, expected) in xbox_cases {
        assert_eq!(
            resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &rd),
            Some(expected),
            "{label}"
        );
    }

    // 3. Explicit `SW_64KB_S` (0x109) 2D and 3D matching `compute_gfx10_surface_layout`.
    let bc5_64k = make_tex(
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        DXGI_FORMAT_BC5_UNORM,
        2048,
        1024,
        1,
        9,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S,
        0,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let bc5_64k_surf = compute_gfx10_surface_layout(
        Gfx10SwizzleMode::Sw64KBS,
        false,
        2048 / 4,
        1024 / 4,
        1,
        9,
        16,
    )
    .unwrap();
    assert_eq!(bc5_64k_surf.total_size, 0x2C0000);
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &bc5_64k),
        Some((0x2C0000, 0x10000))
    );

    for (label, w, h, d, mips, expected_bytes) in [
        (
            "32x16x64 r8 mips=5 SW_64KB_S",
            32u64,
            16u32,
            64u16,
            5u16,
            0x20000u64,
        ),
        ("128x32x64 r8 mips=5 SW_64KB_S", 128, 32, 64, 5, 0x80000),
    ] {
        let rd = make_tex(
            D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            DXGI_FORMAT_R8_UNORM,
            w,
            h,
            d,
            mips,
            D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S,
            0,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let surf = compute_gfx10_surface_layout(
            Gfx10SwizzleMode::Sw64KBS,
            true,
            w as u32,
            h,
            u32::from(d),
            u32::from(mips),
            1,
        )
        .unwrap();
        assert_eq!(surf.total_size as u64, expected_bytes, "{label} (gfx10)");
        assert_eq!(
            super::sync::gfx10_tiled_texture_size(Gfx10SwizzleMode::Sw64KBS, &rd, None),
            Some(expected_bytes),
            "{label} (helper)"
        );
        assert_eq!(
            resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &rd),
            Some((expected_bytes, 0x10000)),
            "{label} (xbox)"
        );
    }

    // 4. Micro-tiled `SW_256B_S` (0x101): 2D matches `compute_gfx10_surface_layout`, 3D falls back
    // cleanly to `estimate_texture_size`.
    let micro_2d = make_tex(
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        256,
        256,
        1,
        2,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S,
        0,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let micro_surf =
        compute_gfx10_surface_layout(Gfx10SwizzleMode::Sw256BS, false, 256, 256, 1, 2, 4).unwrap();
    assert_eq!(
        super::sync::gfx10_tiled_texture_size(Gfx10SwizzleMode::Sw256BS, &micro_2d, None),
        Some(micro_surf.total_size as u64)
    );
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &micro_2d),
        Some((
            (micro_surf.total_size as u64).next_multiple_of(0x10000),
            0x10000
        ))
    );
    let micro_3d = make_tex(
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        DXGI_FORMAT_R8_UNORM,
        16,
        16,
        16,
        1,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S,
        0,
        D3D12_RESOURCE_FLAG_NONE,
    );
    assert_eq!(
        super::sync::gfx10_tiled_texture_size(Gfx10SwizzleMode::Sw256BS, &micro_3d, None),
        None
    );
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &micro_3d),
        Some((0x10000, 0x10000))
    );

    // 5. Crafted extreme `mip_levels = u16::MAX` still bypasses GFX10 tiled sizing and falls back
    // cleanly to `estimate_texture_size` -> (0x40000, 0x10000).
    let extreme = make_tex(
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        1,
        1,
        u16::MAX,
        D3D12_TEXTURE_LAYOUT_UNKNOWN,
        0,
        D3D12_RESOURCE_FLAG_NONE,
    );
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &extreme),
        Some((0x40000, 0x10000))
    );

    // 6. RT, DS, MSAA, and linear textures remain on `estimate_texture_size` on Xbox.
    // `64x32` array=6 RGBA8 mips=6 occupies 24 SW_4KB_S tiles (0x18000 -> 0x20000) when non-RT/DS,
    // while packed `estimate_texture_size` is 65,520 <= 0x10000 -> 0x10000.
    let tiled_non_rt = make_tex(
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        64,
        32,
        6,
        6,
        D3D12_TEXTURE_LAYOUT_UNKNOWN,
        0,
        D3D12_RESOURCE_FLAG_NONE,
    );
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &tiled_non_rt),
        Some((0x20000, 0x10000))
    );
    let mut rt_tex = tiled_non_rt;
    rt_tex.flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &rt_tex),
        Some((0x10000, 0x10000))
    );
    let mut ds_tex = tiled_non_rt;
    ds_tex.flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &ds_tex),
        Some((0x10000, 0x10000))
    );
    let mut msaa_tex = make_tex(
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        16,
        17,
        1,
        D3D12_TEXTURE_LAYOUT_UNKNOWN,
        0,
        D3D12_RESOURCE_FLAG_NONE,
    );
    msaa_tex.sample_desc.count = 4;
    // 17 * 16 * 16 * 4 * 4 = 69,632 -> 0x20000 via estimate_texture_size; verify 16x16 array=15
    // stays at 15 * 4096 = 61,440 -> 0x10000 (not 15 tiles inflated or misaligned).
    msaa_tex.depth_or_array_size = 15;
    assert_eq!(
        resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &msaa_tex),
        Some((0x10000, 0x10000))
    );
    for lin_layout in [
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    ] {
        let mut lin_tex = make_tex(
            D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            DXGI_FORMAT_R16_FLOAT,
            256,
            32,
            8,
            1,
            lin_layout,
            0,
            D3D12_RESOURCE_FLAG_NONE,
        );
        // 256*2 = 512 (pitch-aligned) * 32 * 8 = 0x20000 (not SW_4KB_S 0x40000).
        assert_eq!(
            resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &lin_tex),
            Some((0x20000, 0x10000))
        );
        lin_tex.alignment = 0x1000;
        assert_eq!(
            resource_alloc_info_for_desc(&host, DeviceOrigin::Xbox, &lin_tex),
            Some((0x20000, 0x10000))
        );
    }
}

fn test_build_dxbc_sig_v1(entries: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
    let count = entries.len();
    let header_size = 8 + count * 32;
    let mut names = Vec::new();
    let mut offs = Vec::new();
    for &(name, ..) in entries {
        offs.push((header_size + names.len()) as u32);
        names.extend_from_slice(name.as_bytes());
        names.push(0);
    }
    let mut out = Vec::with_capacity(header_size + names.len());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    for (i, &(_, sem_idx, sys_val, comp_type, reg, mask)) in entries.iter().enumerate() {
        out.extend_from_slice(&0u32.to_le_bytes()); // stream
        out.extend_from_slice(&offs[i].to_le_bytes());
        out.extend_from_slice(&sem_idx.to_le_bytes());
        out.extend_from_slice(&sys_val.to_le_bytes());
        out.extend_from_slice(&comp_type.to_le_bytes());
        out.extend_from_slice(&reg.to_le_bytes());
        out.extend_from_slice(&[mask, mask, 0, 0]);
        out.extend_from_slice(&0u32.to_le_bytes()); // min_precision
    }
    out.extend_from_slice(&names);
    out
}

fn test_build_dxbc_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header = 32 + chunks.len() * 4;
    let mut body = Vec::new();
    let mut offsets = Vec::new();
    for &(tag, data) in chunks {
        offsets.push((header + body.len()) as u32);
        body.extend_from_slice(tag);
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
    }
    let total = (header + body.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&total.to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&body);
    out
}

fn test_build_shex(stage: u32, body: &[u32]) -> Vec<u8> {
    let len = (2 + body.len()) as u32;
    let mut words = Vec::with_capacity(len as usize);
    words.push((stage << 16) | (5 << 4));
    words.push(len);
    words.extend_from_slice(body);
    words.into_iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn test_sm_inst(op: u32, flags: u32, operands: &[u32]) -> Vec<u32> {
    let len = 1 + operands.len() as u32;
    let mut out = Vec::with_capacity(len as usize);
    out.push(op | flags | (len << 24));
    out.extend_from_slice(operands);
    out
}

#[test]
fn input_layout_matches_swapped_isg1_semantics_and_preserves_offsets() {
    use super::pipelines::collect_vs_input_semantics;
    use super::pipelines::resolve_vertex_input_layout;
    use crate::types::{
        D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_ELEMENT_DESC, DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT,
    };
    use gantry_host_api::pipeline::{VertexElement, VertexFormat};

    let isg1 = test_build_dxbc_sig_v1(&[
        ("POSITION", 0, 0, 3, 0, 0x7),
        ("TEXCOORD", 0, 0, 3, 1, 0x3),
        ("COLOR", 0, 0, 3, 2, 0xF),
        ("SV_VertexID", 0, 6, 1, 3, 0x1),
    ]);
    let vs_dxbc = test_build_dxbc_container(&[(b"ISG1", &isg1)]);
    assert_eq!(
        collect_vs_input_semantics(&vs_dxbc),
        vec![
            ("POSITION".to_string(), 0, 0),
            ("TEXCOORD".to_string(), 0, 1),
            ("COLOR".to_string(), 0, 2),
        ]
    );

    let elems = [
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"POSITION".as_ptr().cast(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"COLOR".as_ptr().cast(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: D3D12_APPEND_ALIGNED_ELEMENT,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"TEXCOORD".as_ptr().cast(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: D3D12_APPEND_ALIGNED_ELEMENT,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    let built = unsafe { resolve_vertex_input_layout(&elems, &vs_dxbc) }.expect("resolved");
    assert_eq!(
        built.vertices,
        vec![
            VertexElement::new(0, 0, 0, VertexFormat::Float32x3),
            VertexElement::new(2, 0, 12, VertexFormat::Float32x4),
            VertexElement::new(1, 0, 28, VertexFormat::Float32x2),
        ]
    );
    assert!(built.per_instance_slots.is_empty());
}

#[test]
fn input_layout_case_insensitive_and_semantic_index_matching() {
    use super::pipelines::resolve_vertex_input_layout;
    use crate::types::{
        D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_ELEMENT_DESC, DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32G32B32_FLOAT,
    };
    use gantry_host_api::pipeline::{VertexElement, VertexFormat};

    let isg1 = test_build_dxbc_sig_v1(&[
        ("POSITION", 0, 0, 3, 0, 0x7),
        ("TEXCOORD", 1, 0, 3, 4, 0x3),
        ("TEXCOORD", 0, 0, 3, 2, 0x3),
    ]);
    let vs_dxbc = test_build_dxbc_container(&[(b"ISG1", &isg1)]);

    let elems = [
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"position".as_ptr().cast(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"texcoord".as_ptr().cast(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: D3D12_APPEND_ALIGNED_ELEMENT,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"TeXcOoRd".as_ptr().cast(),
            semantic_index: 1,
            format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 1,
            aligned_byte_offset: 0,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
    ];
    let built = unsafe { resolve_vertex_input_layout(&elems, &vs_dxbc) }.expect("resolved");
    assert_eq!(
        built.vertices,
        vec![
            VertexElement::new(0, 0, 0, VertexFormat::Float32x3),
            VertexElement::new(2, 0, 12, VertexFormat::Float32x2),
            VertexElement::new(4, 1, 0, VertexFormat::Float32x2),
        ]
    );
    assert_eq!(built.per_instance_slots, vec![1]);
}

#[test]
fn input_layout_superset_omits_unused_element_and_advances_append_offset() {
    use super::pipelines::resolve_vertex_input_layout;
    use crate::types::{
        D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_ELEMENT_DESC, DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT,
    };
    use gantry_host_api::pipeline::{VertexElement, VertexFormat};

    let isg1 = test_build_dxbc_sig_v1(&[
        ("POSITION", 0, 0, 3, 0, 0x7),
        ("TEXCOORD", 0, 0, 3, 1, 0x3),
        ("SV_InstanceID", 0, 0, 1, 2, 0x1),
        ("SV_PrimitiveID", 0, 0, 1, 3, 0x1),
    ]);
    let vs_dxbc = test_build_dxbc_container(&[(b"ISG1", &isg1)]);

    let elems = [
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"POSITION".as_ptr().cast(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32_FLOAT, // 12 bytes -> offset 0
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"NORMAL".as_ptr().cast(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32A32_FLOAT, // 16 bytes -> offset 12 (unused by VS)
            input_slot: 0,
            aligned_byte_offset: D3D12_APPEND_ALIGNED_ELEMENT,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"TEXCOORD".as_ptr().cast(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32_FLOAT, // 8 bytes -> offset 28
            input_slot: 0,
            aligned_byte_offset: D3D12_APPEND_ALIGNED_ELEMENT,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    let built = unsafe { resolve_vertex_input_layout(&elems, &vs_dxbc) }.expect("resolved");
    assert_eq!(
        built.vertices,
        vec![
            VertexElement::new(0, 0, 0, VertexFormat::Float32x3),
            VertexElement::new(1, 0, 28, VertexFormat::Float32x2),
        ]
    );
    assert_eq!(built.per_instance_slots, vec![0]);

    // An unused middle element with an unsupported format must still fail validation.
    let mut bad_unused = elems;
    bad_unused[1].format = u32::MAX;
    assert_eq!(
        unsafe { resolve_vertex_input_layout(&bad_unused, &vs_dxbc) },
        Err("unsupported_vertex_format")
    );
}

#[test]
fn input_layout_rejects_bad_semantic_duplicate_and_offset_overflow_and_allows_partial_isg1() {
    use super::pipelines::{
        MAX_INPUT_SEMANTIC_NAME_LEN, read_input_semantic_name, resolve_vertex_input_layout,
    };
    use crate::types::{
        D3D12_INPUT_ELEMENT_DESC, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT,
    };
    use gantry_host_api::pipeline::{VertexElement, VertexFormat};

    assert_eq!(
        unsafe { read_input_semantic_name(std::ptr::null()) },
        Err("invalid_input_semantic")
    );
    let overlong = vec![b'A'; MAX_INPUT_SEMANTIC_NAME_LEN + 1];
    assert_eq!(
        unsafe { read_input_semantic_name(overlong.as_ptr()) },
        Err("invalid_input_semantic")
    );
    let exact_max = [vec![b'B'; MAX_INPUT_SEMANTIC_NAME_LEN], vec![0]].concat();
    assert_eq!(
        unsafe { read_input_semantic_name(exact_max.as_ptr()) }
            .expect("max len")
            .len(),
        MAX_INPUT_SEMANTIC_NAME_LEN
    );
    let non_utf8 = [0xFFu8, 0xFE, 0];
    assert_eq!(
        unsafe { read_input_semantic_name(non_utf8.as_ptr()) },
        Err("invalid_input_semantic")
    );

    let isg1 = test_build_dxbc_sig_v1(&[("POSITION", 0, 0, 3, 0, 0x7), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let vs_dxbc = test_build_dxbc_container(&[(b"ISG1", &isg1)]);

    // Null semantic_name when ISG1 matching is active.
    let null_sem = [D3D12_INPUT_ELEMENT_DESC {
        semantic_name: std::ptr::null(),
        semantic_index: 0,
        format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];
    assert_eq!(
        unsafe { resolve_vertex_input_layout(&null_sem, &vs_dxbc) },
        Err("invalid_input_semantic")
    );

    // Duplicate matched semantic -> duplicate_vertex_location.
    let dup_sem = [
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"POSITION".as_ptr().cast(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"position".as_ptr().cast(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 12,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    assert_eq!(
        unsafe { resolve_vertex_input_layout(&dup_sem, &vs_dxbc) },
        Err("duplicate_vertex_location")
    );

    // Partial layout omitting an unused/unread ISG1 input succeeds with only matched attributes.
    let partial_layout = [D3D12_INPUT_ELEMENT_DESC {
        semantic_name: c"COLOR".as_ptr().cast(),
        semantic_index: 0,
        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];
    let partial = unsafe { resolve_vertex_input_layout(&partial_layout, &vs_dxbc) }
        .expect("partial layout omitting unused ISG1 entry should succeed");
    assert_eq!(
        partial.vertices,
        vec![VertexElement::new(1, 0, 0, VertexFormat::Float32x4)]
    );

    // Offset overflow -> invalid_vertex_offset.
    let overflow = [D3D12_INPUT_ELEMENT_DESC {
        semantic_name: c"POSITION".as_ptr().cast(),
        semantic_index: 0,
        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: u32::MAX - 4,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];
    assert_eq!(
        unsafe { resolve_vertex_input_layout(&overflow, &vs_dxbc) },
        Err("invalid_vertex_offset")
    );
}

#[test]
fn input_layout_raw_spirv_and_sv_only_fallback_use_positional_locations() {
    use super::pipelines::resolve_vertex_input_layout;
    use crate::types::{
        D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_ELEMENT_DESC, DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32G32B32_FLOAT,
    };
    use gantry_host_api::pipeline::{VertexElement, VertexFormat};

    let spirv_words: [u32; 5] = [crate::shader::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
    let spirv_bytes: Vec<u8> = spirv_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sv_only_isg1 = test_build_dxbc_sig_v1(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let sv_only_dxbc = test_build_dxbc_container(&[(b"ISG1", &sv_only_isg1)]);

    let elems = [
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: std::ptr::null(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"TEXCOORD".as_ptr().cast(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: D3D12_APPEND_ALIGNED_ELEMENT,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    let expected = vec![
        VertexElement::new(0, 0, 0, VertexFormat::Float32x3),
        VertexElement::new(1, 0, 12, VertexFormat::Float32x2),
    ];
    for vs in [spirv_bytes.as_slice(), sv_only_dxbc.as_slice()] {
        let built = unsafe { resolve_vertex_input_layout(&elems, vs) }.expect("fallback");
        assert_eq!(built.vertices, expected);
    }
}

#[test]
fn create_graphics_pso_wires_isg1_vertex_locations_and_rejects_null_semantic() {
    use crate::com::IID_ID3D12PIPELINE_STATE;
    use crate::pipeline::PipelineKind;
    use crate::types::{
        D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_ELEMENT_DESC, D3D12_INPUT_LAYOUT_DESC,
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_SHADER_BYTECODE, DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT,
    };
    use gantry_host_api::pipeline::{VertexElement, VertexFormat};

    let op_v = |idx: u32| -> [u32; 2] { [2 | (0xF << 4) | (1 << 12) | (1 << 20), idx] };
    let op_o = |idx: u32| -> [u32; 2] { [2 | (0xF << 4) | (2 << 12) | (1 << 20), idx] };
    let op_v_swiz =
        |idx: u32| -> [u32; 2] { [2 | (1 << 2) | (0xE4 << 4) | (1 << 12) | (1 << 20), idx] };
    let mut vs_body = Vec::new();
    vs_body.extend(test_sm_inst(0x5F, 0, &op_v(0)));
    vs_body.extend(test_sm_inst(0x5F, 0, &op_v(1)));
    vs_body.extend(test_sm_inst(0x5F, 0, &op_v(2)));
    vs_body.extend(test_sm_inst(0x67, 0, &[op_o(0)[0], op_o(0)[1], 1]));
    vs_body.extend(test_sm_inst(
        0x36,
        0,
        &[op_o(0)[0], op_o(0)[1], op_v_swiz(0)[0], op_v_swiz(0)[1]],
    ));
    vs_body.extend(test_sm_inst(0x3E, 0, &[]));
    let vs_isg1 = test_build_dxbc_sig_v1(&[
        ("POSITION", 0, 0, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0xF),
        ("COLOR", 0, 0, 3, 2, 0xF),
    ]);
    let vs_osg1 = test_build_dxbc_sig_v1(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    let vs_dxbc = test_build_dxbc_container(&[
        (b"ISG1", &vs_isg1),
        (b"OSG1", &vs_osg1),
        (b"SHEX", &test_build_shex(1, &vs_body)),
    ]);

    let mut ps_body = Vec::new();
    ps_body.extend(test_sm_inst(0x65, 0, &op_o(0)));
    ps_body.extend(test_sm_inst(
        0x36,
        0,
        &[
            op_o(0)[0],
            op_o(0)[1],
            2 | (1 << 2) | (0xE4 << 4) | (4 << 12),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
        ],
    ));
    ps_body.extend(test_sm_inst(0x3E, 0, &[]));
    let ps_osg1 = test_build_dxbc_sig_v1(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let ps_dxbc = test_build_dxbc_container(&[
        (b"ISG1", &test_build_dxbc_sig_v1(&[])),
        (b"OSG1", &ps_osg1),
        (b"SHEX", &test_build_shex(0, &ps_body)),
    ]);

    let _milestone_guard = GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let dyn_host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(Arc::clone(&dyn_host));
    let rs_id = dyn_host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let rs = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());

    let elems = [
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"POSITION".as_ptr().cast(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"COLOR".as_ptr().cast(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: D3D12_APPEND_ALIGNED_ELEMENT,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"TEXCOORD".as_ptr().cast(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: D3D12_APPEND_ALIGNED_ELEMENT,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    let mut desc: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
    desc.root_signature = rs.as_ptr() as *mut c_void;
    desc.vs = D3D12_SHADER_BYTECODE {
        shader_bytecode: vs_dxbc.as_ptr() as *const c_void,
        byte_length: vs_dxbc.len(),
    };
    desc.ps = D3D12_SHADER_BYTECODE {
        shader_bytecode: ps_dxbc.as_ptr() as *const c_void,
        byte_length: ps_dxbc.len(),
    };
    desc.input_layout = D3D12_INPUT_LAYOUT_DESC {
        input_element_descs: elems.as_ptr(),
        num_elements: elems.len() as u32,
    };
    desc.num_render_targets = 1;
    desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    desc.sample_desc = DXGI_SAMPLE_DESC {
        count: 1,
        quality: 0,
    };

    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        dev_create_graphics_pipeline_state(
            dev.as_ptr() as *mut c_void,
            &desc,
            &IID_ID3D12PIPELINE_STATE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    let pso = unsafe { ComPtr::from_raw_owned(out as *mut ID3D12PipelineState) };
    let PipelineKind::Graphics(tmpl) = &pso.state.kind else {
        panic!("expected graphics pipeline");
    };
    assert_eq!(
        tmpl.vertices,
        vec![
            VertexElement::new(0, 0, 0, VertexFormat::Float32x3),
            VertexElement::new(2, 0, 12, VertexFormat::Float32x4),
            VertexElement::new(1, 0, 28, VertexFormat::Float32x2),
        ]
    );
    drop(pso);

    // Null semantic_name with active ISG1 returns E_INVALIDARG.
    let mut bad_elems = elems;
    bad_elems[0].semantic_name = std::ptr::null();
    let mut bad_desc = desc;
    bad_desc.input_layout = D3D12_INPUT_LAYOUT_DESC {
        input_element_descs: bad_elems.as_ptr(),
        num_elements: bad_elems.len() as u32,
    };
    let mut bad_out: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_create_graphics_pipeline_state(
                dev.as_ptr() as *mut c_void,
                &bad_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut bad_out,
            )
        },
        E_INVALIDARG
    );
    assert!(bad_out.is_null());

    // Raw SPIR-V preserves positional fallback indices through CreateGraphicsPipelineState.
    let spirv_words: [u32; 5] = [crate::shader::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
    let spirv_bytes: Vec<u8> = spirv_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut spv_desc = desc;
    spv_desc.vs = D3D12_SHADER_BYTECODE {
        shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
        byte_length: spirv_bytes.len(),
    };
    spv_desc.ps = D3D12_SHADER_BYTECODE {
        shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
        byte_length: spirv_bytes.len(),
    };
    let mut spv_out: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_create_graphics_pipeline_state(
                dev.as_ptr() as *mut c_void,
                &spv_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut spv_out,
            )
        },
        S_OK
    );
    let spv_pso = unsafe { ComPtr::from_raw_owned(spv_out as *mut ID3D12PipelineState) };
    let PipelineKind::Graphics(spv_tmpl) = &spv_pso.state.kind else {
        panic!("expected graphics pipeline");
    };
    assert_eq!(
        spv_tmpl.vertices,
        vec![
            VertexElement::new(0, 0, 0, VertexFormat::Float32x3),
            VertexElement::new(1, 0, 12, VertexFormat::Float32x4),
            VertexElement::new(2, 0, 28, VertexFormat::Float32x2),
        ]
    );
}

#[test]
fn buffer_srv_uav_typed_element_sizing_clamping_and_oob_null_views() {
    use crate::heap::{CpuDescriptorSlot, DESCRIPTOR_HANDLE_INCREMENT};
    use crate::resource::{ResourceHandle, new_resource, new_resource_with_aliased_host_import};
    use crate::types::{
        D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC,
        D3D12_SRV_DIMENSION_BUFFER, D3D12_UAV_DIMENSION_BUFFER, D3D12_UNORDERED_ACCESS_VIEW_DESC,
        DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16_UINT,
        DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_UNKNOWN,
    };
    use gantry_host_api::descriptor::{BufferView, Descriptor};
    use gantry_host_api::resource::{BufferDesc, BufferUsage, Format, MemoryClass};

    // Custom host wrapper allowing selective zero `buffer_address` to exercise the Xbox UMA
    // auto-import fallback (`Ok((addr, rem))`) branch directly.
    struct ZeroAddrFallbackHost {
        inner: MockHost,
        zero_addr_buf: Mutex<Option<BufferId>>,
    }

    impl ZeroAddrFallbackHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                zero_addr_buf: Mutex::new(None),
            }
        }
    }

    impl HostGpu for ZeroAddrFallbackHost {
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
            if *self.zero_addr_buf.lock().unwrap() == Some(buffer) {
                return Ok(0);
            }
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

    let host_impl = Arc::new(ZeroAddrFallbackHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let dvt = unsafe { &*dev.vtbl };

    // Create a 32-slot CBV/SRV/UAV descriptor heap.
    use crate::com::IID_ID3D12DESCRIPTOR_HEAP;
    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 32,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        node_mask: 0,
    };
    let mut heap_raw: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_descriptor_heap)(
                dev.as_void_ptr(),
                &heap_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut heap_raw,
            )
        },
        S_OK
    );
    let heap = unsafe { ComPtr::from_raw_owned(heap_raw as *mut ID3D12DescriptorHeap) };
    let heap_vtbl = unsafe { &*heap.vtbl };
    let base_cpu = unsafe { (heap_vtbl.get_cpu_handle)(heap.as_void_ptr()) };
    let cpu = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: base_cpu.ptr + slot * DESCRIPTOR_HANDLE_INCREMENT,
    };
    let read_bv = |slot: usize| -> BufferView {
        let resolved = dev
            .state
            .descriptors
            .resolve_cpu_handle(cpu(slot))
            .expect("resolve slot");
        let guard = resolved.entry.slots.read().unwrap();
        match guard[resolved.slot as usize] {
            CpuDescriptorSlot::Shader(Descriptor::Buffer(bv)) => bv,
            other => panic!("expected Buffer descriptor in slot {slot}, got {other:?}"),
        }
    };

    // 1. Committed 64-byte buffer: verify 1-byte (`R8Uint`, `R8Unorm`) and 2-byte
    //    (`R16Uint`, `R16Float`) typed buffer SRVs use element byte size (NOT hardcoded 4) and
    //    preserve `format: Some(...)`.
    let buf64_id = host
        .create_buffer(&BufferDesc::new(
            64,
            BufferUsage {
                shader_read: true,
                unordered_access: true,
                ..BufferUsage::NONE
            },
        ))
        .expect("buf64");
    let buf64_addr = host.buffer_address(buf64_id).expect("buf64 addr");
    let buf64 = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(buf64_id),
        D3D12_RESOURCE_DESC::buffer(64, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        buf64_addr,
        &dev.state.upload_tracker,
    );

    let srv_r8_uint = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R8_UINT,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 3,
        num_elements_or_mips: 16,
        structure_byte_stride: 0,
    };
    let srv_r8_unorm = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 0,
        num_elements_or_mips: 64,
        structure_byte_stride: 0,
    };
    let srv_r16_uint = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R16_UINT,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 5,
        num_elements_or_mips: 10,
        structure_byte_stride: 0,
    };
    let srv_r16_float = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R16_FLOAT,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 1,
        num_elements_or_mips: 100, // 200 bytes requested -> clamped to 64 - 2 = 62 bytes
        structure_byte_stride: 0,
    };
    let srv_raw_clamped = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R32_TYPELESS,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 4,   // offset = 16
        num_elements_or_mips: 100, // requested 400 -> clamped to 48
        structure_byte_stride: 0,
    };
    let srv_struct_floor = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 1,  // offset = 24
        num_elements_or_mips: 10, // requested 240 -> remaining 40, floored to 24 (1 whole element)
        structure_byte_stride: 24,
    };
    let uav_r16_clamped = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R16_UINT,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 2,    // offset = 4
        num_elements_or_plane: 100, // requested 200 -> clamped to 60
        structure_byte_stride: 0,
    };

    unsafe {
        (dvt.create_shader_resource_view)(
            dev.as_void_ptr(),
            buf64.as_void_ptr(),
            &srv_r8_uint,
            cpu(0),
        );
        (dvt.create_shader_resource_view)(
            dev.as_void_ptr(),
            buf64.as_void_ptr(),
            &srv_r8_unorm,
            cpu(1),
        );
        (dvt.create_shader_resource_view)(
            dev.as_void_ptr(),
            buf64.as_void_ptr(),
            &srv_r16_uint,
            cpu(2),
        );
        (dvt.create_shader_resource_view)(
            dev.as_void_ptr(),
            buf64.as_void_ptr(),
            &srv_r16_float,
            cpu(3),
        );
        (dvt.create_shader_resource_view)(
            dev.as_void_ptr(),
            buf64.as_void_ptr(),
            &srv_raw_clamped,
            cpu(4),
        );
        (dvt.create_shader_resource_view)(
            dev.as_void_ptr(),
            buf64.as_void_ptr(),
            &srv_struct_floor,
            cpu(5),
        );
        (dvt.create_unordered_access_view)(
            dev.as_void_ptr(),
            buf64.as_void_ptr(),
            std::ptr::null_mut(),
            &uav_r16_clamped,
            cpu(6),
        );
    }

    assert_eq!(
        read_bv(0),
        BufferView {
            address: buf64_addr + 3,
            size: 16,
            stride: 0,
            format: Some(Format::R8Uint),
        }
    );
    assert_eq!(
        read_bv(1),
        BufferView {
            address: buf64_addr,
            size: 64,
            stride: 0,
            format: Some(Format::R8Unorm),
        }
    );
    assert_eq!(
        read_bv(2),
        BufferView {
            address: buf64_addr + 10,
            size: 20,
            stride: 0,
            format: Some(Format::R16Uint),
        }
    );
    assert_eq!(
        read_bv(3),
        BufferView {
            address: buf64_addr + 2,
            size: 62,
            stride: 0,
            format: Some(Format::R16Float),
        }
    );
    assert_eq!(read_bv(4), BufferView::raw(buf64_addr + 16, 48));
    assert_eq!(read_bv(5), BufferView::structured(buf64_addr + 24, 24, 24));
    assert_eq!(
        read_bv(6),
        BufferView {
            address: buf64_addr + 4,
            size: 60,
            stride: 0,
            format: Some(Format::R16Uint),
        }
    );

    // 2. OOB `offset >= avail` and `clamped_size == 0` MUST overwrite existing slots with
    //    `BufferView::raw(0, 0)` (not silently skip writing the slot).
    let srv_oob = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R8_UINT,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 64, // offset == avail
        num_elements_or_mips: 8,
        structure_byte_stride: 0,
    };
    let uav_oob = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32_UINT,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 16, // offset == 64 == avail
        num_elements_or_plane: 4,
        structure_byte_stride: 0,
    };
    let srv_zero_count = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R16_UINT,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 0,
        num_elements_or_mips: 0,
        structure_byte_stride: 0,
    };
    unsafe {
        // Pre-populate slots 7, 8, 9 with valid non-null views, then overwrite with OOB/zero views.
        (dvt.create_shader_resource_view)(
            dev.as_void_ptr(),
            buf64.as_void_ptr(),
            &srv_r8_unorm,
            cpu(7),
        );
        (dvt.create_shader_resource_view)(
            dev.as_void_ptr(),
            buf64.as_void_ptr(),
            &srv_r8_unorm,
            cpu(8),
        );
        (dvt.create_shader_resource_view)(
            dev.as_void_ptr(),
            buf64.as_void_ptr(),
            &srv_r8_unorm,
            cpu(9),
        );
        assert_ne!(read_bv(7), BufferView::raw(0, 0));
        assert_ne!(read_bv(8), BufferView::raw(0, 0));
        assert_ne!(read_bv(9), BufferView::raw(0, 0));

        (dvt.create_shader_resource_view)(dev.as_void_ptr(), buf64.as_void_ptr(), &srv_oob, cpu(7));
        (dvt.create_unordered_access_view)(
            dev.as_void_ptr(),
            buf64.as_void_ptr(),
            std::ptr::null_mut(),
            &uav_oob,
            cpu(8),
        );
        (dvt.create_shader_resource_view)(
            dev.as_void_ptr(),
            buf64.as_void_ptr(),
            &srv_zero_count,
            cpu(9),
        );
    }
    assert_eq!(read_bv(7), BufferView::raw(0, 0));
    assert_eq!(read_bv(8), BufferView::raw(0, 0));
    assert_eq!(read_bv(9), BufferView::raw(0, 0));

    // 3. Aliased host buffer (`host_buffer_offset = 0x100 > desc.width = 48` inside a 512-byte
    //    slab): `desc.width` is already this resource's own byte span from `host_buffer_offset()`,
    //    so `avail = 48` (NOT `48 - 0x100 = 0`), while `host_rem` also caps if slab is shorter.
    let slab_id = host
        .create_buffer(&BufferDesc::new(
            512,
            BufferUsage {
                shader_read: true,
                unordered_access: true,
                ..BufferUsage::NONE
            },
        ))
        .expect("slab");
    let slab_addr = host.buffer_address(slab_id).expect("slab addr");
    let aliased = new_resource_with_aliased_host_import(
        Arc::clone(&host),
        ResourceHandle::Buffer(slab_id),
        0x100,
        D3D12_RESOURCE_DESC::buffer(48, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        0x7000_0000,
        &dev.state.upload_tracker,
        0x1000,
        Arc::new(()) as Arc<dyn std::any::Any + Send + Sync>,
    );
    let aliased_oversized_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R8_UINT,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 8,
        num_elements_or_mips: 128, // clamped to 48 - 8 = 40
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_shader_resource_view)(
            dev.as_void_ptr(),
            aliased.as_void_ptr(),
            &aliased_oversized_srv,
            cpu(10),
        );
    }
    assert_eq!(
        read_bv(10),
        BufferView {
            address: slab_addr + 0x100 + 8,
            size: 40,
            stride: 0,
            format: Some(Format::R8Uint),
        }
    );

    // 4. Xbox auto-import `Ok((addr, rem))` branch: intersects `rem` with `desc.width` for BOTH
    //    SRV and UAV, and writes null `BufferView::raw(0, 0)` when `offset >= avail`.
    let backing_buf = host
        .create_buffer(&BufferDesc::new(
            128,
            BufferUsage {
                shader_read: true,
                unordered_access: true,
                ..BufferUsage::NONE
            },
        ))
        .expect("backing");
    let backing_addr = host.buffer_address(backing_buf).expect("backing addr");
    let guest_base_va = 0x0000_0030_0000_0000u64;
    // Register `[guest_base_va .. guest_base_va + 128)`, then place a resource at `+96` so
    // `rem == 32` while `desc.width == 64` -> `avail = min(64, 32) = 32`!
    dev.state
        .buffer_addrs
        .insert(guest_base_va, 128, backing_buf);
    let dummy_buf = host
        .create_buffer(&BufferDesc::new(
            64,
            BufferUsage {
                shader_read: true,
                unordered_access: true,
                ..BufferUsage::NONE
            },
        ))
        .expect("dummy");
    *host_impl.zero_addr_buf.lock().unwrap() = Some(dummy_buf);
    let xbox_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(dummy_buf),
        D3D12_RESOURCE_DESC::buffer(64, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        guest_base_va + 96,
        &dev.state.upload_tracker,
    );
    let xbox_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R16_UINT,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 2,  // offset = 4
        num_elements_or_mips: 30, // requested 60 -> clamped to rem(32) - 4 = 28
        structure_byte_stride: 0,
    };
    let xbox_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R8_UINT,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 4,   // offset = 4
        num_elements_or_plane: 60, // requested 60 -> clamped to rem(32) - 4 = 28
        structure_byte_stride: 0,
    };
    let xbox_uav_oob = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R8_UINT,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 32, // offset == rem(32) -> null view
        num_elements_or_plane: 8,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_shader_resource_view)(
            dev.as_void_ptr(),
            xbox_res.as_void_ptr(),
            &xbox_srv,
            cpu(11),
        );
        (dvt.create_unordered_access_view)(
            dev.as_void_ptr(),
            xbox_res.as_void_ptr(),
            std::ptr::null_mut(),
            &xbox_uav,
            cpu(12),
        );
        // Pre-populate slot 13, then overwrite with OOB UAV.
        (dvt.create_shader_resource_view)(
            dev.as_void_ptr(),
            xbox_res.as_void_ptr(),
            &xbox_srv,
            cpu(13),
        );
        assert_ne!(read_bv(13), BufferView::raw(0, 0));
        (dvt.create_unordered_access_view)(
            dev.as_void_ptr(),
            xbox_res.as_void_ptr(),
            std::ptr::null_mut(),
            &xbox_uav_oob,
            cpu(13),
        );
    }
    assert_eq!(
        read_bv(11),
        BufferView {
            address: backing_addr + 96 + 4,
            size: 28,
            stride: 0,
            format: Some(Format::R16Uint),
        }
    );
    assert_eq!(
        read_bv(12),
        BufferView {
            address: backing_addr + 96 + 4,
            size: 28,
            stride: 0,
            format: Some(Format::R8Uint),
        }
    );
    assert_eq!(read_bv(13), BufferView::raw(0, 0));

    drop(aliased);
    drop(xbox_res);
    drop(buf64);
    drop(heap);
    host.destroy_buffer(slab_id);
    host.destroy_buffer(backing_buf);
}

#[test]
fn device_com_layout_alignment_and_inline_abi_header_bytes() {
    assert_eq!(std::mem::offset_of!(ID3D12Device, state), 0x10);
    assert_eq!(
        std::mem::offset_of!(DeviceState, xbox_inline_null_cbv_va),
        0
    );
    assert_eq!(std::mem::offset_of!(DeviceState, xbox_out_of_line_flags), 8);
    assert!(std::mem::align_of::<DeviceState>() >= 16);
    assert!(std::mem::align_of::<ID3D12Device>() >= 16);

    for (label, origin) in [
        ("windows", DeviceOrigin::Windows),
        ("xbox", DeviceOrigin::Xbox),
    ] {
        let dev = create_device_with_callbacks_and_origin(
            Arc::new(MockHost::new()),
            None,
            None,
            None,
            None,
            None,
            origin,
        );
        let ptr = dev.as_void_ptr();
        assert_eq!(
            (ptr as usize) % 16,
            0,
            "{label} device COM object must be 16-byte aligned"
        );
        // SAFETY: Live `ID3D12Device` whose `state` header occupies `+0x10..+0x58`.
        let header = unsafe { std::slice::from_raw_parts((ptr as *const u8).add(0x10), 0x48) };
        assert_eq!(
            &header[..8],
            &[0u8; 8],
            "{label} null CBV VA at +0x10..+0x18 must be zero"
        );
        assert_eq!(
            header[8], 1,
            "{label} raw byte at +0x18 must be 1 (out-of-line dispatch)"
        );
        assert_eq!(
            &header[9..],
            &[0u8; 0x3f],
            "{label} bytes +0x19..+0x58 must be zero"
        );
    }
}

#[test]
fn copy_host_descriptor_chunks_serializes_with_scrub_and_scrubs_src_and_dst() {
    use super::descriptors::{DescriptorCopyChunk, copy_host_descriptor_chunks};
    use crate::heap::{CpuDescriptorSlot, new_test_heap_entry};
    use gantry_host_api::descriptor::{BufferView, Descriptor};
    use gantry_host_api::resource::{Format, TextureUsage};
    use std::collections::HashSet;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;
    use std::time::Duration;

    struct BlockingCopyHost {
        inner: MockHost,
        entered_tx: Mutex<Option<mpsc::Sender<()>>>,
        release_rx: Mutex<Option<mpsc::Receiver<()>>>,
        writes: Mutex<Vec<(DescriptorHeapId, u32, Vec<Descriptor>)>>,
    }

    impl HostGpu for BlockingCopyHost {
        forward_hostgpu_rest!();
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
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
            self.writes
                .lock()
                .unwrap()
                .push((heap, first_slot, descriptors.to_vec()));
            self.inner.write_descriptors(heap, first_slot, descriptors)
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            if let Some(tx) = self.entered_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.release_rx.lock().unwrap().take() {
                let _ = rx.recv_timeout(Duration::from_secs(5));
            }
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
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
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
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first, views)
        }
    }

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let host = Arc::new(BlockingCopyHost {
        inner: MockHost::new(),
        entered_tx: Mutex::new(Some(entered_tx)),
        release_rx: Mutex::new(Some(release_rx)),
        writes: Mutex::new(Vec::new()),
    });
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let registry = Arc::new(DescriptorRegistry::new());

    let tex = host
        .create_texture(&TextureDesc::texture_2d(
            2,
            2,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
        .unwrap();

    let src = new_test_heap_entry(&host_dyn, 2);
    let dst = new_test_heap_entry(&host_dyn, 2);
    registry.insert(Arc::clone(&src)).expect("insert src");
    registry.insert(Arc::clone(&dst)).expect("insert dst");
    let src_host = src.host_heap_id().unwrap();
    let dst_host = dst.host_heap_id().unwrap();
    host.write_descriptors(src_host, 0, &[Descriptor::Texture(view)])
        .unwrap();
    src.set_slot_tracked(0, CpuDescriptorSlot::Shader(Descriptor::Texture(view)));

    let chunks = vec![DescriptorCopyChunk {
        dst_entry: Arc::clone(&dst),
        dst_slot: 0,
        src_entry: Arc::clone(&src),
        src_slot: 0,
        count: 1,
    }];

    let reg_copy = Arc::clone(&registry);
    let host_copy = Arc::clone(&host_dyn);
    let copy_thread = std::thread::spawn(move || {
        copy_host_descriptor_chunks(&*host_copy, &reg_copy, DeviceOrigin::Windows, &chunks, 1)
    });

    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("copy_descriptors entered");

    let scrub_done = Arc::new(AtomicBool::new(false));
    let scrub_done_bg = Arc::clone(&scrub_done);
    let reg_scrub = Arc::clone(&registry);
    let host_scrub = Arc::clone(&host_dyn);
    let dead = HashSet::from([view]);
    let scrub_thread = std::thread::spawn(move || {
        let n = reg_scrub.scrub_texture_views(&*host_scrub, &dead);
        scrub_done_bg.store(true, Ordering::Release);
        n
    });

    std::thread::sleep(Duration::from_millis(50));
    assert!(
        !scrub_done.load(Ordering::Acquire),
        "scrub_texture_views must wait until copy_host_descriptor_chunks exits scrub_gate.read"
    );

    release_tx.send(()).unwrap();
    assert!(copy_thread.join().unwrap());
    assert_eq!(scrub_thread.join().unwrap(), 2);

    let null_desc = Descriptor::Buffer(BufferView::raw(0, 0));
    assert_eq!(
        src.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(null_desc)
    );
    assert_eq!(
        dst.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(null_desc)
    );
    let writes = host.writes.lock().unwrap();
    assert_eq!(
        writes
            .iter()
            .rev()
            .find(|(h, s, _)| *h == src_host && *s == 0)
            .map(|(_, _, d)| d.clone()),
        Some(vec![null_desc])
    );
    assert_eq!(
        writes
            .iter()
            .rev()
            .find(|(h, s, _)| *h == dst_host && *s == 0)
            .map(|(_, _, d)| d.clone()),
        Some(vec![null_desc])
    );
}

#[test]
fn recording_epoch_pins_open_and_closed_unsubmitted_cmdlists_and_ignores_idle() {
    use super::sync::{dev_create_command_list, dev_create_command_queue};
    use crate::com::{
        IID_ID3D12COMMAND_QUEUE, IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12GRAPHICS_COMMAND_LIST,
    };
    use crate::heap::{CpuDescriptorSlot, ID3D12DescriptorHeap};
    use crate::queue::ID3D12CommandQueue;
    use crate::resource::{RetiredBuffer, RetiredTexture};
    use crate::types::{
        D3D12_COMMAND_QUEUE_DESC, D3D12_DESCRIPTOR_HEAP_DESC,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    };
    use gantry_host_api::descriptor::{BufferView, Descriptor};
    use gantry_host_api::resource::{BufferUsage, Format, MemoryClass, TextureUsage};
    use std::sync::atomic::AtomicU64;

    struct HeldFenceHost {
        inner: MockHost,
        features: Features,
        fence_override: AtomicU64,
    }

    impl HeldFenceHost {
        fn new() -> Self {
            let inner = MockHost::new();
            let mut features = *inner.features();
            features.descriptor_heap_roots = true;
            Self {
                inner,
                features,
                fence_override: AtomicU64::new(0),
            }
        }
        fn set_fence_all(&self, value: u64) {
            self.fence_override.store(value, Ordering::Release);
        }
    }

    impl HostGpu for HeldFenceHost {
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
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn create_graphics_pipeline_ex(
            &self,
            desc: &GraphicsPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline_ex(desc)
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
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, _fence: FenceId) -> GpuResult<u64> {
            Ok(self.fence_override.load(Ordering::Acquire))
        }
        fn wait_fence(
            &self,
            _fence: FenceId,
            value: u64,
            _timeout_ns: Option<u64>,
        ) -> GpuResult<()> {
            if self.fence_override.load(Ordering::Acquire) >= value {
                Ok(())
            } else {
                Err(GpuError::Timeout)
            }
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
        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            self.inner.create_heap(desc)
        }
        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }
        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
    }

    let _milestone_guard = GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(HeldFenceHost::new());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&host_dyn));
    dev.state
        .deferred_texture_reaper
        .set_live_reclaim_watermarks(0, 1);
    dev.state
        .deferred_buffer_reaper
        .set_live_reclaim_watermarks(0, 1);

    let mut q_ptr: *mut c_void = std::ptr::null_mut();
    let q_desc = D3D12_COMMAND_QUEUE_DESC {
        ty: 0,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    assert_eq!(
        unsafe {
            dev_create_command_queue(
                dev.as_void_ptr(),
                &q_desc,
                &IID_ID3D12COMMAND_QUEUE,
                &mut q_ptr,
            )
        },
        S_OK
    );
    let queue = unsafe { ComPtr::from_raw_owned(q_ptr as *mut ID3D12CommandQueue) };

    let mut heap_ptr: *mut c_void = std::ptr::null_mut();
    let h_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 4,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    assert_eq!(
        unsafe {
            dev_create_descriptor_heap(
                dev.as_void_ptr(),
                &h_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut heap_ptr,
            )
        },
        S_OK
    );
    let heap = unsafe { ComPtr::from_raw_owned(heap_ptr as *mut ID3D12DescriptorHeap) };

    let make_cl = || {
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                dev_create_command_list(
                    dev.as_void_ptr(),
                    0,
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut cl_ptr,
                )
            },
            S_OK
        );
        unsafe { ComPtr::from_raw_owned(cl_ptr as *mut crate::cmdlist::ID3D12GraphicsCommandList) }
    };

    let tex_desc = TextureDesc::texture_2d(
        2,
        2,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            ..TextureUsage::NONE
        },
    );
    let buf_desc = BufferDesc::new(
        64,
        BufferUsage {
            copy_source: true,
            ..BufferUsage::default()
        },
    )
    .in_memory(MemoryClass::Device);

    // 1. An idle empty command list sitting open must NOT stall reclamation.
    let idle_cl = make_cl();
    let idle_tex = host.create_texture(&tex_desc).unwrap();
    let idle_buf = host.create_buffer(&buf_desc).unwrap();
    dev.state
        .deferred_texture_reaper
        .retire_or_drain_on_resource_drop(
            &*host_dyn,
            RetiredTexture {
                id: idle_tex,
                estimated_bytes: 64,
                companion_textures: [None, None],
                staging_buffer: None,
                xbox_texture_backing: None,
                guest_allocation: None,
                tickets: Vec::new(),
                retire_epoch: 0,
            },
        );
    dev.state
        .deferred_buffer_reaper
        .retire_or_drain_on_resource_drop(
            &*host_dyn,
            RetiredBuffer {
                buf_id: idle_buf,
                estimated_bytes: 64,
                host_bda_range: None,
                pin: None,
                range_guard: None,
                guest_allocation: None,
                tickets: Vec::new(),
                retire_epoch: 0,
            },
        );
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 0);
    assert_eq!(dev.state.deferred_buffer_reaper.pending_count(), 0);
    assert!(host.texture_desc(idle_tex).is_err());
    assert!(host.buffer_desc(idle_buf).is_err());

    // 2. Active open + closed-unsubmitted CL pins retired texture/buffer across reap & drain_live.
    let active_cl = make_cl();
    let heaps = [heap.as_void_ptr()];
    unsafe {
        ((*active_cl.vtbl).set_descriptor_heaps)(active_cl.as_void_ptr(), 1, heaps.as_ptr());
    }

    let pinned_tex = host.create_texture(&tex_desc).unwrap();
    let pinned_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            pinned_tex,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    let pinned_buf = host.create_buffer(&buf_desc).unwrap();
    heap.state.entry.set_slot_tracked(
        0,
        CpuDescriptorSlot::Shader(Descriptor::Texture(pinned_view)),
    );
    dev.state
        .deferred_texture_reaper
        .register_child_view(pinned_tex, pinned_view);

    dev.state
        .deferred_texture_reaper
        .retire_or_drain_on_resource_drop(
            &*host_dyn,
            RetiredTexture {
                id: pinned_tex,
                estimated_bytes: 64,
                companion_textures: [None, None],
                staging_buffer: None,
                xbox_texture_backing: None,
                guest_allocation: None,
                tickets: Vec::new(),
                retire_epoch: 0,
            },
        );
    dev.state
        .deferred_buffer_reaper
        .retire_or_drain_on_resource_drop(
            &*host_dyn,
            RetiredBuffer {
                buf_id: pinned_buf,
                estimated_bytes: 64,
                host_bda_range: None,
                pin: None,
                range_guard: None,
                guest_allocation: None,
                tickets: Vec::new(),
                retire_epoch: 0,
            },
        );
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 1);
    assert_eq!(dev.state.deferred_buffer_reaper.pending_count(), 1);
    assert_eq!(dev.state.deferred_texture_reaper.drain_live(&*host_dyn), 0);
    assert_eq!(dev.state.deferred_buffer_reaper.drain_live(&*host_dyn), 0);
    assert!(host.texture_desc(pinned_tex).is_ok());
    assert!(host.buffer_desc(pinned_buf).is_ok());

    // Close without submitting -> still pinned!
    assert_eq!(
        unsafe { ((*active_cl.vtbl).close)(active_cl.as_void_ptr()) },
        S_OK
    );
    assert_eq!(
        dev.state.deferred_texture_reaper.reap_completed(&*host_dyn),
        0
    );
    assert_eq!(
        dev.state.deferred_buffer_reaper.reap_completed(&*host_dyn),
        0
    );
    assert_eq!(dev.state.deferred_texture_reaper.drain_live(&*host_dyn), 0);
    assert_eq!(dev.state.deferred_buffer_reaper.drain_live(&*host_dyn), 0);
    assert!(host.texture_desc(pinned_tex).is_ok());
    assert!(host.buffer_desc(pinned_buf).is_ok());

    // Hold queue fence behind ticket 1 and submit -> still held while ticket is in flight!
    host.set_fence_all(0);
    let list_ptrs = [active_cl.as_void_ptr()];
    unsafe {
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, list_ptrs.as_ptr());
    }
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 1);
    assert_eq!(dev.state.deferred_buffer_reaper.pending_count(), 1);
    assert!(host.texture_desc(pinned_tex).is_ok());
    assert!(host.buffer_desc(pinned_buf).is_ok());

    // Advance queue fence -> both reclaim cleanly and child view is scrubbed!
    host.set_fence_all(1);
    assert_eq!(
        dev.state.deferred_texture_reaper.reap_completed(&*host_dyn),
        1
    );
    assert_eq!(
        dev.state.deferred_buffer_reaper.reap_completed(&*host_dyn),
        1
    );
    assert!(host.texture_desc(pinned_tex).is_err());
    assert!(host.buffer_desc(pinned_buf).is_err());
    assert_eq!(
        heap.state.entry.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)))
    );

    // 3. Reset releases an unsubmitted recording epoch so retired resources reclaim.
    let reset_cl = make_cl();
    unsafe {
        ((*reset_cl.vtbl).set_descriptor_heaps)(reset_cl.as_void_ptr(), 1, heaps.as_ptr());
    }
    let reset_tex = host.create_texture(&tex_desc).unwrap();
    dev.state
        .deferred_texture_reaper
        .retire_or_drain_on_resource_drop(
            &*host_dyn,
            RetiredTexture {
                id: reset_tex,
                estimated_bytes: 64,
                companion_textures: [None, None],
                staging_buffer: None,
                xbox_texture_backing: None,
                guest_allocation: None,
                tickets: Vec::new(),
                retire_epoch: 0,
            },
        );
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 1);
    assert_eq!(
        unsafe {
            ((*reset_cl.vtbl).reset)(
                reset_cl.as_void_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        S_OK
    );
    assert_eq!(
        dev.state.deferred_texture_reaper.reap_completed(&*host_dyn),
        1
    );
    assert!(host.texture_desc(reset_tex).is_err());

    drop(reset_cl);
    drop(active_cl);
    drop(idle_cl);
}

#[test]
fn committed_buffer_and_texture_oom_retry_reclaims_deferred_buffer_reaper() {
    use crate::com::{
        IID_ID3D12COMMAND_QUEUE, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12RESOURCE,
    };
    use crate::device::resources::dev_create_committed_resource;
    use crate::device::sync::{dev_create_command_list, dev_create_command_queue};
    use crate::exports::GuestAllocationOutcome;
    use crate::queue::ID3D12CommandQueue;
    use crate::types::D3D12_RESOURCE_STATE_COMMON;
    use std::sync::atomic::AtomicU64;

    struct SingleSlotGuestAllocator {
        slot_va: usize,
        in_use: AtomicBool,
        alloc_failures: AtomicUsize,
        frees: AtomicUsize,
    }

    impl GuestResourceAllocator for SingleSlotGuestAllocator {
        fn allocate(&self, _size: usize, _attributes: u64) -> GuestAllocationOutcome {
            if self
                .in_use
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                GuestAllocationOutcome::Allocated(self.slot_va)
            } else {
                self.alloc_failures.fetch_add(1, Ordering::AcqRel);
                GuestAllocationOutcome::Failed
            }
        }

        fn free(&self, address: usize, _attributes: u64) {
            assert_eq!(address, self.slot_va);
            self.frees.fetch_add(1, Ordering::AcqRel);
            self.in_use.store(false, Ordering::Release);
        }
    }

    struct OomFenceHost {
        inner: MockHost,
        fence_val: AtomicU64,
        fail_next_create_buffer_oom: AtomicBool,
        fail_next_create_texture_oom: AtomicBool,
        destroyed_buffers: Mutex<Vec<BufferId>>,
    }

    impl OomFenceHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                fence_val: AtomicU64::new(0),
                fail_next_create_buffer_oom: AtomicBool::new(false),
                fail_next_create_texture_oom: AtomicBool::new(false),
                destroyed_buffers: Mutex::new(Vec::new()),
            }
        }
    }

    impl HostGpu for OomFenceHost {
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
            if self
                .fail_next_create_buffer_oom
                .swap(false, Ordering::AcqRel)
            {
                return Err(GpuError::OutOfMemory);
            }
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, id: BufferId) {
            self.destroyed_buffers.lock().unwrap().push(id);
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
            if self
                .fail_next_create_texture_oom
                .swap(false, Ordering::AcqRel)
            {
                return Err(GpuError::OutOfMemory);
            }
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
            first: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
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
        fn begin_command_list(&self, cmd: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(cmd)
        }
        fn end_command_list(&self, cmd: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(cmd)
        }
        fn reset_command_list(&self, cmd: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(cmd)
        }
        fn barriers(&self, cmd: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(cmd, barriers)
        }
        fn copy_buffer(&self, cmd: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(cmd, copy)
        }
        fn copy_texture(&self, cmd: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(cmd, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            cmd: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(cmd, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            cmd: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(cmd, copy)
        }
        fn clear_render_target(
            &self,
            cmd: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(cmd, view, color)
        }
        fn clear_depth_stencil(
            &self,
            cmd: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(cmd, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            cmd: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(cmd, desc)
        }
        fn end_render_pass(&self, cmd: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(cmd)
        }
        fn set_viewports(&self, cmd: CommandListId, vps: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(cmd, vps)
        }
        fn set_scissors(&self, cmd: CommandListId, scs: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(cmd, scs)
        }
        fn bind_graphics_pipeline(
            &self,
            cmd: CommandListId,
            pso: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(cmd, pso)
        }
        fn bind_compute_pipeline(
            &self,
            cmd: CommandListId,
            pso: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(cmd, pso)
        }
        fn set_root_constants(&self, cmd: CommandListId, rc: RootConstants<'_>) -> GpuResult<()> {
            self.inner.set_root_constants(cmd, rc)
        }
        fn set_root_descriptor(&self, cmd: CommandListId, rd: RootDescriptor) -> GpuResult<()> {
            self.inner.set_root_descriptor(cmd, rd)
        }
        fn set_descriptor_table(
            &self,
            cmd: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(cmd, table)
        }
        fn set_vertex_buffers(
            &self,
            cmd: CommandListId,
            first: u32,
            vbs: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(cmd, first, vbs)
        }
        fn set_index_buffer(&self, cmd: CommandListId, ib: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(cmd, ib)
        }
        fn draw(&self, cmd: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(cmd, args)
        }
        fn draw_indexed(&self, cmd: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(cmd, args)
        }
        fn dispatch(&self, cmd: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(cmd, args)
        }
        fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial)
        }
        fn destroy_fence(&self, id: FenceId) {
            self.inner.destroy_fence(id);
        }
        fn fence_value(&self, _id: FenceId) -> GpuResult<u64> {
            Ok(self.fence_val.load(Ordering::Acquire))
        }
        fn wait_fence(&self, _id: FenceId, value: u64, _timeout_ns: Option<u64>) -> GpuResult<()> {
            if self.fence_val.load(Ordering::Acquire) >= value {
                Ok(())
            } else {
                Err(GpuError::Timeout)
            }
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

    let _milestone_guard = GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(OomFenceHost::new());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let allocator = Arc::new(SingleSlotGuestAllocator {
        slot_va: 0x0010_0000,
        in_use: AtomicBool::new(false),
        alloc_failures: AtomicUsize::new(0),
        frees: AtomicUsize::new(0),
    });
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host_dyn),
        None,
        None,
        Some(Arc::clone(&allocator) as Arc<dyn GuestResourceAllocator>),
        None,
        None,
        DeviceOrigin::Windows,
    );

    let mut q_ptr: *mut c_void = std::ptr::null_mut();
    let q_desc = D3D12_COMMAND_QUEUE_DESC::default();
    assert_eq!(
        unsafe {
            dev_create_command_queue(
                dev.as_void_ptr(),
                &q_desc,
                &IID_ID3D12COMMAND_QUEUE,
                &mut q_ptr,
            )
        },
        S_OK
    );
    let queue = unsafe { ComPtr::from_raw_owned(q_ptr as *mut ID3D12CommandQueue) };

    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_create_command_list(
                dev.as_void_ptr(),
                0,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let cl =
        unsafe { ComPtr::from_raw_owned(cl_ptr as *mut crate::cmdlist::ID3D12GraphicsCommandList) };

    // Submit ticket 1 with fence held at 0 so subsequently dropped committed buffers are deferred.
    assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
    let lists = [cl.as_void_ptr()];
    unsafe {
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
    }

    let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let buf_desc = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_NONE);

    // 1. Guest allocator OOM retry path: create buf1 (claims the only guest VA slot), release it
    //    while ticket 1 is held so its GuestAllocation sits in `deferred_buffer_reaper`.
    let mut buf1_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_create_committed_resource(
                dev.as_void_ptr(),
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut buf1_ptr,
            )
        },
        S_OK
    );
    let buf1 = unsafe { ComPtr::from_raw_owned(buf1_ptr as *mut ID3D12Resource) };
    let buf1_id = match buf1.state.inner.handle {
        ResourceHandle::Buffer(id) => id,
        _ => panic!("expected buffer"),
    };
    drop(buf1);
    assert_eq!(dev.state.deferred_buffer_reaper.pending_count(), 1);
    assert_eq!(allocator.frees.load(Ordering::Acquire), 0);

    // Advance fence past ticket 1 without running a submit reap yet; creating `buf2` hits
    // `GuestAllocationOutcome::Failed`, triggers `deferred_buffer_reaper.drain_live_for_oom`,
    // reclaims `buf1` + its guest VA, and succeeds on retry!
    host.fence_val.store(1, Ordering::Release);
    let mut buf2_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_create_committed_resource(
                dev.as_void_ptr(),
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut buf2_ptr,
            )
        },
        S_OK
    );
    assert_eq!(allocator.alloc_failures.load(Ordering::Acquire), 1);
    assert_eq!(allocator.frees.load(Ordering::Acquire), 1);
    assert_eq!(dev.state.deferred_buffer_reaper.pending_count(), 0);
    assert!(host.destroyed_buffers.lock().unwrap().contains(&buf1_id));

    // 2. Host `GpuError::OutOfMemory` retry path on both committed buffer and committed texture
    //    (using a device without a single-slot guest allocator so `host.create_buffer` /
    //    `host.create_texture` itself hits `OutOfMemory` while a retired buffer sits in
    //    `deferred_buffer_reaper`).
    let host2 = Arc::new(OomFenceHost::new());
    let host2_dyn: Arc<dyn HostGpu> = Arc::clone(&host2) as Arc<dyn HostGpu>;
    let dev2 = create_device(Arc::clone(&host2_dyn));
    let mut q2_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_create_command_queue(
                dev2.as_void_ptr(),
                &q_desc,
                &IID_ID3D12COMMAND_QUEUE,
                &mut q2_ptr,
            )
        },
        S_OK
    );
    let queue2 = unsafe { ComPtr::from_raw_owned(q2_ptr as *mut ID3D12CommandQueue) };
    let mut cl2_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_create_command_list(
                dev2.as_void_ptr(),
                0,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl2_ptr,
            )
        },
        S_OK
    );
    let cl2 = unsafe {
        ComPtr::from_raw_owned(cl2_ptr as *mut crate::cmdlist::ID3D12GraphicsCommandList)
    };
    assert_eq!(unsafe { ((*cl2.vtbl).close)(cl2.as_void_ptr()) }, S_OK);
    let lists2 = [cl2.as_void_ptr()];
    unsafe {
        ((*queue2.vtbl).execute_command_lists)(queue2.as_void_ptr(), 1, lists2.as_ptr());
    }

    let mut host_buf1_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_create_committed_resource(
                dev2.as_void_ptr(),
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut host_buf1_ptr,
            )
        },
        S_OK
    );
    let host_buf1 = unsafe { ComPtr::from_raw_owned(host_buf1_ptr as *mut ID3D12Resource) };
    drop(host_buf1);
    assert_eq!(dev2.state.deferred_buffer_reaper.pending_count(), 1);
    host2.fence_val.store(1, Ordering::Release);
    host2
        .fail_next_create_buffer_oom
        .store(true, Ordering::Release);

    let mut host_buf2_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_create_committed_resource(
                dev2.as_void_ptr(),
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut host_buf2_ptr,
            )
        },
        S_OK
    );
    assert_eq!(dev2.state.deferred_buffer_reaper.pending_count(), 0);

    // Also verify committed texture host OOM drains deferred buffers cleanly!
    unsafe {
        ((*queue2.vtbl).execute_command_lists)(queue2.as_void_ptr(), 1, lists2.as_ptr());
    }
    let host_buf2 = unsafe { ComPtr::from_raw_owned(host_buf2_ptr as *mut ID3D12Resource) };
    drop(host_buf2);
    assert_eq!(dev2.state.deferred_buffer_reaper.pending_count(), 1);
    host2.fence_val.store(2, Ordering::Release);
    host2
        .fail_next_create_texture_oom
        .store(true, Ordering::Release);
    let tex_desc =
        D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 4, 4, D3D12_RESOURCE_FLAG_NONE);
    let mut tex_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_create_committed_resource(
                dev2.as_void_ptr(),
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut tex_ptr,
            )
        },
        S_OK
    );
    assert_eq!(dev2.state.deferred_buffer_reaper.pending_count(), 0);
    let tex = unsafe { ComPtr::from_raw_owned(tex_ptr as *mut ID3D12Resource) };
    drop(tex);
    drop(cl2);
    drop(queue2);
    drop(dev2);
    let buf2 = unsafe { ComPtr::from_raw_owned(buf2_ptr as *mut ID3D12Resource) };
    drop(buf2);
    drop(cl);
    drop(queue);
    drop(dev);
}

#[test]
fn placed_buffer_recreation_clears_dead_bda_range() {
    use crate::com::{IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12HEAP, IID_ID3D12RESOURCE};
    use crate::types::D3D12_RESOURCE_STATE_COMMON;

    struct RecycledPlacedHost {
        inner: MockHost,
        features: Features,
        next_id: AtomicU32,
        fixed_bda: u64,
    }

    impl HostGpu for RecycledPlacedHost {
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
        fn destroy_buffer(&self, _buffer: BufferId) {}
        fn buffer_desc(&self, _buffer: BufferId) -> GpuResult<BufferDesc> {
            Ok(BufferDesc::new(
                4096,
                BufferUsage {
                    shader_read: true,
                    constant: true,
                    ..BufferUsage::NONE
                },
            ))
        }
        fn buffer_address(&self, _buffer: BufferId) -> GpuResult<GpuAddress> {
            Ok(self.fixed_bda)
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
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn create_graphics_pipeline_ex(
            &self,
            desc: &GraphicsPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline_ex(desc)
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
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial_value)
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
        fn create_heap(&self, _desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            Ok(HeapId::new(1, 0))
        }
        fn destroy_heap(&self, _heap: HeapId) {}
        fn create_placed_buffer(
            &self,
            _heap: HeapId,
            _offset: u64,
            _desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            let id = self.next_id.fetch_add(1, Ordering::Relaxed);
            Ok(BufferId::new(id, 0))
        }
    }

    let inner = MockHost::new();
    let mut features = *inner.features();
    features.placed_resources = true;
    let fixed_bda = 0x7100_0000u64;
    let host: Arc<dyn HostGpu> = Arc::new(RecycledPlacedHost {
        inner,
        features,
        next_id: AtomicU32::new(1),
        fixed_bda,
    });
    let dev = create_device(Arc::clone(&host));
    let dev_ptr = dev.as_void_ptr();

    let heap_desc = D3D12_HEAP_DESC {
        size_in_bytes: 65_536,
        properties: D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        alignment: 65_536,
        flags: D3D12_HEAP_FLAG_NONE,
    };
    let mut heap_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { ((*dev.vtbl).create_heap)(dev_ptr, &heap_desc, &IID_ID3D12HEAP, &mut heap_ptr) },
        S_OK
    );
    let d3d_heap = unsafe { ComPtr::from_raw_owned(heap_ptr as *mut crate::heap::ID3D12Heap) };

    let desc_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 2,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let mut desc_heap_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_descriptor_heap)(
                dev_ptr,
                &desc_heap_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut desc_heap_ptr,
            )
        },
        S_OK
    );
    let desc_heap =
        unsafe { ComPtr::from_raw_owned(desc_heap_ptr as *mut crate::heap::ID3D12DescriptorHeap) };
    let slot0 = unsafe { ((*desc_heap.vtbl).get_cpu_handle)(desc_heap.as_void_ptr()) };

    let buf_desc = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_NONE);
    let mut res1_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_placed_resource)(
                dev_ptr,
                d3d_heap.as_void_ptr(),
                0,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut res1_ptr,
            )
        },
        S_OK
    );
    let res1 = unsafe { ComPtr::from_raw_owned(res1_ptr as *mut ID3D12Resource) };
    unsafe {
        ((*dev.vtbl).create_shader_resource_view)(
            dev_ptr,
            res1.as_void_ptr(),
            std::ptr::null(),
            slot0,
        );
    }
    assert_eq!(
        desc_heap.state.entry.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(fixed_bda, 4096)))
    );

    // Drop the first placed buffer: marks `[fixed_bda, fixed_bda + 4096)` dead and scrubs slot 0.
    drop(res1);
    let _ = dev.state.deferred_buffer_reaper.reap_completed(&*host);
    assert!(dev.state.descriptors.is_buffer_bda_dead(fixed_bda));
    assert_eq!(
        desc_heap.state.entry.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)))
    );

    // Recreate a placed buffer at the exact same heap+offset returning the recycled BDA:
    // creation must clear the dead interval so a new SRV writes the live address (not null).
    let mut res2_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_placed_resource)(
                dev_ptr,
                d3d_heap.as_void_ptr(),
                0,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut res2_ptr,
            )
        },
        S_OK
    );
    let res2 = unsafe { ComPtr::from_raw_owned(res2_ptr as *mut ID3D12Resource) };
    assert!(!dev.state.descriptors.is_buffer_bda_dead(fixed_bda));
    unsafe {
        ((*dev.vtbl).create_shader_resource_view)(
            dev_ptr,
            res2.as_void_ptr(),
            std::ptr::null(),
            slot0,
        );
    }
    assert_eq!(
        desc_heap.state.entry.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(fixed_bda, 4096)))
    );

    drop(res2);
    drop(desc_heap);
    drop(d3d_heap);
    drop(dev);
}

#[cfg(windows)]
#[test]
fn create_placed_descriptor_heap_auto_only_preserves_placed_import_and_releases_guards() {
    use crate::com::IID_ID3D12DESCRIPTOR_HEAP;
    use crate::exports::{GuestMemoryPin, GuestVirtualAllocation};
    use crate::resource::{EvictableExternalHostImport, ExternalHostImportBacking};
    use std::sync::atomic::AtomicBool;

    const CHUNK: usize = nyxia_os::ALLOCATION_GRANULARITY;
    const HEAP_BYTES: usize = 3 * CHUNK;
    const PAGE_READWRITE: u32 = 0x04;
    struct DummyPin;
    impl GuestMemoryPin for DummyPin {}
    struct DummyPinner;
    impl GuestMemoryPinner for DummyPinner {
        fn pin_readable(&self, _address: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(DummyPin))
        }
        fn pin_writable(&self, _address: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(DummyPin))
        }
    }
    struct ImportHost {
        inner: MockHost,
        features: Features,
    }
    impl HostGpu for ImportHost {
        forward_hostgpu_rest!();
        fn features(&self) -> &Features {
            &self.features
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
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
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissor)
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
        fn host_memory_import_alignment(&self) -> Option<u64> {
            Some(CHUNK as u64)
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            // `MockHost::new()` caps `max_descriptor_heap_size` at 64; clamp only the mock slot
            // count so placed multi-chunk descriptor heaps succeed without altering host behavior.
            let mut clamped = *desc;
            clamped.count = clamped
                .count
                .min(self.inner.features().max_descriptor_heap_size);
            self.inner.create_descriptor_heap(&clamped)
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
        unsafe fn import_host_buffer(
            &self,
            desc: &BufferDesc,
            _host_ptr: usize,
        ) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
    }

    nyxia_os::write_track::enable();
    let memory = nyxia_os::default_memory();
    let s0 = Arc::new(nyxia_os::PhysicalSection::allocate(CHUNK).expect("section 0"));
    let s1 = Arc::new(nyxia_os::PhysicalSection::allocate(CHUNK).expect("section 1"));
    let s2 = Arc::new(nyxia_os::PhysicalSection::allocate(CHUNK).expect("section 2"));
    let region = memory
        .reserve_physical_at(None, HEAP_BYTES, CHUNK)
        .expect("reserve heap backing");
    memory
        .map_physical_runs(
            &region,
            0,
            HEAP_BYTES,
            &[
                nyxia_os::PhysicalMapping {
                    va_offset: 0,
                    len: CHUNK,
                    section: s0,
                    section_offset: 0,
                },
                nyxia_os::PhysicalMapping {
                    va_offset: CHUNK,
                    len: CHUNK,
                    section: s1,
                    section_offset: 0,
                },
                nyxia_os::PhysicalMapping {
                    va_offset: 2 * CHUNK,
                    len: CHUNK,
                    section: s2,
                    section_offset: 0,
                },
            ],
        )
        .expect("map heap backing");
    let base = region.base();

    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        (addr >= base && addr < base + HEAP_BYTES).then_some(GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: HEAP_BYTES,
            region_base: base,
            region_size: HEAP_BYTES,
            committed: true,
            protection: PAGE_READWRITE,
            is_physical: true,
        })
    });
    let inner = MockHost::new();
    let mut features = *inner.features();
    features.max_descriptor_heap_size = 65_536;
    let host: Arc<dyn HostGpu> = Arc::new(ImportHost { inner, features });
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        Some(query),
        None,
        Some(Arc::new(DummyPinner)),
        None,
        DeviceOrigin::Xbox,
    );
    dev.state.descriptors.set_write_tracking(
        nyxia_os::write_track::default_write_tracker(),
        crate::heap::WriteTrackingMode::On,
    );

    // Chunk 0: auto-imported UMA slab (must be evicted).
    let slab_buf = host
        .create_buffer(&BufferDesc::new(CHUNK as u64, BufferUsage::CONSTANT))
        .expect("slab buf");
    let slab_guard = dev
        .state
        .active_host_imports
        .try_reserve(base, CHUNK)
        .expect("slab reserve");
    let slab_evicted = dev.state.uma_importer.insert_test_slab(
        base as u64,
        CHUNK as u64,
        slab_buf,
        Box::new(DummyPin),
        slab_guard,
        false,
    );

    // Chunk 1: pre-existing explicit placed-buffer import (must be preserved).
    let placed_buf = host
        .create_buffer(&BufferDesc::new(CHUNK as u64, BufferUsage::CONSTANT))
        .expect("placed buf");
    let placed_guard = dev
        .state
        .active_host_imports
        .try_reserve(base + CHUNK, CHUNK)
        .expect("placed reserve");
    let placed_evicted = Arc::new(AtomicBool::new(false));
    let evictable: EvictableExternalHostImport =
        Arc::new(Mutex::new(Some(ExternalHostImportBacking {
            base: (base + CHUNK) as u64,
            size: CHUNK as u64,
            buf_id: placed_buf,
            pin: Box::new(DummyPin),
            range_guard: placed_guard,
            evicted: Arc::clone(&placed_evicted),
        })));
    dev.state
        .uma_importer
        .register_evictable_placed_import(Arc::downgrade(&evictable));

    // Create a placed shader-visible CBV/SRV/UAV descriptor heap across chunks 0..3.
    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: (HEAP_BYTES / crate::heap::DESCRIPTOR_HANDLE_INCREMENT) as u32,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let (hr, heap_ptr, _, label) = create_injected_real(
        &dev,
        &heap_desc,
        Some(&IID_ID3D12DESCRIPTOR_HEAP),
        |_| {
            Some(DescriptorPlacementExtension {
                address: base as u64,
                size: HEAP_BYTES as u64,
            })
        },
        |_, _| true,
    );
    assert_eq!(hr, S_OK);
    assert_eq!(label, "placed-cbv-srv-uav");
    assert!(!heap_ptr.is_null());

    // Auto slab was evicted and free chunks (0 and 2) are excluded and write-tracked; explicit
    // placed import stays live and unexcluded on its initial handle, and re-acquiring it via
    // `resolve_or_import_slab_lease` does NOT hit `import_overlap`.
    assert!(slab_evicted.load(Ordering::SeqCst));
    assert!(!placed_evicted.load(Ordering::SeqCst));
    assert!(dev.state.active_host_imports.overlaps_excluded(base, CHUNK));
    assert!(
        !dev.state
            .active_host_imports
            .overlaps_excluded(base + CHUNK, CHUNK)
    );
    assert!(
        dev.state
            .active_host_imports
            .overlaps_excluded(base + 2 * CHUNK, CHUNK)
    );
    let tracked = nyxia_os::write_track::default_write_tracker()
        .track(base, HEAP_BYTES)
        .expect("track heap");
    let _ = tracked.take().expect("live");
    assert_eq!(tracked.unwatched_pages(), (0, CHUNK / 4096));
    assert!(tracked.is_range_clean(0, 32));
    assert!(!tracked.is_range_clean(CHUNK, 32));
    assert!(tracked.is_range_clean(2 * CHUNK, 32));
    drop(tracked);
    let lease = dev
        .state
        .uma_importer
        .resolve_or_import_slab_lease((base + CHUNK) as u64, 4096)
        .expect("re-acquire live placed buffer without import_overlap");
    assert_eq!(lease.buf_id, placed_buf);

    // Releasing the descriptor heap drops all attached no-import guards.
    assert_eq!(release_heap(heap_ptr), 0);
    assert!(!dev.state.active_host_imports.overlaps_excluded(base, CHUNK));
    assert!(
        !dev.state
            .active_host_imports
            .overlaps_excluded(base + 2 * CHUNK, CHUNK)
    );
    drop(evictable);
    drop(dev);
    memory.free(region).expect("free");
}

#[cfg(windows)]
#[test]
fn explicit_eviction_preserves_tail_subrange_ops_and_heap_creation_keeps_placed_buffer() {
    use crate::cmdlist::new_command_list;
    use crate::com::IID_ID3D12DESCRIPTOR_HEAP;
    use crate::command_signature::{
        IndirectArgumentDesc, ValidatedCommandSignature, new_command_signature,
    };
    use crate::exports::{GuestMemoryPin, GuestVirtualAllocation};
    use crate::heap::DESCRIPTOR_HANDLE_INCREMENT;
    use crate::resource::{
        BufferSubrangeResolution, DynamicImportedBacking, EvictableExternalHostImport,
        ExternalHostImportBacking, ResourceHandle,
        new_resource_with_evictable_external_host_import_and_importer,
    };
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_SHADER_RESOURCE_VIEW_DESC,
        D3D12_SRV_DIMENSION_BUFFER, D3D12_UAV_DIMENSION_BUFFER, D3D12_UNORDERED_ACCESS_VIEW_DESC,
    };
    use gantry_host_api::execution::GlobalBarrier;
    use gantry_host_api::resource::MemoryClass;
    use std::sync::atomic::AtomicBool;

    const CHUNK: usize = nyxia_os::ALLOCATION_GRANULARITY;
    const BUF_CHUNKS: usize = 4;
    const BUF_BYTES: usize = BUF_CHUNKS * CHUNK;
    const HEAP_BYTES: usize = 2 * CHUNK;
    const PAGE_READWRITE: u32 = 0x04;
    struct DummyPin;
    impl GuestMemoryPin for DummyPin {}
    struct DummyPinner;
    impl GuestMemoryPinner for DummyPinner {
        fn pin_readable(&self, _address: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(DummyPin))
        }
        fn pin_writable(&self, _address: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(DummyPin))
        }
    }
    struct SubrangeHost {
        inner: MockHost,
        features: Features,
        fail_large_create: AtomicBool,
        imported_ptrs: Mutex<std::collections::HashMap<BufferId, usize>>,
        descriptor_writes: Mutex<Vec<(u32, Vec<Descriptor>)>>,
        global_barriers: Mutex<Vec<GlobalBarrier>>,
        barriers: Mutex<Vec<Barrier>>,
    }
    impl HostGpu for SubrangeHost {
        forward_hostgpu_rest!();
        fn features(&self) -> &Features {
            &self.features
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            if self.fail_large_create.load(Ordering::Acquire) && desc.size > (2 * CHUNK) as u64 {
                return Err(gantry_host_api::GpuError::OutOfMemory);
            }
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.barriers
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .extend_from_slice(barriers);
            self.inner.barriers(list, barriers)
        }
        fn global_barriers(
            &self,
            list: CommandListId,
            barriers: &[GlobalBarrier],
        ) -> GpuResult<()> {
            self.global_barriers
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .extend_from_slice(barriers);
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
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissor)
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
        fn host_memory_import_alignment(&self) -> Option<u64> {
            Some(CHUNK as u64)
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            let mut clamped = *desc;
            clamped.count = clamped
                .count
                .min(self.inner.features().max_descriptor_heap_size);
            self.inner.create_descriptor_heap(&clamped)
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first_slot: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.descriptor_writes
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push((first_slot, descriptors.to_vec()));
            self.inner.write_descriptors(heap, first_slot, descriptors)
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        unsafe fn import_host_buffer(
            &self,
            desc: &BufferDesc,
            host_ptr: usize,
        ) -> GpuResult<BufferId> {
            let id = self.inner.create_buffer(desc)?;
            self.imported_ptrs
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(id, host_ptr);
            Ok(id)
        }
    }

    nyxia_os::write_track::enable();
    let memory = nyxia_os::default_memory();
    let section = Arc::new(nyxia_os::PhysicalSection::allocate(BUF_BYTES).expect("section"));
    let region = memory
        .reserve_physical_at(None, BUF_BYTES, CHUNK)
        .expect("reserve");
    memory
        .map_physical_runs(
            &region,
            0,
            BUF_BYTES,
            &[nyxia_os::PhysicalMapping {
                va_offset: 0,
                len: BUF_BYTES,
                section,
                section_offset: 0,
            }],
        )
        .expect("map");
    let base = region.base();

    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        (addr >= base && addr < base + BUF_BYTES).then_some(GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: BUF_BYTES,
            region_base: base,
            region_size: BUF_BYTES,
            committed: true,
            protection: PAGE_READWRITE,
            is_physical: true,
        })
    });
    let inner = MockHost::new();
    let mut features = *inner.features();
    features.max_descriptor_heap_size = 65_536;
    let host_impl = Arc::new(SubrangeHost {
        inner,
        features,
        fail_large_create: AtomicBool::new(false),
        imported_ptrs: Mutex::new(std::collections::HashMap::new()),
        descriptor_writes: Mutex::new(Vec::new()),
        global_barriers: Mutex::new(Vec::new()),
        barriers: Mutex::new(Vec::new()),
    });
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        Some(query),
        None,
        Some(Arc::new(DummyPinner)),
        None,
        DeviceOrigin::Xbox,
    );
    dev.state.descriptors.set_write_tracking(
        nyxia_os::write_track::default_write_tracker(),
        crate::heap::WriteTrackingMode::On,
    );

    // Placed buffer spanning all 4 chunks.
    let buf_id = host
        .create_buffer(&BufferDesc::new(BUF_BYTES as u64, BufferUsage::CONSTANT))
        .expect("placed buf");
    let placed_guard = dev
        .state
        .active_host_imports
        .try_reserve(base, BUF_BYTES)
        .expect("reserve placed");
    placed_guard.used_as(nyxia_os::write_track::DeviceUse::PlacedBuffer);
    let placed_evicted = Arc::new(AtomicBool::new(false));
    let evictable: EvictableExternalHostImport =
        Arc::new(Mutex::new(Some(ExternalHostImportBacking {
            base: base as u64,
            size: BUF_BYTES as u64,
            buf_id,
            pin: Box::new(DummyPin),
            range_guard: placed_guard,
            evicted: Arc::clone(&placed_evicted),
        })));
    dev.state
        .uma_importer
        .register_evictable_placed_import(Arc::downgrade(&evictable));
    let res_desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: BUF_BYTES as u64,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: crate::types::DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: crate::types::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: 0,
    };
    let placed_res = new_resource_with_evictable_external_host_import_and_importer(
        Arc::clone(&host),
        ResourceHandle::Buffer(buf_id),
        res_desc,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        base as u64,
        &dev.state.upload_tracker,
        base,
        Arc::clone(&evictable),
        DynamicImportedBacking::new(
            Arc::clone(&placed_evicted),
            Some(Arc::clone(&dev.state.uma_importer)),
        ),
        Box::new(|| {}),
    );

    // Placed shader-visible descriptor heap over chunks 0..2 must NOT evict the pre-existing
    // explicit placed buffer import or exclude its overlapping chunks.
    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: (HEAP_BYTES / DESCRIPTOR_HANDLE_INCREMENT) as u32,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let (hr, heap_ptr, _, _) = create_injected_real(
        &dev,
        &heap_desc,
        Some(&IID_ID3D12DESCRIPTOR_HEAP),
        |_| {
            Some(DescriptorPlacementExtension {
                address: base as u64,
                size: HEAP_BYTES as u64,
            })
        },
        |_, _| true,
    );
    assert_eq!(hr, S_OK);
    assert!(!placed_evicted.load(Ordering::SeqCst));
    assert!(!dev.state.active_host_imports.overlaps_excluded(base, CHUNK));
    assert!(
        !dev.state
            .active_host_imports
            .overlaps_excluded(base + CHUNK, CHUNK)
    );
    assert!(matches!(
        placed_res.state.inner.try_buffer_handle_fast(),
        Some(Ok(h)) if h.buf_id == buf_id && h.host_offset == 0
    ));

    // Explicitly evict the placed buffer (e.g. a physical remap / VirtualFree eviction) and
    // exclude chunks 0..2 so the post-eviction subrange resolution, barrier, CopyBufferRegion,
    // ExecuteIndirect, and Map fallback paths are covered independently of heap creation.
    let _ = dev.state.uma_importer.evict_overlapping_slabs_detailed(
        &[(base as u64, (base + HEAP_BYTES) as u64)],
        crate::cmdlist::EvictSlabScope::All,
    );
    assert!(placed_evicted.load(Ordering::SeqCst));
    let excl_guards = dev
        .state
        .active_host_imports
        .exclude_non_overlapping_ranges(base, HEAP_BYTES);
    // Mirror a placed buffer exceeding the overlap fallback cap: full-range overlap fallback
    // creation refuses while non-overlapping tail subranges still acquire clamped UMA slabs.
    host_impl.fail_large_create.store(true, Ordering::Release);
    assert!(dev.state.active_host_imports.overlaps_excluded(base, CHUNK));
    assert!(
        dev.state
            .active_host_imports
            .overlaps_excluded(base + CHUNK, CHUNK)
    );
    let heap_obj = unsafe { crate::heap::ID3D12DescriptorHeap::from_raw(heap_ptr) }.unwrap();

    // Tail subrange `[2*CHUNK .. 3*CHUNK)` re-acquires via a clamped UMA slab without overwriting
    // `reacquired` (so full-range `try_buffer_handle_fast` stays `Some(Err(()))`).
    let tail_off = (2 * CHUNK) as u64;
    let tail_len = CHUNK as u64;
    let sub =
        match placed_res
            .state
            .inner
            .resolve_buffer_subrange(tail_off, tail_len, "TestSubrange")
        {
            BufferSubrangeResolution::Ready(s) => s,
            other => panic!("expected Ready subrange, got {other:?}"),
        };
    assert_eq!(
        host_impl
            .imported_ptrs
            .lock()
            .unwrap()
            .get(&sub.buf_id)
            .copied(),
        Some(base + 2 * CHUNK)
    );
    assert_eq!(sub.host_offset, 0);
    assert!(matches!(
        placed_res.state.inner.try_buffer_handle_fast(),
        Some(Err(()))
    ));

    // SRV & UAV on the non-overlapping tail write exact addresses & metadata (no double-offset).
    let srv_handle = crate::types::D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base };
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: 0,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: tail_off / 16,
        num_elements_or_mips: 16,
        structure_byte_stride: 16,
    };
    let uav_handle = crate::types::D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: base + DESCRIPTOR_HANDLE_INCREMENT,
    };
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: 0,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: tail_off / 16,
        num_elements_or_plane: 16,
        structure_byte_stride: 16,
    };
    host_impl.descriptor_writes.lock().unwrap().clear();
    unsafe {
        super::descriptors::dev_create_shader_resource_view(
            dev.as_void_ptr(),
            placed_res.as_void_ptr(),
            &srv_desc,
            srv_handle,
        );
        super::descriptors::dev_create_unordered_access_view(
            dev.as_void_ptr(),
            placed_res.as_void_ptr(),
            std::ptr::null_mut(),
            &uav_desc,
            uav_handle,
        );
    }
    let expected_bda = host.buffer_address(sub.buf_id).unwrap();
    let srv_meta = heap_obj
        .state
        .entry
        .get_buffer_view_meta(0)
        .expect("srv meta");
    assert_eq!(srv_meta.guest_va, base as u64 + tail_off);
    assert_eq!(srv_meta.slab_offset, 0);
    assert_eq!(srv_meta.guest_host_bda, expected_bda);
    assert_eq!(srv_meta.size, 256);
    let uav_meta = heap_obj
        .state
        .entry
        .get_buffer_view_meta(1)
        .expect("uav meta");
    assert_eq!(uav_meta.guest_va, base as u64 + tail_off);
    assert_eq!(uav_meta.slab_offset, 0);
    assert_eq!(uav_meta.guest_host_bda, expected_bda);
    assert_eq!(uav_meta.size, 256);

    // ResourceBarrier on the evicted full buffer emits `GlobalBarrier::FULL` on `ImportOverlap`.
    let cl = new_command_list(
        Arc::clone(&host),
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cmdlist");
    let barrier = D3D12_RESOURCE_BARRIER::transition(
        placed_res.as_void_ptr(),
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    host_impl.global_barriers.lock().unwrap().clear();
    host_impl.barriers.lock().unwrap().clear();
    unsafe {
        ((*cl.vtbl).resource_barrier)(cl.as_void_ptr(), 1, &barrier);
    }
    assert_eq!(
        *host_impl.global_barriers.lock().unwrap(),
        vec![GlobalBarrier::FULL]
    );
    assert!(host_impl.barriers.lock().unwrap().is_empty());

    // ExecuteIndirect validation rejects cleanly only after subrange resolves without hitting
    // `import_overlap` (no pipeline bound -> skipped, not import_overlap).
    let sig = new_command_signature(
        dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 12,
            node_mask: 0,
            arguments: vec![IndirectArgumentDesc::Dispatch],
            root_signature: None,
        },
    );
    let refusals_before = placed_res.state.inner.evicted_refusal_count();
    unsafe {
        ((*cl.vtbl).execute_indirect)(
            cl.as_void_ptr(),
            sig.as_void_ptr(),
            1,
            placed_res.as_void_ptr(),
            tail_off,
            std::ptr::null_mut(),
            0,
        );
    }
    assert_eq!(
        placed_res.state.inner.evicted_refusal_count(),
        refusals_before
    );

    // Bounds validation on `resolve_buffer_subrange` rejects OOB/overflow before touching importer.
    assert!(matches!(
        placed_res
            .state
            .inner
            .resolve_buffer_subrange(BUF_BYTES as u64 + 1, 16, "TestOob"),
        BufferSubrangeResolution::Refused(
            crate::resource::ImportedBackingRefusal::InvalidRangeOrConfig
        )
    ));
    assert!(matches!(
        placed_res
            .state
            .inner
            .resolve_buffer_subrange(u64::MAX - 4, 16, "TestOverflow"),
        BufferSubrangeResolution::Refused(
            crate::resource::ImportedBackingRefusal::InvalidRangeOrConfig
        )
    ));

    // `CopyBufferRegion` on the non-overlapping tail succeeds in the `fail_large_create`
    // fallback-cap regime without incrementing evicted refusals, passing the exact clamped slab
    // handle with `src.offset == 0` (no double-added offset).
    let dst_id = host
        .create_buffer(&BufferDesc::new(
            256,
            BufferUsage {
                copy_dest: true,
                ..BufferUsage::NONE
            },
        ))
        .expect("dst buf");
    let dst_desc = D3D12_RESOURCE_DESC {
        width: 256,
        ..res_desc
    };
    let dst_res = crate::resource::new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(dst_id),
        dst_desc,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &dev.state.upload_tracker,
    );
    let refusals_before_copy = placed_res.state.inner.evicted_refusal_count();
    unsafe {
        ((*cl.vtbl).copy_buffer_region)(
            cl.as_void_ptr(),
            dst_res.as_void_ptr(),
            0,
            placed_res.as_void_ptr(),
            tail_off,
            256,
        );
    }
    assert_eq!(
        placed_res.state.inner.evicted_refusal_count(),
        refusals_before_copy
    );
    assert!(matches!(
        placed_res.state.inner.try_buffer_handle_fast(),
        Some(Err(()))
    ));
    drop(dst_res);

    // `Map` on the evicted placed buffer overlapping the excluded heap succeeds with the guest VA
    // in the `fail_large_create` fallback-cap regime (since the guest range is committed-readable).
    let mut mapped: *mut std::ffi::c_void = 0xDEADusize as *mut std::ffi::c_void;
    let map_hr = unsafe {
        ((*placed_res.vtbl).map)(placed_res.as_void_ptr(), 0, std::ptr::null(), &mut mapped)
    };
    assert_eq!(map_hr, S_OK);
    assert_eq!(mapped, base as *mut std::ffi::c_void);

    drop(excl_guards);
    assert_eq!(release_heap(heap_ptr), 0);
    drop(sig);
    drop(cl);
    drop(placed_res);
    drop(evictable);
    drop(dev);
    memory.free(region).expect("free");
}
