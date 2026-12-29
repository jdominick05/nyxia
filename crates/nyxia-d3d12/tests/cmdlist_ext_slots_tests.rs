//! Clean-room synthetic tests for observed console command-list extension slots 131/132/139
//! (M8L, #282).
//!
//! Uses only `MockHost`, synthetic scalar/pointer sentinels, and public vtable/slot layouts.
//! No test mutates process environment variables, touches guest memory, or requires a GPU.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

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
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuResult,
    GraphicsPipelineId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};

use nyxia_d3d12::allocator::new_command_allocator;
use nyxia_d3d12::cmdlist::{
    BufferAddressRegistry, ID3D12GraphicsCommandList, ID3D12GraphicsCommandListVtbl,
    XBOX_CMDLIST_EXT_BASE_SLOT, XBOX_CMDLIST_EXT_SLOT_COUNT, XboxCmdlistExtStateSnapshot,
    XboxGraphicsCommandListExtensionFn, new_command_list,
};
use nyxia_d3d12::com::{
    ComPtr, E_INVALIDARG, E_NOTIMPL, HRESULT, IID_ID3D12GRAPHICS_COMMAND_LIST, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::heap::DescriptorRegistry;
use nyxia_d3d12::pipeline::new_compute_pipeline;
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_DIRECT,
};

type CloseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> HRESULT);
type ResetFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT);
type ClearStateFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void));
type DispatchFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32));
type GetTypeFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE);

#[derive(Default)]
struct RecordingHost {
    inner: MockHost,
    reset_calls: AtomicU64,
    dispatch_calls: AtomicU64,
    bound_compute_pipelines: Mutex<Vec<ComputePipelineId>>,
}

impl HostGpu for RecordingHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn features(&self) -> &Features {
        self.inner.features()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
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
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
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
        self.reset_calls.fetch_add(1, Ordering::Relaxed);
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
        _list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.bound_compute_pipelines
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(pipeline);
        Ok(())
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
    fn dispatch(&self, _list: CommandListId, _args: DispatchArgs) -> GpuResult<()> {
        self.dispatch_calls.fetch_add(1, Ordering::Relaxed);
        // Synthetic compute PSOs are intercepted in `bind_compute_pipeline` rather than created
        // inside `self.inner`, so record the dispatch here without forwarding to `MockHost`.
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

fn new_list(list_type: D3D12_COMMAND_LIST_TYPE) -> ComPtr<ID3D12GraphicsCommandList> {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    new_command_list(
        host,
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        list_type,
        std::ptr::null_mut(),
    )
    .expect("create command list")
}

fn new_list_with_host(
    host: Arc<RecordingHost>,
    list_type: D3D12_COMMAND_LIST_TYPE,
) -> ComPtr<ID3D12GraphicsCommandList> {
    let host_dyn: Arc<dyn HostGpu> = host;
    new_command_list(
        host_dyn,
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        list_type,
        std::ptr::null_mut(),
    )
    .expect("create command list")
}

fn raw_vtbl(cl: &ComPtr<ID3D12GraphicsCommandList>) -> *const usize {
    // SAFETY: Live command-list object starts with a pointer to its vtable.
    unsafe { *(cl.as_void_ptr() as *const *const usize) }
}

fn snapshot(cl: &ComPtr<ID3D12GraphicsCommandList>) -> XboxCmdlistExtStateSnapshot {
    cl.state.xbox_ext_state_snapshot()
}

macro_rules! slot_fn {
    ($vtbl:expr, $slot:expr, $ty:ty) => {
        // SAFETY: Caller selects a parsed public/extension slot and its exact Win64 signature.
        unsafe { std::mem::transmute::<usize, $ty>(*$vtbl.add($slot)) }
    };
}

#[test]
fn layout_keeps_public_prefix_and_maps_extension_slots() {
    assert_eq!(size_of::<ID3D12GraphicsCommandListVtbl>(), 2048);
    assert_eq!(align_of::<ID3D12GraphicsCommandListVtbl>(), 8);
    assert_eq!(
        offset_of!(ID3D12GraphicsCommandListVtbl, xbox_discovery),
        480
    );
    assert_eq!(XBOX_CMDLIST_EXT_BASE_SLOT, 60);
    assert_eq!(XBOX_CMDLIST_EXT_SLOT_COUNT, 196);
    assert_eq!(
        size_of::<[XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_EXT_SLOT_COUNT]>(),
        1568
    );
    let entry_size = size_of::<XboxGraphicsCommandListExtensionFn>();
    assert_eq!(entry_size, 8);
    let tail_offset = offset_of!(ID3D12GraphicsCommandListVtbl, xbox_discovery);
    assert_eq!(tail_offset + 71 * entry_size, 1048);
    assert_eq!(tail_offset + 72 * entry_size, 1056);
    assert_eq!(tail_offset + 79 * entry_size, 0x458);
    assert_eq!(139 * 8, 0x458);
    assert_eq!(tail_offset + 80 * entry_size, 0x460);
    assert_eq!(tail_offset + 195 * entry_size, 0x7F8);
    assert_eq!(255 * 8, 0x7F8);
    assert_eq!(XBOX_CMDLIST_EXT_BASE_SLOT as usize + 71, 131);
    assert_eq!(XBOX_CMDLIST_EXT_BASE_SLOT as usize + 72, 132);
    assert_eq!(XBOX_CMDLIST_EXT_BASE_SLOT as usize + 79, 139);

    let cl = new_list(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = raw_vtbl(&cl);

    assert_eq!(offset_of!(ID3D12GraphicsCommandListVtbl, unknown), 0);
    assert_eq!(offset_of!(IUnknownVtbl, query_interface), 0);
    assert_eq!(offset_of!(IUnknownVtbl, add_ref), 8);
    assert_eq!(offset_of!(IUnknownVtbl, release), 16);
    assert_eq!(
        unsafe { *vtbl.add(0) },
        dvt.unknown.query_interface as usize
    );
    assert_eq!(unsafe { *vtbl.add(1) }, dvt.unknown.add_ref as usize);
    assert_eq!(unsafe { *vtbl.add(2) }, dvt.unknown.release as usize);

    macro_rules! assert_public_field {
        ($slot:expr, $field:ident) => {
            assert_eq!(
                offset_of!(ID3D12GraphicsCommandListVtbl, $field),
                $slot * 8,
                concat!(
                    stringify!($field),
                    " offset must match canonical public slot ",
                    stringify!($slot)
                )
            );
            assert_eq!(
                unsafe { *vtbl.add($slot) },
                dvt.$field as usize,
                concat!(
                    stringify!($field),
                    " raw slot pointer must match canonical public slot ",
                    stringify!($slot)
                )
            );
        };
    }

    assert_public_field!(3, get_private_data);
    assert_public_field!(4, set_private_data);
    assert_public_field!(5, set_private_data_interface);
    assert_public_field!(6, set_name);
    assert_public_field!(7, get_device);
    assert_public_field!(8, get_type);
    assert_public_field!(9, close);
    assert_public_field!(10, reset);
    assert_public_field!(11, clear_state);
    assert_public_field!(12, draw_instanced);
    assert_public_field!(13, draw_indexed_instanced);
    assert_public_field!(14, dispatch);
    assert_public_field!(15, copy_buffer_region);
    assert_public_field!(16, copy_texture_region);
    assert_public_field!(17, copy_resource);
    assert_public_field!(18, copy_tiles);
    assert_public_field!(19, resolve_subresource);
    assert_public_field!(20, ia_set_primitive_topology);
    assert_public_field!(21, rs_set_viewports);
    assert_public_field!(22, rs_set_scissor_rects);
    assert_public_field!(23, om_set_blend_factor);
    assert_public_field!(24, om_set_stencil_ref);
    assert_public_field!(25, set_pipeline_state);
    assert_public_field!(26, resource_barrier);
    assert_public_field!(27, execute_bundle);
    assert_public_field!(28, set_descriptor_heaps);
    assert_public_field!(29, set_compute_root_signature);
    assert_public_field!(30, set_graphics_root_signature);
    assert_public_field!(31, set_compute_root_descriptor_table);
    assert_public_field!(32, set_graphics_root_descriptor_table);
    assert_public_field!(33, set_compute_root_32bit_constant);
    assert_public_field!(34, set_graphics_root_32bit_constant);
    assert_public_field!(35, set_compute_root_32bit_constants);
    assert_public_field!(36, set_graphics_root_32bit_constants);
    assert_public_field!(37, set_compute_root_constant_buffer_view);
    assert_public_field!(38, set_graphics_root_constant_buffer_view);
    assert_public_field!(39, set_compute_root_shader_resource_view);
    assert_public_field!(40, set_graphics_root_shader_resource_view);
    assert_public_field!(41, set_compute_root_unordered_access_view);
    assert_public_field!(42, set_graphics_root_unordered_access_view);
    assert_public_field!(43, ia_set_index_buffer);
    assert_public_field!(44, ia_set_vertex_buffers);
    assert_public_field!(45, so_set_targets);
    assert_public_field!(46, om_set_render_targets);
    assert_public_field!(47, clear_depth_stencil_view);
    assert_public_field!(48, clear_render_target_view);
    assert_public_field!(49, clear_unordered_access_view_uint);
    assert_public_field!(50, clear_unordered_access_view_float);
    assert_public_field!(51, discard_resource);
    assert_public_field!(52, begin_query);
    assert_public_field!(53, end_query);
    assert_public_field!(54, resolve_query_data);
    assert_public_field!(55, set_predication);
    assert_public_field!(56, set_marker);
    assert_public_field!(57, begin_event);
    assert_public_field!(58, end_event);
    assert_public_field!(59, execute_indirect);

    assert_eq!(unsafe { *vtbl.add(131) }, dvt.xbox_discovery[71] as usize);
    assert_eq!(unsafe { *vtbl.add(132) }, dvt.xbox_discovery[72] as usize);
    assert_eq!(unsafe { *vtbl.add(139) }, dvt.xbox_discovery[79] as usize);
    for slot in 0..256 {
        assert_ne!(
            unsafe { *vtbl.add(slot) },
            0,
            "raw vtable slot {slot} must be non-null"
        );
    }
    // ICF-safe: public no-op stubs are validated by layout/field mapping, never by
    // pairwise-distinct addresses.
    assert_eq!(
        unsafe { *vtbl.add(131) },
        dvt.xbox_discovery[(131 - XBOX_CMDLIST_EXT_BASE_SLOT as usize) as usize] as usize
    );

    let get_type = slot_fn!(vtbl, 8usize, GetTypeFn);
    assert_eq!(
        unsafe { get_type(cl.as_void_ptr()) },
        D3D12_COMMAND_LIST_TYPE_DIRECT
    );
}

#[test]
fn raw_dispatch_accepts_live_lists_and_observed_scalar_shape() {
    for ty in [
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        D3D12_COMMAND_LIST_TYPE_COPY,
    ] {
        let cl = new_list(ty);
        let list = cl.as_void_ptr();
        let dvt = unsafe { &*cl.vtbl };
        let vtbl = raw_vtbl(&cl);
        assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());

        let slot132 = slot_fn!(vtbl, 132usize, XboxGraphicsCommandListExtensionFn);
        let slot131 = slot_fn!(vtbl, 131usize, XboxGraphicsCommandListExtensionFn);

        // Observed call order: slot 132 then slot 131. Unconsumed trailing registers are caller
        // garbage (including out-of-width values) and must be ignored.
        assert_eq!(
            unsafe { slot132(list, 0x0000_005a, usize::MAX, 0x0000_7FFF_FFFF_FFFF) },
            S_OK
        );
        let after_132 = snapshot(&cl);
        assert_eq!(after_132.slot_132_a1, Some(0x0000_005a));
        assert_eq!(after_132.slot_132_accepted, 1);
        assert_eq!(after_132.slot_131_a1, None);
        assert_eq!(after_132.slot_131_a2, None);
        assert_eq!(after_132.slot_131_accepted, 0);

        assert_eq!(
            unsafe { slot131(list, 0x0000_0012, 0x0000_0034, usize::MAX) },
            S_OK
        );
        let after_131 = snapshot(&cl);
        assert_eq!(after_131.slot_131_a1, Some(0x0000_0012));
        assert_eq!(after_131.slot_131_a2, Some(0x0000_0034));
        assert_eq!(after_131.slot_131_accepted, 1);
        assert_eq!(after_131.slot_132_a1, Some(0x0000_005a));
        assert_eq!(after_131.slot_132_accepted, 1);

        // The field-mapped array entries dispatch to the same handlers.
        assert_eq!(
            unsafe { (dvt.xbox_discovery[72])(list, 0x0000_000c, 0, 0) },
            S_OK
        );
        assert_eq!(
            unsafe { (dvt.xbox_discovery[71])(list, 0x0000_00ab, 0x0000_00cd, 0) },
            S_OK
        );
        let after_mapped = snapshot(&cl);
        assert_eq!(after_mapped.slot_131_a1, Some(0x0000_00ab));
        assert_eq!(after_mapped.slot_131_a2, Some(0x0000_00cd));
        assert_eq!(after_mapped.slot_131_accepted, 2);
        assert_eq!(after_mapped.slot_132_a1, Some(0x0000_000c));
        assert_eq!(after_mapped.slot_132_accepted, 2);

        // List type/state is not corrupted by extension calls.
        let get_type = slot_fn!(vtbl, 8usize, GetTypeFn);
        assert_eq!(unsafe { get_type(list) }, ty);
        assert_eq!(unsafe { (dvt.get_type)(list) }, ty);
        assert_eq!(cl.ref_count(), 1);
    }
}

#[test]
fn registry_validates_this_lifecycle_and_refcount() {
    let cl = new_list(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let list = cl.as_void_ptr();
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = raw_vtbl(&cl);
    let slot131 = slot_fn!(vtbl, 131usize, XboxGraphicsCommandListExtensionFn);
    let slot132 = slot_fn!(vtbl, 132usize, XboxGraphicsCommandListExtensionFn);

    // Null and fabricated pointers are refused without dereference or state mutation.
    assert_eq!(
        unsafe { slot132(std::ptr::null_mut(), 0x11, 0, 0) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { slot131(std::ptr::null_mut(), 0x12, 0x34, 0) },
        E_INVALIDARG
    );
    let fabricated = 0xDEAD_BEEFusize as *mut c_void;
    assert_eq!(unsafe { slot132(fabricated, 0x11, 0, 0) }, E_INVALIDARG);
    assert_eq!(unsafe { slot131(fabricated, 0x12, 0x34, 0) }, E_INVALIDARG);
    let interior = (list as usize + 8) as *mut c_void;
    assert_eq!(unsafe { slot132(interior, 0x11, 0, 0) }, E_INVALIDARG);
    assert_eq!(unsafe { slot131(interior, 0x12, 0x34, 0) }, E_INVALIDARG);
    assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());

    // Live registered calls succeed without changing the COM refcount.
    assert_eq!(cl.ref_count(), 1);
    assert_eq!(unsafe { slot132(list, 0x5a, 0, 0) }, S_OK);
    assert_eq!(unsafe { slot131(list, 0x12, 0x34, 0) }, S_OK);
    assert_eq!(cl.ref_count(), 1);
    assert_eq!(snapshot(&cl).slot_131_accepted, 1);
    assert_eq!(snapshot(&cl).slot_132_accepted, 1);

    // An extra QueryInterface/AddRef keeps the live registration usable; releasing it returns to
    // the original refcount and final release unregisters.
    let mut out: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { (dvt.unknown.query_interface)(list, &IID_ID3D12GRAPHICS_COMMAND_LIST, &mut out) },
        S_OK
    );
    assert_eq!(out, list);
    assert_eq!(cl.ref_count(), 2);
    assert_eq!(unsafe { slot132(list, 0x5b, 0, 0) }, S_OK);
    assert_eq!(cl.ref_count(), 2);
    assert_eq!(unsafe { (dvt.unknown.release)(out) }, 1);
    assert_eq!(cl.ref_count(), 1);
    assert_eq!(unsafe { slot131(list, 0x13, 0x35, 0) }, S_OK);
    assert_eq!(cl.ref_count(), 1);

    // Two live lists track state independently.
    let a = new_list(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let b = new_list(D3D12_COMMAND_LIST_TYPE_COPY);
    let a_list = a.as_void_ptr();
    let b_list = b.as_void_ptr();
    let vtbl_a = raw_vtbl(&a);
    let vtbl_b = raw_vtbl(&b);
    let a131 = slot_fn!(vtbl_a, 131usize, XboxGraphicsCommandListExtensionFn);
    let b132 = slot_fn!(vtbl_b, 132usize, XboxGraphicsCommandListExtensionFn);
    assert_eq!(unsafe { a131(a_list, 0x21, 0x43, 0) }, S_OK);
    assert_eq!(unsafe { b132(b_list, 0x65, 0, 0) }, S_OK);
    let snap_a = snapshot(&a);
    let snap_b = snapshot(&b);
    assert_eq!(snap_a.slot_131_a1, Some(0x21));
    assert_eq!(snap_a.slot_131_a2, Some(0x43));
    assert_eq!(snap_a.slot_132_a1, None);
    assert_eq!(snap_a.slot_131_accepted, 1);
    assert_eq!(snap_a.slot_132_accepted, 0);
    assert_eq!(snap_b.slot_131_a1, None);
    assert_eq!(snap_b.slot_132_a1, Some(0x65));
    assert_eq!(snap_b.slot_131_accepted, 0);
    assert_eq!(snap_b.slot_132_accepted, 1);
    drop(a);
    drop(b);

    // Stale pointer after final ComPtr drop is refused without dereference and before any new
    // allocation can reuse the address.
    let stale_addr: usize;
    let stale_vtbl: *const usize;
    {
        let cl = new_list(D3D12_COMMAND_LIST_TYPE_DIRECT);
        stale_vtbl = raw_vtbl(&cl);
        let list = cl.as_void_ptr();
        let slot132 = slot_fn!(stale_vtbl, 132usize, XboxGraphicsCommandListExtensionFn);
        assert_eq!(unsafe { slot132(list, 0x5a, 0, 0) }, S_OK);
        stale_addr = list as usize;
    }
    let stale = stale_addr as *mut c_void;
    let stale_131 = slot_fn!(stale_vtbl, 131usize, XboxGraphicsCommandListExtensionFn);
    let stale_132 = slot_fn!(stale_vtbl, 132usize, XboxGraphicsCommandListExtensionFn);
    assert_eq!(unsafe { stale_132(stale, 0x5a, 0, 0) }, E_INVALIDARG);
    assert_eq!(unsafe { stale_131(stale, 0x12, 0x34, 0) }, E_INVALIDARG);
}

#[test]
fn argument_validation_rejects_out_of_width_and_ignores_trailing_registers() {
    let cl = new_list(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let list = cl.as_void_ptr();
    let vtbl = raw_vtbl(&cl);
    let slot131 = slot_fn!(vtbl, 131usize, XboxGraphicsCommandListExtensionFn);
    let slot132 = slot_fn!(vtbl, 132usize, XboxGraphicsCommandListExtensionFn);

    assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());

    if let Ok(overflow) = usize::try_from(u64::from(u32::MAX) + 1) {
        let ptr_shaped = 0x0000_7FFF_DEAD_BEEFusize;
        for bad in [overflow, usize::MAX, ptr_shaped] {
            assert_eq!(unsafe { slot132(list, bad, 0, 0) }, E_INVALIDARG);
            assert_eq!(unsafe { slot132(list, bad, 0x34, 0x56) }, E_INVALIDARG);
            assert_eq!(unsafe { slot131(list, bad, 0x34, 0) }, E_INVALIDARG);
            assert_eq!(unsafe { slot131(list, 0x12, bad, 0) }, E_INVALIDARG);
            assert_eq!(unsafe { slot131(list, bad, bad, 0) }, E_INVALIDARG);
        }
    }
    // Refusals never mutate tracked state or counts.
    assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());

    // Legal synthetic 32-bit scalar values (including edges) are accepted; trailing registers
    // stay ignored even when they carry out-of-width garbage.
    for v in [0u32, 1, 0x0000_005a, u32::MAX] {
        assert_eq!(
            unsafe { slot132(list, v as usize, 0x0000_7FFF_DEAD_BEEFusize, usize::MAX,) },
            S_OK
        );
    }
    let s = snapshot(&cl);
    assert_eq!(s.slot_132_a1, Some(u32::MAX));
    assert_eq!(s.slot_132_accepted, 4);
    assert_eq!(s.slot_131_a1, None);
    assert_eq!(s.slot_131_accepted, 0);

    assert_eq!(
        unsafe { slot131(list, 0x0000_0012, 0x0000_0034, usize::MAX) },
        S_OK
    );
    assert_eq!(
        unsafe { slot131(list, 0, u32::MAX as usize, 0x0000_7FFF_DEAD_BEEFusize) },
        S_OK
    );
    let s = snapshot(&cl);
    assert_eq!(s.slot_131_a1, Some(0));
    assert_eq!(s.slot_131_a2, Some(u32::MAX));
    assert_eq!(s.slot_131_accepted, 2);

    // A pointer-shaped 32-bit scalar sentinel is treated as an opaque scalar and never
    // dereferenced.
    assert_eq!(
        unsafe { slot132(list, 0xDEAD_BEEF_u32 as usize, 0, 0) },
        S_OK
    );
    assert_eq!(snapshot(&cl).slot_132_a1, Some(0xDEAD_BEEF));
}

#[test]
fn discovery_tail_remains_bounded_e_notimpl_for_other_slots() {
    let cl = new_list(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = raw_vtbl(&cl);
    let this_sentinel = 0xDEAD_BEEFusize as *mut c_void;

    let mut other_slots = 0usize;
    for i in 0..XBOX_CMDLIST_EXT_SLOT_COUNT {
        if i == 71 || i == 72 || i == 79 {
            continue;
        }
        other_slots += 1;
        let slot = XBOX_CMDLIST_EXT_BASE_SLOT as usize + i;
        let raw = unsafe { *vtbl.add(slot) };
        assert_ne!(raw, 0, "discovery slot {slot} is null");
        assert_eq!(raw, dvt.xbox_discovery[i] as usize);
        let f = slot_fn!(vtbl, slot, XboxGraphicsCommandListExtensionFn);
        for _ in 0..2 {
            assert_eq!(
                unsafe {
                    f(
                        this_sentinel,
                        usize::MAX,
                        usize::MAX - 1,
                        0x7FFF_FFFF_FFFF_FFFF,
                    )
                },
                E_NOTIMPL
            );
            assert_eq!(unsafe { f(std::ptr::null_mut(), 0, 0, 0) }, E_NOTIMPL);
            assert_eq!(
                unsafe { (dvt.xbox_discovery[i])(std::ptr::null_mut(), 0, 0, 0) },
                E_NOTIMPL
            );
        }
    }
    assert_eq!(other_slots, 193);

    // Sampled extended tail slots 140, 142, 144, and 255 are distinct non-null traced E_NOTIMPL
    // stubs that safely handle live, null, and bogus `this` pointers without dereferencing args.
    let mut sampled_tail = std::collections::HashSet::new();
    for slot in [140usize, 142, 144, 255] {
        let raw = unsafe { *vtbl.add(slot) };
        assert_ne!(raw, 0, "tail slot {slot} must be non-null");
        assert!(
            sampled_tail.insert(raw),
            "tail slot {slot} must be pairwise distinct"
        );
        let f = slot_fn!(vtbl, slot, XboxGraphicsCommandListExtensionFn);
        for this in [cl.as_void_ptr(), std::ptr::null_mut(), this_sentinel] {
            assert_eq!(
                unsafe { f(this, usize::MAX, usize::MAX - 1, 0x7FFF_FFFF_FFFF_FFFF) },
                E_NOTIMPL
            );
            assert_eq!(unsafe { f(this, 0, 0, 0) }, E_NOTIMPL);
        }
    }
    assert_eq!(sampled_tail.len(), 4);

    let slot131 = slot_fn!(vtbl, 131usize, XboxGraphicsCommandListExtensionFn);
    let slot132 = slot_fn!(vtbl, 132usize, XboxGraphicsCommandListExtensionFn);
    let slot139 = slot_fn!(vtbl, 139usize, XboxGraphicsCommandListExtensionFn);
    let alloc = new_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let list = cl.as_void_ptr();
    assert_eq!(unsafe { slot132(list, 0x11, 0, 0) }, S_OK);
    assert_eq!(unsafe { slot131(list, 0x12, 0x34, 0) }, S_OK);
    assert_eq!(
        unsafe { slot139(list, alloc.as_void_ptr() as usize, 0, 0) },
        S_OK
    );
    assert_ne!(unsafe { slot132(list, 0x11, 0, 0) }, E_NOTIMPL);
    assert_ne!(unsafe { slot131(list, 0x12, 0x34, 0) }, E_NOTIMPL);
    assert_ne!(
        unsafe { slot139(list, alloc.as_void_ptr() as usize, 0, 0) },
        E_NOTIMPL
    );
    assert_eq!(
        unsafe { slot132(std::ptr::null_mut(), 0, 0, 0) },
        E_INVALIDARG
    );
    assert_eq!(unsafe { slot131(this_sentinel, 0, 0, 0) }, E_INVALIDARG);
    assert_eq!(
        unsafe { slot139(std::ptr::null_mut(), alloc.as_void_ptr() as usize, 0, 0) },
        E_INVALIDARG
    );
    assert_eq!(unsafe { slot139(list, 0, 0, 0) }, E_INVALIDARG);

    // Repeated generic discovery calls with varying garbage never change their E_NOTIMPL result
    // regardless of first-hit tracing state.
    let slot60 = slot_fn!(vtbl, 60usize, XboxGraphicsCommandListExtensionFn);
    for _ in 0..4 {
        assert_eq!(
            unsafe { slot60(this_sentinel, usize::MAX, usize::MAX, usize::MAX) },
            E_NOTIMPL
        );
    }
}

#[test]
fn tracked_state_order_repeated_calls_reset_clear_and_close() {
    let cl = new_list(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let list = cl.as_void_ptr();
    let vtbl = raw_vtbl(&cl);
    let slot131 = slot_fn!(vtbl, 131usize, XboxGraphicsCommandListExtensionFn);
    let slot132 = slot_fn!(vtbl, 132usize, XboxGraphicsCommandListExtensionFn);
    let close = slot_fn!(vtbl, 9usize, CloseFn);
    let reset = slot_fn!(vtbl, 10usize, ResetFn);
    let clear_state = slot_fn!(vtbl, 11usize, ClearStateFn);
    let get_type = slot_fn!(vtbl, 8usize, GetTypeFn);

    assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());

    // Observed order 132 then 131; repeated calls update last values and counts.
    assert_eq!(unsafe { slot132(list, 0x0000_0099, 0, 0) }, S_OK);
    let s = snapshot(&cl);
    assert_eq!(s.slot_131_a1, None);
    assert_eq!(s.slot_131_a2, None);
    assert_eq!(s.slot_131_accepted, 0);
    assert_eq!(s.slot_132_a1, Some(0x0000_0099));
    assert_eq!(s.slot_132_accepted, 1);

    assert_eq!(unsafe { slot131(list, 0x0000_0011, 0x0000_0022, 0) }, S_OK);
    let s = snapshot(&cl);
    assert_eq!(s.slot_131_a1, Some(0x0000_0011));
    assert_eq!(s.slot_131_a2, Some(0x0000_0022));
    assert_eq!(s.slot_131_accepted, 1);
    assert_eq!(s.slot_132_a1, Some(0x0000_0099));
    assert_eq!(s.slot_132_accepted, 1);

    assert_eq!(unsafe { slot132(list, 0x0000_00aa, 0, 0) }, S_OK);
    assert_eq!(unsafe { slot131(list, 0x0000_0033, 0x0000_0044, 0) }, S_OK);
    let s = snapshot(&cl);
    assert_eq!(s.slot_131_a1, Some(0x0000_0033));
    assert_eq!(s.slot_131_a2, Some(0x0000_0044));
    assert_eq!(s.slot_131_accepted, 2);
    assert_eq!(s.slot_132_a1, Some(0x0000_00aa));
    assert_eq!(s.slot_132_accepted, 2);

    // Independent second list.
    let other = new_list(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let other_list = other.as_void_ptr();
    let other_vtbl = raw_vtbl(&other);
    let other132 = slot_fn!(other_vtbl, 132usize, XboxGraphicsCommandListExtensionFn);
    assert_eq!(unsafe { other132(other_list, 0x0000_0055, 0, 0) }, S_OK);
    let other_snap = snapshot(&other);
    assert_eq!(other_snap.slot_131_a1, None);
    assert_eq!(other_snap.slot_131_accepted, 0);
    assert_eq!(other_snap.slot_132_a1, Some(0x0000_0055));
    assert_eq!(other_snap.slot_132_accepted, 1);
    assert_eq!(snapshot(&cl).slot_131_a1, Some(0x0000_0033));
    assert_eq!(snapshot(&cl).slot_132_a1, Some(0x0000_00aa));
    drop(other);

    // Close succeeds, segments remain collectible, and extension calls remain accepted on the
    // still-live object without corrupting closed state or list type.
    assert_eq!(unsafe { get_type(list) }, D3D12_COMMAND_LIST_TYPE_DIRECT);
    assert_eq!(unsafe { close(list) }, S_OK);
    assert!(cl.state.collect_closed_segments().is_some());
    assert_eq!(unsafe { close(list) }, E_INVALIDARG);
    assert_eq!(unsafe { slot132(list, 0x0000_0066, 0, 0) }, S_OK);
    let s = snapshot(&cl);
    assert_eq!(s.slot_131_a1, Some(0x0000_0033));
    assert_eq!(s.slot_131_a2, Some(0x0000_0044));
    assert_eq!(s.slot_131_accepted, 2);
    assert_eq!(s.slot_132_a1, Some(0x0000_0066));
    assert_eq!(s.slot_132_accepted, 3);
    assert!(cl.state.collect_closed_segments().is_some());
    assert_eq!(unsafe { get_type(list) }, D3D12_COMMAND_LIST_TYPE_DIRECT);

    // Reset clears tracked state.
    assert_eq!(
        unsafe { reset(list, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());
    assert_eq!(unsafe { get_type(list) }, D3D12_COMMAND_LIST_TYPE_DIRECT);
    assert!(cl.state.collect_closed_segments().is_none());

    // Accepted calls after reset start fresh; ClearState clears tracked state again.
    assert_eq!(unsafe { slot132(list, 0x0000_0077, 0, 0) }, S_OK);
    assert_eq!(unsafe { slot131(list, 0x0000_0088, 0x0000_0099, 0) }, S_OK);
    let before_clear = snapshot(&cl);
    assert_eq!(before_clear.slot_131_a1, Some(0x0000_0088));
    assert_eq!(before_clear.slot_132_a1, Some(0x0000_0077));
    assert_eq!(before_clear.slot_131_accepted, 1);
    assert_eq!(before_clear.slot_132_accepted, 1);
    assert_eq!(unsafe { get_type(list) }, D3D12_COMMAND_LIST_TYPE_DIRECT);
    unsafe { clear_state(list, std::ptr::null_mut()) };
    assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());
    assert_eq!(unsafe { get_type(list) }, D3D12_COMMAND_LIST_TYPE_DIRECT);

    assert_eq!(unsafe { slot132(list, 0x0000_00bb, 0, 0) }, S_OK);
    assert_eq!(snapshot(&cl).slot_132_a1, Some(0x0000_00bb));
    assert_eq!(snapshot(&cl).slot_132_accepted, 1);
    assert_eq!(snapshot(&cl).slot_131_accepted, 0);
}

#[test]
fn slot_139_rejects_invalid_this_and_null_allocator_without_mutation() {
    let host = Arc::new(RecordingHost::default());
    let cl = new_list_with_host(Arc::clone(&host), D3D12_COMMAND_LIST_TYPE_DIRECT);
    let alloc = new_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let list = cl.as_void_ptr();
    let vtbl = raw_vtbl(&cl);
    let dvt = unsafe { &*cl.vtbl };
    let close = slot_fn!(vtbl, 9usize, CloseFn);
    let slot131 = slot_fn!(vtbl, 131usize, XboxGraphicsCommandListExtensionFn);
    let slot132 = slot_fn!(vtbl, 132usize, XboxGraphicsCommandListExtensionFn);
    let slot139 = slot_fn!(vtbl, 139usize, XboxGraphicsCommandListExtensionFn);

    assert_eq!(slot139 as usize, dvt.xbox_discovery[79] as usize);
    assert_eq!(139 * size_of::<usize>(), 0x458);

    // Record extension state and close the list so any accidental reset is immediately visible.
    assert_eq!(unsafe { slot132(list, 0x55, 0, 0) }, S_OK);
    assert_eq!(unsafe { slot131(list, 0x11, 0x22, 0) }, S_OK);
    assert_eq!(unsafe { close(list) }, S_OK);
    let before = snapshot(&cl);
    assert!(cl.state.collect_closed_segments().is_some());
    assert_eq!(host.reset_calls.load(Ordering::Relaxed), 0);

    // Null, fabricated, and interior `this` pointers are refused without mutating state.
    let alloc_ptr = alloc.as_void_ptr() as usize;
    let fabricated = 0xDEAD_BEEFusize as *mut c_void;
    let interior = (list as usize + 8) as *mut c_void;
    for bad_this in [std::ptr::null_mut(), fabricated, interior] {
        assert_eq!(unsafe { slot139(bad_this, alloc_ptr, 0, 0) }, E_INVALIDARG);
        assert_eq!(unsafe { slot139(bad_this, 0, 0, 0) }, E_INVALIDARG);
    }

    // Null `allocator` is refused even with a live `this`, without resetting or clearing state.
    assert_eq!(unsafe { slot139(list, 0, 0, 0) }, E_INVALIDARG);
    assert_eq!(unsafe { slot139(list, 0, 0, 1) }, E_INVALIDARG);
    assert_eq!(snapshot(&cl), before);
    assert!(cl.state.collect_closed_segments().is_some());
    assert_eq!(host.reset_calls.load(Ordering::Relaxed), 0);
    assert_eq!(cl.ref_count(), 1);

    // Dropped/stale command-list pointer is refused without dereference.
    let stale_addr: usize;
    let stale_vtbl: *const usize;
    {
        let tmp = new_list(D3D12_COMMAND_LIST_TYPE_DIRECT);
        stale_vtbl = raw_vtbl(&tmp);
        stale_addr = tmp.as_void_ptr() as usize;
    }
    let stale_139 = slot_fn!(stale_vtbl, 139usize, XboxGraphicsCommandListExtensionFn);
    assert_eq!(
        unsafe { stale_139(stale_addr as *mut c_void, alloc_ptr, 0, 0) },
        E_INVALIDARG
    );
}

#[test]
fn slot_139_resets_closed_list_clears_state_and_reopens_for_recording() {
    let host = Arc::new(RecordingHost::default());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let cl = new_list_with_host(Arc::clone(&host), D3D12_COMMAND_LIST_TYPE_DIRECT);
    let alloc = new_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let pso = new_compute_pipeline(host_dyn, ComputePipelineId::new(7, 1));
    let list = cl.as_void_ptr();
    let vtbl = raw_vtbl(&cl);
    let close = slot_fn!(vtbl, 9usize, CloseFn);
    let dispatch = slot_fn!(vtbl, 14usize, DispatchFn);
    let slot131 = slot_fn!(vtbl, 131usize, XboxGraphicsCommandListExtensionFn);
    let slot132 = slot_fn!(vtbl, 132usize, XboxGraphicsCommandListExtensionFn);
    let slot139 = slot_fn!(vtbl, 139usize, XboxGraphicsCommandListExtensionFn);

    type SetPsoFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void));
    let set_pso = slot_fn!(vtbl, 25usize, SetPsoFn);
    unsafe { set_pso(list, pso.as_void_ptr()) };
    unsafe { dispatch(list, 1, 1, 1) };
    assert_eq!(unsafe { slot132(list, 0x77, 0, 0) }, S_OK);
    assert_eq!(unsafe { slot131(list, 0x88, 0x99, 0) }, S_OK);
    assert_eq!(unsafe { close(list) }, S_OK);
    assert!(cl.state.collect_closed_segments().is_some());
    assert_eq!(host.dispatch_calls.load(Ordering::Relaxed), 1);
    assert_eq!(host.reset_calls.load(Ordering::Relaxed), 0);

    // Reset via slot 139 clears ext_slot_131/132 state, gives the host list back, and reopens.
    assert_eq!(
        unsafe { slot139(list, alloc.as_void_ptr() as usize, 0, 0) },
        S_OK
    );
    // The host list is destroyed; the next command takes a fresh one, so none is ever reset.
    assert_eq!(host.reset_calls.load(Ordering::Relaxed), 0);
    assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());
    assert!(cl.state.collect_closed_segments().is_none());
    assert_eq!(cl.ref_count(), 1);

    // Subsequent commands and Close() succeed cleanly.
    unsafe { set_pso(list, pso.as_void_ptr()) };
    unsafe { dispatch(list, 2, 1, 1) };
    assert_eq!(host.dispatch_calls.load(Ordering::Relaxed), 2);
    assert_eq!(unsafe { close(list) }, S_OK);
    assert!(cl.state.collect_closed_segments().is_some());
}

#[test]
fn slot_139_binds_initial_pso_and_accepts_flags_with_upper_residue() {
    let host = Arc::new(RecordingHost::default());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let cl = new_list_with_host(Arc::clone(&host), D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let alloc = new_command_allocator(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let pso_id = ComputePipelineId::new(42, 1);
    let pso = new_compute_pipeline(host_dyn, pso_id);
    let list = cl.as_void_ptr();
    let vtbl = raw_vtbl(&cl);
    let close = slot_fn!(vtbl, 9usize, CloseFn);
    let slot139 = slot_fn!(vtbl, 139usize, XboxGraphicsCommandListExtensionFn);

    assert_eq!(unsafe { close(list) }, S_OK);
    assert_eq!(
        host.bound_compute_pipelines
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .len(),
        0
    );

    // Non-null `initial_state` PSO binds after reset via slot 139.
    assert_eq!(
        unsafe {
            slot139(
                list,
                alloc.as_void_ptr() as usize,
                pso.as_void_ptr() as usize,
                0,
            )
        },
        S_OK
    );
    // The initial pipeline is kept until the first command takes a host list.
    let dispatch = slot_fn!(vtbl, 14usize, DispatchFn);
    unsafe { dispatch(list, 1, 1, 1) };
    assert_eq!(
        *host
            .bound_compute_pipelines
            .lock()
            .unwrap_or_else(|p| p.into_inner()),
        vec![pso_id]
    );
    assert_eq!(unsafe { close(list) }, S_OK);

    // Nonzero 32-bit flags and upper-32-bit residue in `r9` are accepted cleanly.
    for flags in [1usize, 0xFFFF_FFFF_0000_0001usize, usize::MAX] {
        assert_eq!(
            unsafe { slot139(list, alloc.as_void_ptr() as usize, 0, flags) },
            S_OK
        );
        assert_eq!(unsafe { close(list) }, S_OK);
    }
    assert_eq!(host.reset_calls.load(Ordering::Relaxed), 0);
}
