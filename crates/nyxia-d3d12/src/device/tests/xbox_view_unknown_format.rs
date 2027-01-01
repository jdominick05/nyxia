use std::sync::Mutex;

use gantry_host_api::resource::{TextureAspect, TextureUsage};

use super::*;
use crate::com::{ComPtr, IID_ID3D12DESCRIPTOR_HEAP, S_OK};
use crate::device::descriptors::{
    DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
};
use crate::device::xbox_slots::{
    dev_xbox_create_shader_resource_view_x, dev_xbox_create_unordered_access_view_x,
};
use crate::heap::{DESCRIPTOR_HANDLE_INCREMENT, ID3D12DescriptorHeap};
use crate::trace::with_captured_depth_uav_views;
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_SHADER_RESOURCE_VIEW_DESC_X,
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_UAV_DIMENSION_TEXTURE2D,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_X, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    DXGI_FORMAT_R9G9B9E5_SHAREDEXP, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS,
    DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};

struct RecordingViewHost {
    inner: MockHost,
    created_views: Mutex<Vec<(TextureViewId, TextureViewDesc)>>,
}

impl RecordingViewHost {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: MockHost::new(),
            created_views: Mutex::new(Vec::new()),
        })
    }

    fn take_views(&self) -> Vec<(TextureViewId, TextureViewDesc)> {
        std::mem::take(&mut *self.created_views.lock().unwrap_or_else(|p| p.into_inner()))
    }
}

impl HostGpu for RecordingViewHost {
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
        let id = self.inner.create_texture_view(desc)?;
        self.created_views
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((id, *desc));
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

struct XboxViewHarness {
    host: Arc<RecordingViewHost>,
    dev: ComPtr<ID3D12Device>,
    heap: ComPtr<ID3D12DescriptorHeap>,
    cpu0: usize,
}

impl XboxViewHarness {
    fn new(num_descriptors: u32) -> Self {
        let host = RecordingViewHost::new();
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
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        };
        let mut heap_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                dev_create_descriptor_heap(
                    dev.as_void_ptr(),
                    &heap_desc,
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut heap_ptr,
                )
            },
            S_OK
        );
        let heap = unsafe { ComPtr::from_raw_owned(heap_ptr as *mut ID3D12DescriptorHeap) };
        let cpu0 = heap.state.entry.cpu_base();
        Self {
            host,
            dev,
            heap,
            cpu0,
        }
    }

    fn slot(&self, idx: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu0 + idx * DESCRIPTOR_HANDLE_INCREMENT,
        }
    }

    fn register_texture_va(
        &self,
        guest_va: u64,
        format: Format,
        usage: TextureUsage,
        width: u32,
        height: u32,
    ) -> TextureId {
        let tex_desc = TextureDesc::texture_2d(width, height, format, usage);
        let tex_id = self.host.create_texture(&tex_desc).expect("create texture");
        self.dev.state.texture_addrs.insert(
            guest_va,
            TextureVaEntry {
                texture_id: tex_id,
                format,
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: u64::from(width),
                height,
                depth_or_array: 1,
                mip_levels: 1,
            },
        );
        tex_id
    }

    fn call_srv_x_hr(
        &self,
        rd: &D3D12_RESOURCE_DESC,
        srv_x: &D3D12_SHADER_RESOURCE_VIEW_DESC_X,
        slot: usize,
    ) -> crate::com::HRESULT {
        unsafe {
            dev_xbox_create_shader_resource_view_x(
                self.dev.as_void_ptr(),
                rd as *const D3D12_RESOURCE_DESC as *mut c_void,
                srv_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                self.slot(slot).ptr as *const D3D12_RESOURCE_DESC1,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        }
    }

    fn call_srv_x(
        &self,
        rd: &D3D12_RESOURCE_DESC,
        srv_x: &D3D12_SHADER_RESOURCE_VIEW_DESC_X,
        slot: usize,
    ) {
        assert_eq!(self.call_srv_x_hr(rd, srv_x, slot), S_OK);
    }

    fn call_uav_x(
        &self,
        rd: &D3D12_RESOURCE_DESC,
        uav_x: &D3D12_UNORDERED_ACCESS_VIEW_DESC_X,
        slot: usize,
    ) {
        unsafe {
            dev_xbox_create_unordered_access_view_x(
                self.dev.as_void_ptr(),
                rd as *const D3D12_RESOURCE_DESC as *mut c_void,
                uav_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                self.slot(slot),
            );
        }
    }
}

impl Drop for XboxViewHarness {
    fn drop(&mut self) {
        let _ = &self.heap;
    }
}

fn tex2d_rd(format: DXGI_FORMAT, flags: u32, width: u64, height: u32) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags,
    }
}

fn srv_x_2d(va: u64, format: DXGI_FORMAT) -> D3D12_SHADER_RESOURCE_VIEW_DESC_X {
    D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        format,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 0,
        num_elements_or_mips: 1,
        gpu_virtual_address: va,
        ..Default::default()
    }
}

fn uav_x_2d(va: u64, format: DXGI_FORMAT) -> D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
    D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        gpu_virtual_address: va,
        ..Default::default()
    }
}

#[test]
fn xbox_srv_x_unknown_uses_res_desc_format_before_entry_format() {
    let h = XboxViewHarness::new(8);
    let va = 0x7000_0000u64;
    let usage = TextureUsage {
        sampled: true,
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let tex_id = h.register_texture_va(va, Format::R32Uint, usage, 16, 16);

    // 1. DXGI_FORMAT_UNKNOWN in SRV + concrete R9G9B9E5_SHAREDEXP in res_desc -> R9G9B9E5Ufloat.
    h.call_srv_x(
        &tex2d_rd(
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            16,
            16,
        ),
        &srv_x_2d(va, DXGI_FORMAT_UNKNOWN),
        0,
    );
    let views = h.host.take_views();
    assert_eq!(views.len(), 1);
    assert_eq!(views[0].1.texture, tex_id);
    assert_eq!(views[0].1.format, Format::R9G9B9E5Ufloat);
    assert_eq!(views[0].1.aspect, TextureAspect::Color);

    // 2. Explicit srv_desc.format overrides res_desc.format.
    h.call_srv_x(
        &tex2d_rd(
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            16,
            16,
        ),
        &srv_x_2d(va, DXGI_FORMAT_R32_UINT),
        1,
    );
    let views = h.host.take_views();
    assert_eq!(views.len(), 1);
    assert_eq!(views[0].1.texture, tex_id);
    assert_eq!(views[0].1.format, Format::R32Uint);

    // 3. Typeless res_desc.format + DXGI_FORMAT_UNKNOWN falls back to entry.format (R32Uint, NOT R32Float).
    h.call_srv_x(
        &tex2d_rd(
            DXGI_FORMAT_R32_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            16,
            16,
        ),
        &srv_x_2d(va, DXGI_FORMAT_UNKNOWN),
        2,
    );
    // Deduplicated against slot 1's R32Uint view, so zero new host views are created.
    assert!(h.host.take_views().is_empty());

    // 4. UNKNOWN res_desc.format + DXGI_FORMAT_UNKNOWN also falls back to entry.format (R32Uint).
    h.call_srv_x(
        &tex2d_rd(
            DXGI_FORMAT_UNKNOWN,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            16,
            16,
        ),
        &srv_x_2d(va, DXGI_FORMAT_UNKNOWN),
        3,
    );
    assert!(h.host.take_views().is_empty());

    // Verify descriptor slot 2 and slot 3 actually received slot 1's R32Uint view, not slot 0's R9G9B9E5Ufloat view.
    let slots = h.heap.state.entry.slots.read().unwrap();
    assert_ne!(slots[0], slots[1]);
    assert_eq!(slots[1], slots[2]);
    assert_eq!(slots[1], slots[3]);
    drop(slots);

    // Clean up unregistered texture ID.
    h.host.destroy_texture(tex_id);
}

#[test]
fn xbox_srv_x_unknown_preserves_depth_stencil_behavior() {
    let h = XboxViewHarness::new(8);
    let ds_usage = TextureUsage {
        sampled: true,
        depth_stencil: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let va_d32s8 = 0x7100_0000u64;
    let tex_d32s8 = h.register_texture_va(va_d32s8, Format::D32FloatS8Uint, ds_usage, 8, 8);
    let va_d32 = 0x7200_0000u64;
    let tex_d32 = h.register_texture_va(va_d32, Format::D32Float, ds_usage, 8, 8);

    // 1. Typeless combined D32S8 res_desc + UNKNOWN SRV -> D32FloatS8Uint Depth.
    h.call_srv_x(
        &tex2d_rd(
            DXGI_FORMAT_R32G8X24_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            8,
            8,
        ),
        &srv_x_2d(va_d32s8, DXGI_FORMAT_UNKNOWN),
        0,
    );
    // 2. Depth-plane res_desc + UNKNOWN SRV -> D32FloatS8Uint Depth (dedups with slot 0).
    h.call_srv_x(
        &tex2d_rd(
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            8,
            8,
        ),
        &srv_x_2d(va_d32s8, DXGI_FORMAT_UNKNOWN),
        1,
    );
    // 3. Stencil-plane res_desc + UNKNOWN SRV -> D32FloatS8Uint Stencil.
    h.call_srv_x(
        &tex2d_rd(
            DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            8,
            8,
        ),
        &srv_x_2d(va_d32s8, DXGI_FORMAT_UNKNOWN),
        2,
    );
    // 4. Concrete D32_FLOAT_S8X24_UINT res_desc + UNKNOWN SRV -> D32FloatS8Uint Depth.
    h.call_srv_x(
        &tex2d_rd(
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            8,
            8,
        ),
        &srv_x_2d(va_d32s8, DXGI_FORMAT_UNKNOWN),
        3,
    );
    // 5. Non-dual D32Float texture with R32_FLOAT res_desc + UNKNOWN SRV still resolves to D32Float.
    h.call_srv_x(
        &tex2d_rd(
            DXGI_FORMAT_R32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            8,
            8,
        ),
        &srv_x_2d(va_d32, DXGI_FORMAT_UNKNOWN),
        4,
    );
    // 6. Non-dual D32Float texture with D32_FLOAT res_desc + UNKNOWN SRV -> D32Float.
    h.call_srv_x(
        &tex2d_rd(
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            8,
            8,
        ),
        &srv_x_2d(va_d32, DXGI_FORMAT_UNKNOWN),
        5,
    );

    let views = h.host.take_views();
    assert_eq!(views.len(), 3);
    assert_eq!(views[0].1.texture, tex_d32s8);
    assert_eq!(views[0].1.format, Format::D32FloatS8Uint);
    assert_eq!(views[0].1.aspect, TextureAspect::Depth);
    assert_eq!(views[1].1.texture, tex_d32s8);
    assert_eq!(views[1].1.format, Format::D32FloatS8Uint);
    assert_eq!(views[1].1.aspect, TextureAspect::Stencil);
    assert_eq!(views[2].1.texture, tex_d32);
    assert_eq!(views[2].1.format, Format::D32Float);
    assert_eq!(views[2].1.aspect, TextureAspect::Depth);

    let slots = h.heap.state.entry.slots.read().unwrap();
    assert_eq!(slots[0], slots[1]);
    assert_eq!(slots[0], slots[3]);
    assert_ne!(slots[0], slots[2]);
    assert_eq!(slots[4], slots[5]);
    drop(slots);

    h.host.destroy_texture(tex_d32s8);
    h.host.destroy_texture(tex_d32);
}

#[test]
fn xbox_uav_x_unknown_uses_res_desc_format_before_entry_format() {
    let h = XboxViewHarness::new(8);
    let usage = TextureUsage {
        sampled: true,
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let va_rgb9e5 = 0x7300_0000u64;
    let tex_rgb9e5 = h.register_texture_va(va_rgb9e5, Format::R9G9B9E5Ufloat, usage, 16, 16);
    let va_r32u = 0x7400_0000u64;
    let tex_r32u = h.register_texture_va(va_r32u, Format::R32Uint, usage, 16, 16);

    // 1. Existing R9G9B9E5Ufloat texture viewed as UAV with UNKNOWN + res_desc R32_UINT -> R32Uint.
    h.call_uav_x(
        &tex2d_rd(
            DXGI_FORMAT_R32_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            16,
            16,
        ),
        &uav_x_2d(va_rgb9e5, DXGI_FORMAT_UNKNOWN),
        0,
    );
    // 2. Explicit uav_desc.format overrides res_desc.format (R32_UINT over R9G9B9E5_SHAREDEXP -> R32Uint).
    h.call_uav_x(
        &tex2d_rd(
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            16,
            16,
        ),
        &uav_x_2d(va_rgb9e5, DXGI_FORMAT_R32_UINT),
        1,
    );
    // 3. Existing R32Uint texture + typeless res_desc.format + UNKNOWN UAV -> falls back to R32Uint.
    h.call_uav_x(
        &tex2d_rd(
            DXGI_FORMAT_R32_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            16,
            16,
        ),
        &uav_x_2d(va_r32u, DXGI_FORMAT_UNKNOWN),
        2,
    );
    // 4. Existing R32Uint texture + R9G9B9E5_SHAREDEXP res_desc.format + UNKNOWN UAV resolves to R9G9B9E5Ufloat
    //    (not silently R32Uint), leaving host storage-image refusal intact.
    let (_, diags) = with_captured_depth_uav_views(|| {
        h.call_uav_x(
            &tex2d_rd(
                DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                16,
                16,
            ),
            &uav_x_2d(va_r32u, DXGI_FORMAT_UNKNOWN),
            3,
        );
    });
    assert!(
        diags.is_empty(),
        "color UAV trace is only emitted when descriptor tracing is enabled"
    );

    let views = h.host.take_views();
    assert_eq!(views.len(), 3);
    assert_eq!(views[0].1.texture, tex_rgb9e5);
    assert_eq!(views[0].1.format, Format::R32Uint);
    assert_eq!(views[1].1.texture, tex_r32u);
    assert_eq!(views[1].1.format, Format::R32Uint);
    assert_eq!(views[2].1.texture, tex_r32u);
    assert_eq!(views[2].1.format, Format::R9G9B9E5Ufloat);

    let slots = h.heap.state.entry.slots.read().unwrap();
    assert_eq!(slots[0], slots[1]);
    assert_ne!(slots[2], slots[3]);
    drop(slots);

    h.host.destroy_texture(tex_rgb9e5);
    h.host.destroy_texture(tex_r32u);
}

#[test]
fn xbox_srv_x_deny_shader_resource_entry_remains_non_sampled() {
    let h = XboxViewHarness::new(4);
    let va_deny = 0x7500_0000u64;
    let deny_usage = TextureUsage {
        sampled: false,
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let tex_deny = h.register_texture_va(va_deny, Format::R32Uint, deny_usage, 8, 8);
    let rd_deny = tex2d_rd(
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        8,
        8,
    );
    // The view format still resolves from res_desc (R9G9B9E5Ufloat), while the host refuses to
    // bind a non-sampled (DENY_SHADER_RESOURCE) texture into an SRV slot.
    let hr = h.call_srv_x_hr(&rd_deny, &srv_x_2d(va_deny, DXGI_FORMAT_UNKNOWN), 0);
    assert_eq!(hr, crate::com::E_FAIL);
    let deny_views = h.host.take_views();
    assert_eq!(deny_views.len(), 1);
    assert_eq!(deny_views[0].1.texture, tex_deny);
    assert_eq!(deny_views[0].1.format, Format::R9G9B9E5Ufloat);
    assert!(
        !h.host.texture_desc(tex_deny).unwrap().usage.sampled,
        "DENY_SHADER_RESOURCE entry stays non-sampled"
    );
    h.host.destroy_texture(tex_deny);
}
