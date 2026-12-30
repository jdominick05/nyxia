use std::sync::Mutex as StdMutex;

use gantry_host_api::command::ClearColor;
use gantry_host_api::resource::{
    SubresourceRange, TextureAspect, TextureDimension, TextureUsage, TextureViewDimension,
};

use super::*;
use crate::com::ComPtr;
use crate::types::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_GPU_DESCRIPTOR_HANDLE,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_UAV_DIMENSION_BUFFER,
    D3D12_UAV_DIMENSION_TEXTURE1D, D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
    D3D12_UAV_DIMENSION_TEXTURE2D, D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
    D3D12_UAV_DIMENSION_TEXTURE3D, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT,
};

#[derive(Default)]
struct UavRecordedOps {
    views: Vec<TextureViewDesc>,
    barriers: Vec<Barrier>,
    clear_colors: Vec<(TextureId, SubresourceRange, ClearColor)>,
    clear_rts: Vec<TextureViewId>,
    created_buffers: usize,
}

struct UavDimRecordingHost {
    inner: MockHost,
    features: Features,
    ops: StdMutex<UavRecordedOps>,
}

impl UavDimRecordingHost {
    fn new(transfer_clears_and_resolve: bool) -> Arc<Self> {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.transfer_clears_and_resolve = transfer_clears_and_resolve;
        Arc::new(Self {
            inner,
            features,
            ops: StdMutex::new(UavRecordedOps::default()),
        })
    }

    fn ops(&self) -> std::sync::MutexGuard<'_, UavRecordedOps> {
        self.ops.lock().unwrap_or_else(|p| p.into_inner())
    }
}

impl HostGpu for UavDimRecordingHost {
    forward_hostgpu_rest!();

    fn features(&self) -> &Features {
        &self.features
    }

    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        let id = self.inner.create_texture_view(desc)?;
        self.ops().views.push(*desc);
        Ok(id)
    }

    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(list, barriers)?;
        self.ops().barriers.extend_from_slice(barriers);
        Ok(())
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
        assert!(subresource.mip_count >= 1);
        assert!(subresource.layer_count >= 1);
        assert!(
            subresource
                .base_mip
                .checked_add(subresource.mip_count)
                .is_some_and(|end| end <= desc.mip_levels)
        );
        assert!(
            subresource
                .base_layer
                .checked_add(subresource.layer_count)
                .is_some_and(|end| end <= desc.array_layers)
        );
        self.ops().clear_colors.push((texture, subresource, color));
        Ok(())
    }

    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)?;
        self.ops().clear_rts.push(view);
        Ok(())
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

    fn set_root_constants(&self, list: CommandListId, c: RootConstants<'_>) -> GpuResult<()> {
        self.inner.set_root_constants(list, c)
    }

    fn set_root_descriptor(&self, list: CommandListId, d: RootDescriptor) -> GpuResult<()> {
        self.inner.set_root_descriptor(list, d)
    }

    fn set_descriptor_table(&self, list: CommandListId, t: DescriptorTable<'_>) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, t)
    }

    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        let id = self.inner.create_buffer(desc)?;
        self.ops().created_buffers += 1;
        Ok(id)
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
}

#[allow(clippy::too_many_arguments)]
fn make_uav_tex_resource(
    host: &Arc<UavDimRecordingHost>,
    dev: &ID3D12Device,
    res_dim: u32,
    width: u64,
    height: u32,
    depth_or_array: u16,
    mip_levels: u16,
    dxgi_fmt: DXGI_FORMAT,
    extra_flags: u32,
) -> (TextureId, ComPtr<ID3D12Resource>) {
    let format = dxgi_to_format(dxgi_fmt).expect("test format must map");
    let (dimension, depth, array_layers) = match res_dim {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => (TextureDimension::D1, 1, u32::from(depth_or_array)),
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => (TextureDimension::D2, 1, u32::from(depth_or_array)),
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => (TextureDimension::D3, u32::from(depth_or_array), 1),
        _ => panic!("unexpected resource dimension"),
    };
    let tex_id = host
        .create_texture(&TextureDesc {
            width: width as u32,
            height,
            depth,
            array_layers,
            mip_levels: u32::from(mip_levels),
            format,
            sample_count: 1,
            usage: TextureUsage {
                sampled: true,
                unordered_access: true,
                render_target: (extra_flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0,
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
            dimension,
            memory: MemoryClass::Device,
            initial_state: ResourceState::UnorderedAccess,
        })
        .expect("create_texture");
    let rd = D3D12_RESOURCE_DESC {
        dimension: res_dim,
        width,
        height,
        depth_or_array_size: depth_or_array,
        mip_levels,
        format: dxgi_fmt,
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | extra_flags,
        ..Default::default()
    };
    let res = new_resource(
        Arc::clone(host) as Arc<dyn HostGpu>,
        ResourceHandle::Texture { id: tex_id, format },
        rd,
        D3D12_HEAP_PROPERTIES::default(),
        0,
        MemoryClass::Device,
        0,
        &dev.state.upload_tracker,
    );
    (tex_id, res)
}

fn slot_handle(heap: &ID3D12DescriptorHeap, slot: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: heap.state.entry.cpu_base() + slot * DESCRIPTOR_HANDLE_INCREMENT,
    }
}

fn gpu_handle(heap: &ID3D12DescriptorHeap, slot: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    crate::heap::encode_gpu_handle(heap.state.heap_id, slot)
}

fn assert_slot_storage_view(heap: &ID3D12DescriptorHeap, slot: usize) -> TextureViewId {
    match heap.state.entry.slots.read().unwrap()[slot] {
        CpuDescriptorSlot::Shader(Descriptor::StorageTexture(view_id)) => view_id,
        ref other => panic!("slot {slot}: expected StorageTexture, got {other:?}"),
    }
}

fn assert_slot_empty(heap: &ID3D12DescriptorHeap, slot: usize) {
    assert!(
        matches!(
            heap.state.entry.slots.read().unwrap()[slot],
            CpuDescriptorSlot::Empty
        ),
        "slot {slot}: expected Empty"
    );
}

#[test]
fn standard_uav_supports_3d_1d_1darray_and_rejects_invalid() {
    let host = UavDimRecordingHost::new(true);
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Windows,
    );
    let heap = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 20, 0);

    let (tex3d_id, tex3d) = make_uav_tex_resource(
        &host,
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        8,
        8,
        4,
        3,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    let (tex1d_id, tex1d) = make_uav_tex_resource(
        &host,
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        16,
        1,
        1,
        3,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    let (tex1d_arr_id, tex1d_arr) = make_uav_tex_resource(
        &host,
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        16,
        1,
        4,
        2,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    let (_tex2d_id, tex2d) = make_uav_tex_resource(
        &host,
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        8,
        8,
        2,
        2,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let create_uav =
        |res: &ComPtr<ID3D12Resource>, desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>, slot| {
            let p_desc = desc.map_or(std::ptr::null(), |d| d as *const _);
            unsafe {
                dev_create_unordered_access_view(
                    dev.as_void_ptr(),
                    res.as_void_ptr(),
                    std::ptr::null_mut(),
                    p_desc,
                    slot_handle(&heap, slot),
                );
            }
        };

    // 0: 3D null desc -> D3 mip 0, layer_count = 1, full-depth uav_sub.
    create_uav(&tex3d, None, 0);
    // 1: 3D explicit mip 0 full depth (w_size = 4).
    create_uav(
        &tex3d,
        Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            first_element_or_mip: 0,
            num_elements_or_plane: 4,
            structure_byte_stride: 0,
        }),
        1,
    );
    // 2: 3D explicit mip 1 (mip_depth = 2), w_size = u32::MAX -> full depth.
    create_uav(
        &tex3d,
        Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            first_element_or_mip: 1,
            num_elements_or_plane: u32::MAX,
            structure_byte_stride: 0,
        }),
        2,
    );
    // 3: 3D partial W slice (first_w = 1, w_size = 2) -> view created with layer_count = 1, uav_sub = None.
    create_uav(
        &tex3d,
        Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            first_element_or_mip: 1u64 << 32,
            num_elements_or_plane: 2,
            structure_byte_stride: 0,
        }),
        3,
    );
    // 4: 3D partial W slice (first_w = 0, w_size = 2 < mip_depth 4) -> uav_sub = None.
    create_uav(
        &tex3d,
        Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            first_element_or_mip: 0,
            num_elements_or_plane: 2,
            structure_byte_stride: 0,
        }),
        4,
    );
    // 5: 1D null desc -> D1.
    create_uav(&tex1d, None, 5);
    // 6: 1D explicit mip 2.
    create_uav(
        &tex1d,
        Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE1D,
            first_element_or_mip: 2,
            num_elements_or_plane: 0,
            structure_byte_stride: 0,
        }),
        6,
    );
    // 7: 1D array null desc -> D1Array, layer_count = 4.
    create_uav(&tex1d_arr, None, 7);
    // 8: 1D array explicit mip 1, first_layer = 1, count = 2.
    create_uav(
        &tex1d_arr,
        Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
            first_element_or_mip: 1u64 | (1u64 << 32),
            num_elements_or_plane: 2,
            structure_byte_stride: 0,
        }),
        8,
    );

    let views = host.ops().views.clone();
    assert_eq!(views.len(), 9);
    assert_eq!(
        views[0],
        TextureViewDesc {
            texture: tex3d_id,
            dimension: TextureViewDimension::D3,
            format: Format::R8G8B8A8Unorm,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        }
    );
    assert_eq!(views[1].dimension, TextureViewDimension::D3);
    assert_eq!(
        (views[1].base_mip, views[1].base_layer, views[1].layer_count),
        (0, 0, 1)
    );
    assert_eq!(views[2].dimension, TextureViewDimension::D3);
    assert_eq!(
        (views[2].base_mip, views[2].base_layer, views[2].layer_count),
        (1, 0, 1)
    );
    assert_eq!(views[3].dimension, TextureViewDimension::D3);
    assert_eq!(
        (views[3].base_mip, views[3].base_layer, views[3].layer_count),
        (0, 0, 1)
    );
    assert_eq!(views[4].dimension, TextureViewDimension::D3);
    assert_eq!(
        (views[4].base_mip, views[4].base_layer, views[4].layer_count),
        (0, 0, 1)
    );
    assert_eq!(views[5].texture, tex1d_id);
    assert_eq!(views[5].dimension, TextureViewDimension::D1);
    assert_eq!(
        (views[5].base_mip, views[5].base_layer, views[5].layer_count),
        (0, 0, 1)
    );
    assert_eq!(views[6].dimension, TextureViewDimension::D1);
    assert_eq!(
        (views[6].base_mip, views[6].base_layer, views[6].layer_count),
        (2, 0, 1)
    );
    assert_eq!(views[7].texture, tex1d_arr_id);
    assert_eq!(views[7].dimension, TextureViewDimension::D1Array);
    assert_eq!(
        (views[7].base_mip, views[7].base_layer, views[7].layer_count),
        (0, 0, 4)
    );
    assert_eq!(views[8].dimension, TextureViewDimension::D1Array);
    assert_eq!(
        (views[8].base_mip, views[8].base_layer, views[8].layer_count),
        (1, 1, 2)
    );

    for slot in 0..9 {
        let _ = assert_slot_storage_view(&heap, slot);
    }
    assert_eq!(
        heap.state.entry.get_uav_subresource(0),
        Some(UavTextureSubresource {
            base_mip: 0,
            base_layer: 0,
            layer_count: 1,
        })
    );
    assert_eq!(
        heap.state.entry.get_uav_subresource(1),
        Some(UavTextureSubresource {
            base_mip: 0,
            base_layer: 0,
            layer_count: 1,
        })
    );
    assert_eq!(
        heap.state.entry.get_uav_subresource(2),
        Some(UavTextureSubresource {
            base_mip: 1,
            base_layer: 0,
            layer_count: 1,
        })
    );
    assert_eq!(heap.state.entry.get_uav_subresource(3), None);
    assert_eq!(heap.state.entry.get_uav_subresource(4), None);
    assert_eq!(
        heap.state.entry.get_uav_subresource(6),
        Some(UavTextureSubresource {
            base_mip: 2,
            base_layer: 0,
            layer_count: 1,
        })
    );
    assert_eq!(
        heap.state.entry.get_uav_subresource(8),
        Some(UavTextureSubresource {
            base_mip: 1,
            base_layer: 1,
            layer_count: 2,
        })
    );

    // Reject mismatched dimensions and out-of-range mip / array / W-slice indices.
    let bad_cases: &[(
        &ComPtr<ID3D12Resource>,
        D3D12_UNORDERED_ACCESS_VIEW_DESC,
        usize,
    )] = &[
        // Mismatch: 3D resource with D2 view.
        (
            &tex3d,
            D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                first_element_or_mip: 0,
                num_elements_or_plane: 0,
                structure_byte_stride: 0,
            },
            10,
        ),
        // Mismatch: 1D resource with D2Array view.
        (
            &tex1d_arr,
            D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                first_element_or_mip: 0,
                num_elements_or_plane: 1,
                structure_byte_stride: 0,
            },
            11,
        ),
        // Mismatch: 2D resource with D3 view.
        (
            &tex2d,
            D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                first_element_or_mip: 0,
                num_elements_or_plane: 1,
                structure_byte_stride: 0,
            },
            12,
        ),
        // Mismatch: Buffer dimension on texture resource.
        (
            &tex3d,
            D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D12_UAV_DIMENSION_BUFFER,
                first_element_or_mip: 0,
                num_elements_or_plane: 1,
                structure_byte_stride: 0,
            },
            13,
        ),
        // OOB mip on 3D (mip_levels = 3).
        (
            &tex3d,
            D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                first_element_or_mip: 3,
                num_elements_or_plane: 1,
                structure_byte_stride: 0,
            },
            14,
        ),
        // OOB W slice on 3D mip 2 (mip_depth = 1, first_w = 1).
        (
            &tex3d,
            D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                first_element_or_mip: 2u64 | (1u64 << 32),
                num_elements_or_plane: 1,
                structure_byte_stride: 0,
            },
            15,
        ),
        // OOB first_layer on 1DArray (array_layers = 4).
        (
            &tex1d_arr,
            D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
                first_element_or_mip: 4u64 << 32,
                num_elements_or_plane: 1,
                structure_byte_stride: 0,
            },
            16,
        ),
    ];
    for (res, desc, slot) in bad_cases {
        create_uav(res, Some(desc), *slot);
        assert_slot_empty(&heap, *slot);
    }
    assert_eq!(host.ops().views.len(), 9);
}

#[test]
fn xbox_uav_x_populates_subresource_for_d1_d1array_and_full_depth_d3() {
    let host = UavDimRecordingHost::new(true);
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let heap = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, 0);

    let (tex1d_id, _tex1d) = make_uav_tex_resource(
        &host,
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        16,
        1,
        4,
        2,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    let (tex3d_id, _tex3d) = make_uav_tex_resource(
        &host,
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        8,
        8,
        4,
        3,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    let va_1d = 0x0000_0001_0000_0000u64;
    let va_3d = 0x0000_0002_0000_0000u64;
    dev.state.texture_addrs.insert(
        va_1d,
        TextureVaEntry {
            texture_id: tex1d_id,
            format: Format::R8G8B8A8Unorm,
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            width: 16,
            height: 1,
            depth_or_array: 4,
            mip_levels: 2,
        },
    );
    dev.state.texture_addrs.insert(
        va_3d,
        TextureVaEntry {
            texture_id: tex3d_id,
            format: Format::R8G8B8A8Unorm,
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            width: 8,
            height: 8,
            depth_or_array: 4,
            mip_levels: 3,
        },
    );

    let rd_1d = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        width: 16,
        height: 1,
        depth_or_array_size: 4,
        mip_levels: 2,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let rd_3d = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        width: 8,
        height: 8,
        depth_or_array_size: 4,
        mip_levels: 3,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let call_x = |rd: &D3D12_RESOURCE_DESC, uav: &D3D12_UNORDERED_ACCESS_VIEW_DESC_X, slot| unsafe {
        dev_xbox_create_unordered_access_view_x(
            dev.as_void_ptr(),
            rd as *const _ as *mut c_void,
            uav as *const _ as *mut c_void,
            slot_handle(&heap, slot),
        );
    };

    // 0: D1 mip 1 -> uav_sub Some(mip=1, layer=0, count=1).
    call_x(
        &rd_1d,
        &D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE1D,
            first_element_or_mip: 1,
            gpu_virtual_address: va_1d,
            ..Default::default()
        },
        0,
    );
    // 1: D1Array mip 0, first_layer 2, count 2 -> uav_sub Some(0, 2, 2).
    call_x(
        &rd_1d,
        &D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
            first_element_or_mip: 2u64 << 32,
            num_elements_or_plane: 2,
            gpu_virtual_address: va_1d,
            ..Default::default()
        },
        1,
    );
    // 2: D1Array OOB first_layer 4 -> rejected.
    call_x(
        &rd_1d,
        &D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
            first_element_or_mip: 4u64 << 32,
            num_elements_or_plane: 1,
            gpu_virtual_address: va_1d,
            ..Default::default()
        },
        2,
    );
    // 3: D3 full depth (first_w=0, w_size=0) -> uav_sub Some(0, 0, 1).
    call_x(
        &rd_3d,
        &D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            first_element_or_mip: 0,
            num_elements_or_plane: 0,
            gpu_virtual_address: va_3d,
            ..Default::default()
        },
        3,
    );
    // 4: D3 partial W (first_w=1, w_size=2) -> view created, uav_sub None.
    call_x(
        &rd_3d,
        &D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            first_element_or_mip: 1u64 << 32,
            num_elements_or_plane: 2,
            gpu_virtual_address: va_3d,
            ..Default::default()
        },
        4,
    );
    // 5: D3 OOB first_w=4 -> rejected.
    call_x(
        &rd_3d,
        &D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            first_element_or_mip: 4u64 << 32,
            num_elements_or_plane: 1,
            gpu_virtual_address: va_3d,
            ..Default::default()
        },
        5,
    );

    assert_eq!(
        heap.state.entry.get_uav_subresource(0),
        Some(UavTextureSubresource {
            base_mip: 1,
            base_layer: 0,
            layer_count: 1,
        })
    );
    assert_eq!(
        heap.state.entry.get_uav_subresource(1),
        Some(UavTextureSubresource {
            base_mip: 0,
            base_layer: 2,
            layer_count: 2,
        })
    );
    assert_slot_empty(&heap, 2);
    assert_eq!(
        heap.state.entry.get_uav_subresource(3),
        Some(UavTextureSubresource {
            base_mip: 0,
            base_layer: 0,
            layer_count: 1,
        })
    );
    let _ = assert_slot_storage_view(&heap, 4);
    assert_eq!(heap.state.entry.get_uav_subresource(4), None);
    assert_slot_empty(&heap, 5);
    assert_eq!(host.ops().views.len(), 4);
    assert_eq!(host.ops().views[1].dimension, TextureViewDimension::D1Array);
    assert_eq!(host.ops().views[3].dimension, TextureViewDimension::D3);
    assert_eq!(host.ops().views[3].layer_count, 1);
}

#[test]
fn clear_uav_records_exact_ranges_for_3d_1d_and_arrays_and_skips_partial_3d() {
    let host = UavDimRecordingHost::new(true);
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Windows,
    );
    let cpu_heap = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, 0);
    let gpu_heap = make_owned_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        8,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let cl = new_command_list(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cmdlist");

    let (tex3d_id, tex3d) = make_uav_tex_resource(
        &host,
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        8,
        8,
        4,
        3,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    let (tex1d_id, tex1d) = make_uav_tex_resource(
        &host,
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        16,
        1,
        4,
        2,
        DXGI_FORMAT_R32_UINT,
        0,
    );
    let (tex2d_arr_id, tex2d_arr) = make_uav_tex_resource(
        &host,
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        8,
        8,
        4,
        2,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    );

    let create_uav =
        |res: &ComPtr<ID3D12Resource>, desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC, slot| unsafe {
            dev_create_unordered_access_view(
                dev.as_void_ptr(),
                res.as_void_ptr(),
                std::ptr::null_mut(),
                desc,
                slot_handle(&cpu_heap, slot),
            );
        };
    // 0: 3D full-depth mip 1.
    create_uav(
        &tex3d,
        &D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            first_element_or_mip: 1,
            num_elements_or_plane: 0,
            structure_byte_stride: 0,
        },
        0,
    );
    // 1: 3D partial W (first_w=1, w_size=1) -> must NOT clear!
    create_uav(
        &tex3d,
        &D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            first_element_or_mip: 1u64 << 32,
            num_elements_or_plane: 1,
            structure_byte_stride: 0,
        },
        1,
    );
    // 2: 1D single-layer uint.
    create_uav(
        &tex1d,
        &D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R32_UINT,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE1D,
            first_element_or_mip: 0,
            num_elements_or_plane: 0,
            structure_byte_stride: 0,
        },
        2,
    );
    // 3: 1DArray uint (first_layer=1, count=2, mip=1).
    create_uav(
        &tex1d,
        &D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R32_UINT,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
            first_element_or_mip: 1u64 | (1u64 << 32),
            num_elements_or_plane: 2,
            structure_byte_stride: 0,
        },
        3,
    );
    // 4: 2DArray float (first_layer=1, count=2, mip=0).
    create_uav(
        &tex2d_arr,
        &D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            first_element_or_mip: 1u64 << 32,
            num_elements_or_plane: 2,
            structure_byte_stride: 0,
        },
        4,
    );

    let float_color = [0.25f32, 0.5, 0.75, 1.0];
    let uint_color = [7u32, 0, 0, 0];
    unsafe {
        let vtbl = &*(*cl.as_ptr()).vtbl;
        let raw_cl = cl.as_ptr() as *mut c_void;
        (vtbl.clear_unordered_access_view_float)(
            raw_cl,
            gpu_handle(&gpu_heap, 0),
            slot_handle(&cpu_heap, 0),
            tex3d.as_void_ptr(),
            &float_color,
            0,
            std::ptr::null(),
        );
        (vtbl.clear_unordered_access_view_float)(
            raw_cl,
            gpu_handle(&gpu_heap, 1),
            slot_handle(&cpu_heap, 1),
            tex3d.as_void_ptr(),
            &float_color,
            0,
            std::ptr::null(),
        );
        (vtbl.clear_unordered_access_view_uint)(
            raw_cl,
            gpu_handle(&gpu_heap, 2),
            slot_handle(&cpu_heap, 2),
            tex1d.as_void_ptr(),
            &uint_color,
            0,
            std::ptr::null(),
        );
        (vtbl.clear_unordered_access_view_uint)(
            raw_cl,
            gpu_handle(&gpu_heap, 3),
            slot_handle(&cpu_heap, 3),
            tex1d.as_void_ptr(),
            &uint_color,
            0,
            std::ptr::null(),
        );
        (vtbl.clear_unordered_access_view_float)(
            raw_cl,
            gpu_handle(&gpu_heap, 4),
            slot_handle(&cpu_heap, 4),
            tex2d_arr.as_void_ptr(),
            &float_color,
            0,
            std::ptr::null(),
        );
    }

    let ops = host.ops();
    assert_eq!(ops.clear_rts.len(), 0);
    assert_eq!(ops.created_buffers, 0);
    assert_eq!(
        ops.clear_colors,
        vec![
            (
                tex3d_id,
                SubresourceRange {
                    aspect: TextureAspect::Color,
                    base_mip: 1,
                    mip_count: 1,
                    base_layer: 0,
                    layer_count: 1,
                },
                ClearColor::Float(float_color),
            ),
            (
                tex1d_id,
                SubresourceRange {
                    aspect: TextureAspect::Color,
                    base_mip: 0,
                    mip_count: 1,
                    base_layer: 0,
                    layer_count: 1,
                },
                ClearColor::Uint(uint_color),
            ),
            (
                tex1d_id,
                SubresourceRange {
                    aspect: TextureAspect::Color,
                    base_mip: 1,
                    mip_count: 1,
                    base_layer: 1,
                    layer_count: 2,
                },
                ClearColor::Uint(uint_color),
            ),
            (
                tex2d_arr_id,
                SubresourceRange {
                    aspect: TextureAspect::Color,
                    base_mip: 0,
                    mip_count: 1,
                    base_layer: 1,
                    layer_count: 2,
                },
                ClearColor::Float(float_color),
            ),
        ]
    );
    // 4 clears * (UAV->CopyDest + CopyDest->UAV) = 8 barriers, each matching its range.
    assert_eq!(ops.barriers.len(), 8);
    for (idx, (_, expected_range, _)) in ops.clear_colors.iter().enumerate() {
        let to_dst = ops.barriers[idx * 2];
        let to_uav = ops.barriers[idx * 2 + 1];
        assert_eq!(
            to_dst,
            Barrier::texture(
                ops.clear_colors[idx].0,
                *expected_range,
                ResourceState::UnorderedAccess,
                ResourceState::CopyDest,
            )
        );
        assert_eq!(
            to_uav,
            Barrier::texture(
                ops.clear_colors[idx].0,
                *expected_range,
                ResourceState::CopyDest,
                ResourceState::UnorderedAccess,
            )
        );
    }
    drop(ops);
    drop(cl);

    // Without transfer_clears_and_resolve, 3D and multi-layer 2DArray clears fill every slice and
    // layer from one staging buffer each, never through an RT clear.
    let no_fast_host = UavDimRecordingHost::new(false);
    let no_fast_dev = create_device_with_callbacks_and_origin(
        Arc::clone(&no_fast_host) as Arc<dyn HostGpu>,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Windows,
    );
    let nf_cpu = make_owned_heap(&no_fast_dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, 0);
    let nf_gpu = make_owned_heap(
        &no_fast_dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let nf_cl = new_command_list(
        Arc::clone(&no_fast_host) as Arc<dyn HostGpu>,
        Arc::clone(&no_fast_dev.state.descriptors),
        Arc::clone(&no_fast_dev.state.buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cmdlist");
    let (_, nf_tex3d) = make_uav_tex_resource(
        &no_fast_host,
        &no_fast_dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        4,
        4,
        4,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    );
    let (_, nf_tex2d_arr) = make_uav_tex_resource(
        &no_fast_host,
        &no_fast_dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        4,
        4,
        2,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    );
    unsafe {
        dev_create_unordered_access_view(
            no_fast_dev.as_void_ptr(),
            nf_tex3d.as_void_ptr(),
            std::ptr::null_mut(),
            std::ptr::null(),
            slot_handle(&nf_cpu, 0),
        );
        dev_create_unordered_access_view(
            no_fast_dev.as_void_ptr(),
            nf_tex2d_arr.as_void_ptr(),
            std::ptr::null_mut(),
            std::ptr::null(),
            slot_handle(&nf_cpu, 1),
        );
        let vtbl = &*(*nf_cl.as_ptr()).vtbl;
        let raw_cl = nf_cl.as_ptr() as *mut c_void;
        (vtbl.clear_unordered_access_view_float)(
            raw_cl,
            gpu_handle(&nf_gpu, 0),
            slot_handle(&nf_cpu, 0),
            nf_tex3d.as_void_ptr(),
            &float_color,
            0,
            std::ptr::null(),
        );
        (vtbl.clear_unordered_access_view_float)(
            raw_cl,
            gpu_handle(&nf_gpu, 1),
            slot_handle(&nf_cpu, 1),
            nf_tex2d_arr.as_void_ptr(),
            &float_color,
            0,
            std::ptr::null(),
        );
    }
    let nf_ops = no_fast_host.ops();
    assert_eq!(nf_ops.clear_colors.len(), 0);
    assert_eq!(nf_ops.clear_rts.len(), 0);
    assert_eq!(nf_ops.created_buffers, 2);
    assert_eq!(nf_ops.barriers.len(), 4);
}
