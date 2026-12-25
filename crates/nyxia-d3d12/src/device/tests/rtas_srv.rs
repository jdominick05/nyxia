use std::sync::atomic::AtomicBool;

use gantry_host_api::descriptor::{BufferView, Descriptor};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};

use super::*;
use crate::com::{ComPtr, E_FAIL, E_INVALIDARG, IID_ID3D12DESCRIPTOR_HEAP, S_OK};
use crate::heap::{CpuDescriptorSlot, DESCRIPTOR_HANDLE_INCREMENT, ID3D12DescriptorHeap};
use crate::resource::{ResourceHandle, new_resource};
use crate::trace::format_create_rtas_srv_trace;
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_SHADER_RESOURCE_VIEW_DESC_X, D3D12_SRV_DIMENSION_BUFFER,
    D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE, DXGI_FORMAT_UNKNOWN,
};

struct FailingDescriptorWriteHost {
    inner: MockHost,
    fail_writes: AtomicBool,
}

impl FailingDescriptorWriteHost {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: MockHost::new(),
            fail_writes: AtomicBool::new(false),
        })
    }
}

impl HostGpu for FailingDescriptorWriteHost {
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
        if self.fail_writes.load(Ordering::Acquire) {
            return Err(GpuError::DeviceLost);
        }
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

fn encode_raw_vsharp_words(bv: BufferView) -> [u32; 4] {
    assert_eq!(bv.stride, 0);
    assert_eq!(bv.format, None);
    [
        bv.address as u32,
        ((bv.address >> 32) as u32) & 0xFFFF,
        bv.size as u32,
        0,
    ]
}

fn create_srv_heap(
    dev: &ComPtr<ID3D12Device>,
    num_descriptors: u32,
) -> ComPtr<ID3D12DescriptorHeap> {
    let dvt = unsafe { &*dev.vtbl };
    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors,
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
    unsafe { ComPtr::from_raw_owned(heap_raw as *mut ID3D12DescriptorHeap) }
}

fn read_slot_bv(dev: &ID3D12Device, handle: D3D12_CPU_DESCRIPTOR_HANDLE) -> BufferView {
    let resolved = dev
        .state
        .descriptors
        .resolve_cpu_handle(handle)
        .expect("resolve descriptor slot");
    let guard = resolved.entry.slots.read().unwrap();
    match guard[resolved.slot as usize] {
        CpuDescriptorSlot::Shader(Descriptor::Buffer(bv)) => bv,
        other => panic!("expected Buffer descriptor, got {other:?}"),
    }
}

#[test]
fn create_shader_resource_view_rtas_dim11_xbox_and_windows() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());

    // 1. Xbox-origin device
    let xbox_dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let dvt = unsafe { &*xbox_dev.vtbl };
    let heap = create_srv_heap(&xbox_dev, 16);
    let hvt = unsafe { &*heap.vtbl };
    let base_cpu = unsafe { (hvt.get_cpu_handle)(heap.as_void_ptr()) };
    let cpu = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: base_cpu.ptr + slot * DESCRIPTOR_HANDLE_INCREMENT,
    };

    // Create a non-null buffer resource to prove dim==11 does NOT fall through into
    // `ResourceHandle::Buffer` (which would misinterpret `Location` as `first_element * elem_bytes`).
    let buf_id = host
        .create_buffer(&BufferDesc::new(
            4096,
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
        ))
        .expect("buf");
    let buf_addr = host.buffer_address(buf_id).expect("buf addr");
    let buf_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(buf_id),
        D3D12_RESOURCE_DESC::buffer(4096, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        buf_addr,
        &xbox_dev.state.upload_tracker,
    );

    let rtas_desc = |location: u64| D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: location,
        num_elements_or_mips: 0,
        structure_byte_stride: 0,
    };

    let valid_va: u64 = 0x0000_0007_1234_5600;
    let valid_desc = rtas_desc(valid_va);
    let zero_desc = rtas_desc(0);
    let misalign_desc = rtas_desc(0x0000_0007_1234_5602);
    let above_48_desc = rtas_desc(0x0001_0000_0000_1000);
    let non_canon_47_desc = rtas_desc(0x0000_8000_0000_1000);

    unsafe {
        // Null resource + valid aligned 48-bit Location -> [lo, hi, 0, 0]
        (dvt.create_shader_resource_view)(
            xbox_dev.as_void_ptr(),
            std::ptr::null_mut(),
            &valid_desc,
            cpu(0),
        );
        // Non-null buffer resource + dim==11 + valid Location -> still [lo, hi, 0, 0]
        (dvt.create_shader_resource_view)(
            xbox_dev.as_void_ptr(),
            buf_res.as_void_ptr(),
            &valid_desc,
            cpu(1),
        );
        // Pre-populate slots 2..=5 with valid RTAS views, then overwrite with invalid locations
        // to ensure fail-closed overwrites with [0, 0, 0, 0].
        for s in 2..=5 {
            (dvt.create_shader_resource_view)(
                xbox_dev.as_void_ptr(),
                std::ptr::null_mut(),
                &valid_desc,
                cpu(s),
            );
            assert_eq!(
                read_slot_bv(&xbox_dev, cpu(s)),
                BufferView::raw(valid_va, 0)
            );
        }
        (dvt.create_shader_resource_view)(
            xbox_dev.as_void_ptr(),
            std::ptr::null_mut(),
            &zero_desc,
            cpu(2),
        );
        (dvt.create_shader_resource_view)(
            xbox_dev.as_void_ptr(),
            std::ptr::null_mut(),
            &misalign_desc,
            cpu(3),
        );
        (dvt.create_shader_resource_view)(
            xbox_dev.as_void_ptr(),
            std::ptr::null_mut(),
            &above_48_desc,
            cpu(4),
        );
        (dvt.create_shader_resource_view)(
            xbox_dev.as_void_ptr(),
            std::ptr::null_mut(),
            &non_canon_47_desc,
            cpu(5),
        );
    }

    assert_eq!(
        encode_raw_vsharp_words(read_slot_bv(&xbox_dev, cpu(0))),
        [0x1234_5600, 0x0007, 0, 0]
    );
    assert_eq!(
        encode_raw_vsharp_words(read_slot_bv(&xbox_dev, cpu(1))),
        [0x1234_5600, 0x0007, 0, 0]
    );
    for s in 2..=5 {
        assert_eq!(
            encode_raw_vsharp_words(read_slot_bv(&xbox_dev, cpu(s))),
            [0, 0, 0, 0],
            "invalid RTAS location in slot {s} must fail closed to [0, 0, 0, 0]"
        );
    }

    // 2. Non-Xbox (Windows-origin) device MUST fail closed to [0, 0, 0, 0] for both null and
    //    non-null resources.
    let win_dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Windows,
    );
    let wdvt = unsafe { &*win_dev.vtbl };
    let wheap = create_srv_heap(&win_dev, 4);
    let whvt = unsafe { &*wheap.vtbl };
    let wbase_cpu = unsafe { (whvt.get_cpu_handle)(wheap.as_void_ptr()) };
    let wcpu = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: wbase_cpu.ptr + slot * DESCRIPTOR_HANDLE_INCREMENT,
    };

    unsafe {
        (wdvt.create_shader_resource_view)(
            win_dev.as_void_ptr(),
            std::ptr::null_mut(),
            &valid_desc,
            wcpu(0),
        );
        (wdvt.create_shader_resource_view)(
            win_dev.as_void_ptr(),
            buf_res.as_void_ptr(),
            &valid_desc,
            wcpu(1),
        );
    }
    assert_eq!(
        encode_raw_vsharp_words(read_slot_bv(&win_dev, wcpu(0))),
        [0, 0, 0, 0]
    );
    assert_eq!(
        encode_raw_vsharp_words(read_slot_bv(&win_dev, wcpu(1))),
        [0, 0, 0, 0]
    );

    // 3. Compact NYXIA_TRACE_D3D12 formatter sanity check.
    let trace_line =
        format_create_rtas_srv_trace(xbox_dev.as_void_ptr(), false, cpu(0), valid_va, "written");
    assert!(trace_line.contains("CreateShaderResourceView(slot=18"));
    assert!(trace_line.contains("dim=11"));
    assert!(trace_line.contains("location=0x712345600"));
    assert!(trace_line.contains("status=written"));
}

#[test]
fn create_shader_resource_view_x_rtas_dim11() {
    let host_impl = FailingDescriptorWriteHost::new();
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
    let heap = create_srv_heap(&dev, 16);
    let hvt = unsafe { &*heap.vtbl };
    let base_cpu = unsafe { (hvt.get_cpu_handle)(heap.as_void_ptr()) };
    let cpu = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: base_cpu.ptr + slot * DESCRIPTOR_HANDLE_INCREMENT,
    };

    let run_x = |res_desc: Option<&D3D12_RESOURCE_DESC>,
                 srv_desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC_X>,
                 slot: usize|
     -> (HRESULT, &'static str) {
        let mut trace = XboxCreateSrvXTrace {
            desc: None,
            status: "init",
            inline_meta: None,
        };
        let hr = unsafe {
            xbox_create_shader_resource_view_x_inner(
                dev.as_void_ptr(),
                res_desc.map_or(std::ptr::null(), |r| r as *const _),
                srv_desc.map_or(std::ptr::null(), |s| s as *const _),
                cpu(slot),
                &mut trace,
            )
        };
        (hr, trace.status)
    };

    let valid_va_first: u64 = 0x0000_0005_ABCD_EF00;
    let valid_va_gva: u64 = 0x0000_0006_1122_3300;
    let buf_res_desc = D3D12_RESOURCE_DESC::buffer(4096, 0);

    // 1. Null p_srv_desc_x is still rejected.
    assert_eq!(run_x(None, None, 0), (E_INVALIDARG, "skipped-null-desc"));
    assert_eq!(
        run_x(Some(&buf_res_desc), None, 0),
        (E_INVALIDARG, "skipped-null-desc")
    );

    // 2. Non-dim-11 with null p_resource_desc is still rejected.
    let buf_srv_x = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        ..Default::default()
    };
    assert_eq!(
        run_x(None, Some(&buf_srv_x), 0),
        (E_INVALIDARG, "skipped-null-desc")
    );

    // 3. dim==11 with NULL p_resource_desc and valid `first_element_or_mip` -> written.
    let rtas_first = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        view_dimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        first_element_or_mip: valid_va_first,
        gpu_virtual_address: valid_va_gva, // first_element_or_mip takes precedence
        ..Default::default()
    };
    assert_eq!(run_x(None, Some(&rtas_first), 0), (S_OK, "written"));
    assert_eq!(
        encode_raw_vsharp_words(read_slot_bv(&dev, cpu(0))),
        [0xABCD_EF00, 0x0005, 0, 0]
    );

    // 4. dim==11 with NULL p_resource_desc and `first_element_or_mip == 0` falls back to `gpu_virtual_address`.
    let rtas_gva = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        view_dimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        first_element_or_mip: 0,
        gpu_virtual_address: valid_va_gva,
        ..Default::default()
    };
    assert_eq!(run_x(None, Some(&rtas_gva), 1), (S_OK, "written"));
    assert_eq!(
        encode_raw_vsharp_words(read_slot_bv(&dev, cpu(1))),
        [0x1122_3300, 0x0006, 0, 0]
    );

    // 5. dim==11 with NON-NULL p_resource_desc still writes raw RTAS guest VA.
    assert_eq!(
        run_x(Some(&buf_res_desc), Some(&rtas_first), 2),
        (S_OK, "written")
    );
    assert_eq!(
        encode_raw_vsharp_words(read_slot_bv(&dev, cpu(2))),
        [0xABCD_EF00, 0x0005, 0, 0]
    );

    // 6. Zero, misaligned, >48-bit, and non-canonical bit-47 fail closed to [0, 0, 0, 0] with "null-written".
    let invalid_cases = [
        D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            view_dimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
            first_element_or_mip: 0,
            gpu_virtual_address: 0,
            ..Default::default()
        },
        D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            view_dimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
            first_element_or_mip: 0x0000_0005_ABCD_EF02,
            ..Default::default()
        },
        D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            view_dimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
            first_element_or_mip: 0x0001_0000_0000_1000,
            ..Default::default()
        },
        D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            view_dimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
            first_element_or_mip: 0x0000_8000_0000_1000,
            ..Default::default()
        },
    ];
    for (idx, desc_x) in invalid_cases.iter().enumerate() {
        let slot = 3 + idx;
        assert_eq!(run_x(None, Some(&rtas_first), slot), (S_OK, "written"));
        assert_eq!(run_x(None, Some(desc_x), slot), (S_OK, "null-written"));
        assert_eq!(
            encode_raw_vsharp_words(read_slot_bv(&dev, cpu(slot))),
            [0, 0, 0, 0],
            "invalid RTAS SRV_X case {idx} must overwrite with [0, 0, 0, 0]"
        );
    }

    // 7. Host write failure reports E_FAIL and "host-write-failed".
    host_impl.fail_writes.store(true, Ordering::Release);
    assert_eq!(
        run_x(None, Some(&rtas_first), 7),
        (E_FAIL, "host-write-failed")
    );
    host_impl.fail_writes.store(false, Ordering::Release);
}
