use std::sync::Arc;

use anyhow::{Result, ensure};
use gantry_host_api::HostGpu;
use gantry_host_api::handle::{ComputePipelineId, RootSignatureId};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use nyxia_d3d12::dxil::compile_dxil_to_spirv;
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::ShaderCache;
use nyxia_vfs::{LayeredVfs, TitleVfs};

use super::types::{BENCH_HEIGHT, BENCH_WIDTH, BenchPage};

pub(super) struct PageGpuPipeline {
    _root_sig: RootSignatureId,
    pub(super) pso: ComputePipelineId,
    pub(super) extra_uavs: usize,
    pub(super) with_srv: bool,
}

unsafe fn com_release_ptr(ptr: *mut std::ffi::c_void) {
    if !ptr.is_null() {
        unsafe {
            let vtbl = *(ptr as *const *const nyxia_d3d12::com::IUnknownVtbl);
            ((*vtbl).release)(ptr);
        }
    }
}

/// Reusable D3D12 SM 6.6 bindless (`ResourceDescriptorHeap[]`) compute runner
/// for Page 10 (`dxil-sm66`). Keeps PSO, descriptor heap, and buffers alive across
/// warmup and measured frames so repeated dispatches have zero per-frame setup cost.
pub(super) struct DxilSm66Runner {
    _dev: nyxia_d3d12::com::ComPtr<nyxia_d3d12::ID3D12Device>,
    rs_ptr: *mut std::ffi::c_void,
    pso_ptr: *mut std::ffi::c_void,
    queue_ptr: *mut std::ffi::c_void,
    alloc_ptr: *mut std::ffi::c_void,
    cl_ptr: *mut std::ffi::c_void,
    fence_ptr: *mut std::ffi::c_void,
    cb_buf: *mut std::ffi::c_void,
    srv_buf: *mut std::ffi::c_void,
    uav_buf: *mut std::ffi::c_void,
    rb_buf: *mut std::ffi::c_void,
    heap: *mut std::ffi::c_void,
    cb_va: u64,
    fence_val: u64,
}

impl DxilSm66Runner {
    pub(super) fn new(host: &Arc<dyn HostGpu>, vfs: &LayeredVfs) -> Result<Self> {
        use nyxia_d3d12::blob::ID3DBlob;
        use nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList;
        use nyxia_d3d12::com::{
            IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12DESCRIPTOR_HEAP,
            IID_ID3D12FENCE, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12PIPELINE_STATE,
            IID_ID3D12RESOURCE, IID_ID3D12ROOT_SIGNATURE, S_OK,
        };
        use nyxia_d3d12::fence::ID3D12Fence;
        use nyxia_d3d12::heap::ID3D12DescriptorHeap;
        use nyxia_d3d12::queue::ID3D12CommandQueue;
        use nyxia_d3d12::resource::ID3D12Resource;
        use nyxia_d3d12::types::{
            D3D_ROOT_SIGNATURE_VERSION_1_0, D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
            D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
            D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_BARRIER,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_PARAMETER,
            D3D12_ROOT_PARAMETER_TYPE_CBV, D3D12_ROOT_PARAMETER_UNION, D3D12_ROOT_SIGNATURE_DESC,
            D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED, D3D12_SHADER_BYTECODE,
            D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_VISIBILITY_ALL,
            D3D12_UNORDERED_ACCESS_VIEW_DESC,
        };
        use nyxia_d3d12::win64_d3d12_serialize_root_signature;
        use std::ffi::c_void;

        let shader_path = BenchPage::DxilSm66.nyxs_path();
        let handle = vfs.open(shader_path)?;
        let stat = vfs.stat(shader_path)?;
        let mut dxil_bytes = vec![0u8; stat.size as usize];
        let n = vfs.read_at(&handle, 0, &mut dxil_bytes)?;
        dxil_bytes.truncate(n);

        let dev = nyxia_d3d12::create_device(Arc::clone(host));
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        let mut cb_buf: *mut c_void = std::ptr::null_mut();
        let mut srv_up: *mut c_void = std::ptr::null_mut();
        let mut srv_buf: *mut c_void = std::ptr::null_mut();
        let mut uav_buf: *mut c_void = std::ptr::null_mut();
        let mut rb_buf: *mut c_void = std::ptr::null_mut();
        let mut heap: *mut c_void = std::ptr::null_mut();

        // SAFETY: All COM pointers and descriptors are created and validated through nyxia-d3d12.
        let cb_va = unsafe {
            let dvt = &*dev.vtbl;
            let dp = dev.as_void_ptr();

            let root_param = D3D12_ROOT_PARAMETER {
                parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
                u: D3D12_ROOT_PARAMETER_UNION {
                    descriptor: D3D12_ROOT_DESCRIPTOR {
                        shader_register: 0,
                        register_space: 0,
                    },
                },
                shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
            };
            let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
                num_parameters: 1,
                p_parameters: &root_param,
                num_static_samplers: 0,
                p_static_samplers: std::ptr::null(),
                flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
            };
            let mut rs_blob: *mut c_void = std::ptr::null_mut();
            ensure!(
                win64_d3d12_serialize_root_signature(
                    &rs_desc,
                    D3D_ROOT_SIGNATURE_VERSION_1_0,
                    &mut rs_blob,
                    std::ptr::null_mut(),
                ) == S_OK,
                "D3D12SerializeRootSignature failed for dxil-sm66"
            );
            let rs_b = &*(rs_blob as *const ID3DBlob);
            let rs_hr = (dvt.create_root_signature)(
                dp,
                0,
                ((*rs_b.vtbl).get_buffer_pointer)(rs_blob),
                ((*rs_b.vtbl).get_buffer_size)(rs_blob),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            );
            com_release_ptr(rs_blob);
            ensure!(rs_hr == S_OK, "CreateRootSignature failed: 0x{rs_hr:08X}");

            let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                root_signature: rs_ptr,
                cs: D3D12_SHADER_BYTECODE {
                    shader_bytecode: dxil_bytes.as_ptr() as *const c_void,
                    byte_length: dxil_bytes.len(),
                },
                cached_pso: std::ptr::null(),
                cached_pso_size: 0,
                node_mask: 0,
                flags: 0,
            };
            ensure!(
                (dvt.create_compute_pipeline_state)(
                    dp,
                    &pso_desc,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut pso_ptr,
                ) == S_OK,
                "CreateComputePipelineState failed for dxil-sm66"
            );

            let q_desc = D3D12_COMMAND_QUEUE_DESC {
                ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                priority: 0,
                flags: 0,
                node_mask: 0,
            };
            ensure!(
                (dvt.create_command_queue)(dp, &q_desc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr)
                    == S_OK,
                "CreateCommandQueue failed"
            );
            ensure!(
                (dvt.create_command_allocator)(
                    dp,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &IID_ID3D12COMMAND_ALLOCATOR,
                    &mut alloc_ptr,
                ) == S_OK,
                "CreateCommandAllocator failed"
            );
            ensure!(
                (dvt.create_command_list)(
                    dp,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc_ptr,
                    pso_ptr,
                    &IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut cl_ptr,
                ) == S_OK,
                "CreateCommandList failed"
            );
            ensure!(
                (dvt.create_fence)(dp, 0, 0, &IID_ID3D12FENCE, &mut fence_ptr) == S_OK,
                "CreateFence failed"
            );

            const PALETTE_ENTRIES: usize = 256;
            const LUT_BYTES: u64 = (PALETTE_ENTRIES * 4) as u64;
            let pixel_bytes = (BENCH_WIDTH as u64) * (BENCH_HEIGHT as u64) * 4;
            let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
            let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
            let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

            ensure!(
                (dvt.create_committed_resource)(
                    dp,
                    &upload_hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(256, 0),
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut cb_buf,
                ) == S_OK,
                "CreateCommittedResource cb_buf failed"
            );
            ensure!(
                (dvt.create_committed_resource)(
                    dp,
                    &upload_hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(LUT_BYTES, 0),
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut srv_up,
                ) == S_OK,
                "CreateCommittedResource srv_up failed"
            );
            ensure!(
                (dvt.create_committed_resource)(
                    dp,
                    &default_hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(LUT_BYTES, 0),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut srv_buf,
                ) == S_OK,
                "CreateCommittedResource srv_buf failed"
            );
            ensure!(
                (dvt.create_committed_resource)(
                    dp,
                    &default_hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(
                        pixel_bytes,
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ),
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut uav_buf,
                ) == S_OK,
                "CreateCommittedResource uav_buf failed"
            );
            ensure!(
                (dvt.create_committed_resource)(
                    dp,
                    &readback_hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(pixel_bytes, 0),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut rb_buf,
                ) == S_OK,
                "CreateCommittedResource rb_buf failed"
            );

            // Populate 256-entry RGBA8 palette LUT once.
            let sup_vt = &*(*(srv_up as *const ID3D12Resource)).vtbl;
            let mut sup_map: *mut c_void = std::ptr::null_mut();
            ensure!(
                (sup_vt.map)(srv_up, 0, std::ptr::null(), &mut sup_map) == S_OK,
                "Map srv_up failed"
            );
            let mut palette = [0u32; PALETTE_ENTRIES];
            for (i, slot) in palette.iter_mut().enumerate() {
                let t = (i as f32) / 255.0;
                let r = (20.0 + 180.0 * (0.5 + 0.5 * (t * 6.283_185 + 0.2).sin())) as u32;
                let g = (40.0 + 200.0 * t.powf(0.75)) as u32;
                let b = (70.0 + 175.0 * (0.5 + 0.5 * (t * 4.5 + 1.8).cos())) as u32;
                *slot = 0xFF00_0000 | ((b & 0xFF) << 16) | ((g & 0xFF) << 8) | (r & 0xFF);
            }
            std::ptr::copy_nonoverlapping(
                palette.as_ptr() as *const u8,
                sup_map as *mut u8,
                LUT_BYTES as usize,
            );
            (sup_vt.unmap)(srv_up, 0, std::ptr::null());

            ensure!(
                (dvt.create_descriptor_heap)(
                    dp,
                    &D3D12_DESCRIPTOR_HEAP_DESC {
                        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        num_descriptors: 2,
                        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        node_mask: 0,
                    },
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut heap,
                ) == S_OK,
                "CreateDescriptorHeap failed"
            );
            let hvt = &*(*(heap as *const ID3D12DescriptorHeap)).vtbl;
            let cpu0 = (hvt.get_cpu_handle)(heap);
            let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + 32 };
            (dvt.create_shader_resource_view)(
                dp,
                srv_buf,
                &D3D12_SHADER_RESOURCE_VIEW_DESC {
                    format: 0,
                    view_dimension: 1, // BUFFER
                    shader_4_component_mapping: 0x1688,
                    first_element_or_mip: 0,
                    num_elements_or_mips: PALETTE_ENTRIES as u32,
                    structure_byte_stride: 0,
                },
                cpu0,
            );
            (dvt.create_unordered_access_view)(
                dp,
                uav_buf,
                std::ptr::null_mut(),
                &D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    format: 0,
                    view_dimension: 1, // BUFFER
                    first_element_or_mip: 0,
                    num_elements_or_plane: BENCH_WIDTH * BENCH_HEIGHT,
                    structure_byte_stride: 0,
                },
                cpu1,
            );

            // Upload palette LUT once and transition srv_buf to NON_PIXEL_SHADER_RESOURCE.
            let cl_vt = &*(*(cl_ptr as *const ID3D12GraphicsCommandList)).vtbl;
            (cl_vt.copy_buffer_region)(cl_ptr, srv_buf, 0, srv_up, 0, LUT_BYTES);
            let to_srv = D3D12_RESOURCE_BARRIER::transition(
                srv_buf,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            (cl_vt.resource_barrier)(cl_ptr, 1, &to_srv);
            ensure!((cl_vt.close)(cl_ptr) == S_OK, "CommandList Close failed");

            let q_vt = &*(*(queue_ptr as *const ID3D12CommandQueue)).vtbl;
            let lists = [cl_ptr];
            (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
            ensure!(
                (q_vt.signal)(queue_ptr, fence_ptr, 1) == S_OK,
                "Queue Signal failed"
            );
            let f_vt = &*(*(fence_ptr as *const ID3D12Fence)).vtbl;
            ensure!(
                (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()) == S_OK,
                "Fence SetEventOnCompletion failed"
            );
            com_release_ptr(srv_up);

            let cb_vt = &*(*(cb_buf as *const ID3D12Resource)).vtbl;
            (cb_vt.get_gpu_virtual_address)(cb_buf)
        };

        Ok(Self {
            _dev: dev,
            rs_ptr,
            pso_ptr,
            queue_ptr,
            alloc_ptr,
            cl_ptr,
            fence_ptr,
            cb_buf,
            srv_buf,
            uav_buf,
            rb_buf,
            heap,
            cb_va,
            fence_val: 1,
        })
    }

    pub(super) fn render_frame(
        &mut self,
        width: u32,
        height: u32,
        workload: u32,
        frame_idx: u64,
        out_rgba: &mut Vec<u8>,
    ) -> Result<()> {
        use nyxia_d3d12::allocator::ID3D12CommandAllocator;
        use nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList;
        use nyxia_d3d12::com::S_OK;
        use nyxia_d3d12::fence::ID3D12Fence;
        use nyxia_d3d12::queue::ID3D12CommandQueue;
        use nyxia_d3d12::resource::ID3D12Resource;
        use nyxia_d3d12::types::{
            D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        };
        use std::ffi::c_void;

        let buf_bytes = (width as u64) * (height as u64) * 4;
        // SAFETY: All COM pointers are owned by `self` and valid until `Drop`.
        unsafe {
            let cb_vt = &*(*(self.cb_buf as *const ID3D12Resource)).vtbl;
            let mut cb_map: *mut c_void = std::ptr::null_mut();
            ensure!(
                (cb_vt.map)(self.cb_buf, 0, std::ptr::null(), &mut cb_map) == S_OK,
                "Map cb_buf failed"
            );
            let cb_words: [u32; 8] = [
                width,
                height,
                frame_idx as u32,
                workload,
                0, // srv_idx
                1, // uav_idx
                0,
                0,
            ];
            std::ptr::copy_nonoverlapping(
                cb_words.as_ptr() as *const u8,
                cb_map as *mut u8,
                std::mem::size_of_val(&cb_words),
            );
            (cb_vt.unmap)(self.cb_buf, 0, std::ptr::null());

            let alloc_vt = &*(*(self.alloc_ptr as *const ID3D12CommandAllocator)).vtbl;
            ensure!(
                (alloc_vt.reset)(self.alloc_ptr) == S_OK,
                "CommandAllocator Reset failed"
            );
            let cl_vt = &*(*(self.cl_ptr as *const ID3D12GraphicsCommandList)).vtbl;
            ensure!(
                (cl_vt.reset)(self.cl_ptr, self.alloc_ptr, self.pso_ptr) == S_OK,
                "CommandList Reset failed"
            );

            (cl_vt.set_pipeline_state)(self.cl_ptr, self.pso_ptr);
            (cl_vt.set_compute_root_signature)(self.cl_ptr, self.rs_ptr);
            let heaps = [self.heap];
            (cl_vt.set_descriptor_heaps)(self.cl_ptr, 1, heaps.as_ptr());
            (cl_vt.set_compute_root_constant_buffer_view)(self.cl_ptr, 0, self.cb_va);
            (cl_vt.dispatch)(self.cl_ptr, width.div_ceil(8), height.div_ceil(8), 1);

            let to_src = D3D12_RESOURCE_BARRIER::transition(
                self.uav_buf,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            (cl_vt.resource_barrier)(self.cl_ptr, 1, &to_src);
            (cl_vt.copy_buffer_region)(self.cl_ptr, self.rb_buf, 0, self.uav_buf, 0, buf_bytes);
            let to_uav = D3D12_RESOURCE_BARRIER::transition(
                self.uav_buf,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            (cl_vt.resource_barrier)(self.cl_ptr, 1, &to_uav);
            ensure!(
                (cl_vt.close)(self.cl_ptr) == S_OK,
                "CommandList Close failed"
            );

            let q_vt = &*(*(self.queue_ptr as *const ID3D12CommandQueue)).vtbl;
            let lists = [self.cl_ptr];
            (q_vt.execute_command_lists)(self.queue_ptr, 1, lists.as_ptr());
            self.fence_val += 1;
            ensure!(
                (q_vt.signal)(self.queue_ptr, self.fence_ptr, self.fence_val) == S_OK,
                "Queue Signal failed"
            );
            let f_vt = &*(*(self.fence_ptr as *const ID3D12Fence)).vtbl;
            ensure!(
                (f_vt.set_event_on_completion)(
                    self.fence_ptr,
                    self.fence_val,
                    std::ptr::null_mut()
                ) == S_OK,
                "Fence SetEventOnCompletion failed"
            );

            let rb_vt = &*(*(self.rb_buf as *const ID3D12Resource)).vtbl;
            let mut rb_map: *mut c_void = std::ptr::null_mut();
            ensure!(
                (rb_vt.map)(self.rb_buf, 0, std::ptr::null(), &mut rb_map) == S_OK,
                "Map rb_buf failed"
            );
            out_rgba.resize(buf_bytes as usize, 0);
            std::ptr::copy_nonoverlapping(
                rb_map as *const u8,
                out_rgba.as_mut_ptr(),
                buf_bytes as usize,
            );
            (rb_vt.unmap)(self.rb_buf, 0, std::ptr::null());
        }
        Ok(())
    }
}

impl Drop for DxilSm66Runner {
    fn drop(&mut self) {
        // SAFETY: Releases all D3D12 COM objects created in `new` in reverse creation order.
        unsafe {
            com_release_ptr(self.rb_buf);
            com_release_ptr(self.uav_buf);
            com_release_ptr(self.srv_buf);
            com_release_ptr(self.cb_buf);
            com_release_ptr(self.heap);
            com_release_ptr(self.fence_ptr);
            com_release_ptr(self.cl_ptr);
            com_release_ptr(self.alloc_ptr);
            com_release_ptr(self.queue_ptr);
            com_release_ptr(self.pso_ptr);
            com_release_ptr(self.rs_ptr);
        }
    }
}

pub(super) fn create_page_pipeline(
    host: &Arc<dyn HostGpu>,
    cache: &ShaderCache,
    vfs: &LayeredVfs,
    page: BenchPage,
) -> Result<PageGpuPipeline> {
    let shader_path = page.nyxs_path();
    let handle = vfs.open(shader_path)?;
    let stat = vfs.stat(shader_path)?;
    let mut shader_bytes = vec![0u8; stat.size as usize];
    let n = vfs.read_at(&handle, 0, &mut shader_bytes)?;
    shader_bytes.truncate(n);

    let extra_uavs = match page {
        BenchPage::Temporal | BenchPage::Fsr4Fg => 2,
        _ => 0,
    };
    let with_srv = !matches!(page, BenchPage::Compute | BenchPage::DxilSm6);

    let spirv_words = if page == BenchPage::DxilSm6 {
        let nyrs_root_sig = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Constants {
                    shader_register: 0,
                    register_space: 0,
                    dword_count: 4,
                },
                RootParamMeta::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
            ],
            static_samplers: Vec::new(),
        };
        compile_dxil_to_spirv(&shader_bytes, ShaderStage::Compute, Some(&nyrs_root_sig))?
    } else {
        cache
            .get_or_compile(&shader_bytes, ShaderStage::Compute)?
            .to_vec()
    };

    let mut params = vec![
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        },
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ];
    for i in 0..extra_uavs {
        params.push(RootParameter::Uav {
            shader_register: (1 + i) as u32,
            register_space: 0,
        });
    }
    if with_srv {
        params.push(RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        });
    }

    let root_sig = host.create_root_signature(&RootSignatureDesc::new(&params))?;
    let pso = host.create_compute_pipeline(&ComputePipelineDesc::new(
        root_sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&spirv_words),
            "main",
        ),
    ))?;

    Ok(PageGpuPipeline {
        _root_sig: root_sig,
        pso,
        extra_uavs,
        with_srv,
    })
}
