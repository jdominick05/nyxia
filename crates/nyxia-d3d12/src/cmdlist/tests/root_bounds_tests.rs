//! Unit tests for placed-buffer logical-extent clamping on root descriptors (`#731` item 3).

use super::*;
use crate::com::IID_ID3D12RESOURCE;
use crate::device::{
    DeviceOrigin, create_device_with_callbacks_and_origin, dev_xbox_create_placed_resource_x,
};
use crate::exports::{
    BackingAlias, BackingAliasResolver, GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation,
};
use crate::root_sig::new_root_signature;
use crate::types::{
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
};
use gantry_host_api::pipeline::RootSignatureDesc;

struct NoopPin;
impl GuestMemoryPin for NoopPin {}

struct AlwaysPin;
impl GuestMemoryPinner for AlwaysPin {
    fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        Some(Box::new(NoopPin))
    }
}

fn root_sig_with_cbv_srv_uav(
    host: &Arc<dyn HostGpu>,
) -> ComPtr<crate::root_sig::ID3D12RootSignature> {
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("create root signature");
    new_root_signature(
        Arc::clone(host),
        rs_id,
        vec![
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        Vec::new(),
    )
}

#[test]
fn placed_buffer_extent_registry_tracks_lifo_overlap_large_and_aliases() {
    let dest_base: u64 = 0x4000_0000;
    let backing_base: u64 = 0x5000_0000;
    let alias_span: u64 = 0x10_0000;
    let resolver: BackingAliasResolver = Arc::new(move |va: u64, _size: u64| {
        if va >= dest_base && va < dest_base + alias_span {
            BackingAlias::ContiguousBacking {
                backing_va: backing_base + (va - dest_base),
            }
        } else {
            BackingAlias::NotAliased
        }
    });
    let reg = BufferAddressRegistry::with_backing_alias_resolver(Some(resolver));

    // Zero base or zero size are ignored.
    assert_eq!(reg.insert_placed_extent(0, 4096), None);
    assert_eq!(reg.insert_placed_extent(0x1000_0000, 0), None);
    assert_eq!(reg.resolve_placed_remaining(0), None);
    assert_eq!(reg.live_placed_extent_count(), 0);

    // Basic small placed buffer.
    let base = 0x1000_0000u64;
    let outer = reg
        .insert_placed_extent(base, 4096)
        .expect("outer placed extent");
    assert_eq!(reg.resolve_placed_remaining(base), Some(4096));
    assert_eq!(reg.resolve_placed_remaining(base + 512), Some(3584));
    assert_eq!(reg.resolve_placed_remaining(base + 4095), Some(1));
    assert_eq!(reg.resolve_placed_remaining(base + 4096), None);

    // LIFO overlap: newer nested extent wins until removed, then older extent resumes.
    let inner = reg
        .insert_placed_extent(base + 1024, 512)
        .expect("inner placed extent");
    assert_eq!(reg.resolve_placed_remaining(base + 1280), Some(256));
    reg.remove_placed_extent(inner);
    assert_eq!(reg.resolve_placed_remaining(base + 1280), Some(2816));

    // Large (> 16 MiB) placed buffer.
    let large_base = 0x2000_0000u64;
    let large_size = 32 * 1024 * 1024u64;
    let large_tok = reg
        .insert_placed_extent(large_base, large_size)
        .expect("large placed extent");
    assert_eq!(
        reg.resolve_placed_remaining(large_base + 4096),
        Some(large_size - 4096)
    );
    assert_eq!(reg.resolve_placed_remaining(large_base + large_size), None);

    // Sparse alias lookup: direct `dest_va` registration takes precedence; otherwise falls back to
    // `backing_va` when aliased.
    let backing_tok = reg
        .insert_placed_extent(backing_base, 8192)
        .expect("backing placed extent");
    assert_eq!(
        reg.resolve_placed_remaining(dest_base + 256),
        Some(8192 - 256)
    );
    let dest_tok = reg
        .insert_placed_extent(dest_base, 2048)
        .expect("dest placed extent");
    assert_eq!(
        reg.resolve_placed_remaining(dest_base + 256),
        Some(2048 - 256)
    );

    reg.remove_placed_extent(dest_tok);
    reg.remove_placed_extent(backing_tok);
    reg.remove_placed_extent(large_tok);
    reg.remove_placed_extent(outer);
    assert_eq!(reg.live_placed_extent_count(), 0);
    assert_eq!(reg.resolve_placed_remaining(base), None);
    assert_eq!(reg.resolve_placed_remaining(dest_base + 256), None);
}

#[test]
fn xbox_root_descriptor_clamps_to_placed_buffer_logical_remainder_and_restores_on_release() {
    const ALIGN: usize = 64 * 1024;
    const SLAB_SIZE: usize = 1024 * 1024; // 1 MiB mock UMA slab
    const PLACED_OFFSET: u64 = 4096;
    const PLACED_SIZE: u64 = 4096;
    const PAGE_READWRITE: u32 = 0x04;

    // Allocate a 64 KiB-aligned guest backing slab.
    let mut backing = vec![0u8; SLAB_SIZE + ALIGN];
    let raw_ptr = backing.as_mut_ptr() as usize;
    let slab_base = (raw_ptr + ALIGN - 1) & !(ALIGN - 1);
    let slab_base_u64 = slab_base as u64;
    let placed_va = slab_base_u64 + PLACED_OFFSET;

    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if (slab_base..slab_base + SLAB_SIZE).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: slab_base,
                allocation_size: SLAB_SIZE,
                region_base: slab_base,
                region_size: SLAB_SIZE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else {
            None
        }
    });

    let host = Arc::new(ReplayTestHost::new());
    *host.import_align.lock().unwrap() = Some(ALIGN as u64);
    let host_dyn: Arc<dyn HostGpu> = host.clone();

    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host_dyn),
        None,
        Some(query),
        None,
        Some(Arc::new(AlwaysPin)),
        None,
        DeviceOrigin::Xbox,
    );

    // Place a small 4 KiB buffer inside the 1 MiB UMA slab via `CreatePlacedResourceX`.
    // `resolve_or_import_slab_with_va` imports the entire 1 MiB slab and aliases the placed
    // resource onto it (`buffer-uma-alias`).
    let desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: PLACED_SIZE,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: crate::types::DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let mut res_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        dev_xbox_create_placed_resource_x(
            dev.as_void_ptr(),
            placed_va as usize,
            &desc as *const D3D12_RESOURCE_DESC as usize,
            D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
            0,
            &IID_ID3D12RESOURCE as *const crate::com::GUID as usize,
            &mut res_ptr as *mut *mut c_void as usize,
            0,
            0,
            0,
            0,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!res_ptr.is_null());
    assert_eq!(dev.state.buffer_addrs.live_placed_extent_count(), 1);

    let imported = host.imported_descs.lock().unwrap().clone();
    assert_eq!(imported.len(), 1);
    let (slab_buf_id, slab_desc) = imported[0];
    assert_eq!(slab_desc.size, SLAB_SIZE as u64);
    let slab_bda = host_dyn.buffer_address(slab_buf_id).expect("slab bda");

    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host_dyn),
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.buffer_addrs),
        Arc::clone(&dev.state.dual_depth_uav_textures),
        Some(Arc::clone(&dev.state.uma_importer)),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let rs = root_sig_with_cbv_srv_uav(&host_dyn);
    let cl_ptr = cl.as_void_ptr();
    let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };

    unsafe {
        (xvt.set_compute_root_signature)(cl_ptr, rs.as_void_ptr());
        // 1. Offset 0 inside placed buffer -> clamped to full logical width (4096), not 1 MiB.
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 2, placed_va);
        // 2. Offset 4000 inside placed buffer -> clamped to 96 (< ROOT_DESC_MIN_SPAN).
        (xvt.set_compute_root_shader_resource_view)(cl_ptr, 1, placed_va + 4000);
        // 3. VA past the placed buffer end (no covering placed resource) -> preserves slab remainder.
        (xvt.set_compute_root_constant_buffer_view)(cl_ptr, 0, placed_va + PLACED_SIZE);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(
            rec.compute_root
                .descriptors
                .get(&2)
                .map(|&(a, s, id, _)| (a, s, id)),
            Some((slab_bda + PLACED_OFFSET, PLACED_SIZE, Some(slab_buf_id)))
        );
        assert_eq!(
            rec.compute_root
                .descriptors
                .get(&1)
                .map(|&(a, s, id, _)| (a, s, id)),
            Some((
                slab_bda + PLACED_OFFSET + 4000,
                PLACED_SIZE - 4000,
                Some(slab_buf_id)
            ))
        );
        assert_eq!(
            rec.compute_root
                .descriptors
                .get(&0)
                .map(|&(a, s, id, _)| (a, s, id)),
            Some((
                slab_bda + PLACED_OFFSET + PLACED_SIZE,
                (SLAB_SIZE as u64) - (PLACED_OFFSET + PLACED_SIZE),
                Some(slab_buf_id)
            ))
        );
    }

    // Sub-offset inside placed buffer clamps to `logical_size - offset`.
    unsafe {
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 2, placed_va + 512);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(
            rec.compute_root
                .descriptors
                .get(&2)
                .map(|&(a, s, id, _)| (a, s, id)),
            Some((
                slab_bda + PLACED_OFFSET + 512,
                PLACED_SIZE - 512,
                Some(slab_buf_id)
            ))
        );
    }

    // Releasing the placed `ID3D12Resource` unregisters its logical extent so subsequent raw-VA
    // root bindings at the same address revert to the underlying slab remainder.
    let res_vtbl = unsafe { &**(res_ptr as *const *const crate::com::IUnknownVtbl) };
    assert_eq!(unsafe { (res_vtbl.release)(res_ptr) }, 0);
    assert_eq!(dev.state.buffer_addrs.live_placed_extent_count(), 0);

    unsafe {
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 2, placed_va);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(
            rec.compute_root
                .descriptors
                .get(&2)
                .map(|&(a, s, id, _)| (a, s, id)),
            Some((
                slab_bda + PLACED_OFFSET,
                (SLAB_SIZE as u64) - PLACED_OFFSET,
                Some(slab_buf_id)
            ))
        );
    }
    assert_eq!(unsafe { (xvt.close)(cl_ptr) }, S_OK);
    drop(backing);
}

#[test]
fn xbox_root_descriptor_fallback_auto_import_clamps_placed_and_preserves_unplaced_slab() {
    const ALIGN: usize = 64 * 1024;
    const SLAB_SIZE: usize = 256 * 1024; // 256 KiB slab auto-imported in fallback branch
    const PLACED_SIZE: u64 = 1024;
    const PAGE_READWRITE: u32 = 0x04;

    // Two disjoint 64 KiB-aligned regions: one covered by a placed extent, one with no placed
    // resource covering it.
    let mut buf_a = vec![0u8; SLAB_SIZE + ALIGN];
    let base_a = ((buf_a.as_mut_ptr() as usize) + ALIGN - 1) & !(ALIGN - 1);
    let base_a_u64 = base_a as u64;

    let mut buf_b = vec![0u8; SLAB_SIZE + ALIGN];
    let base_b = ((buf_b.as_mut_ptr() as usize) + ALIGN - 1) & !(ALIGN - 1);
    let base_b_u64 = base_b as u64;

    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if (base_a..base_a + SLAB_SIZE).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: base_a,
                allocation_size: SLAB_SIZE,
                region_base: base_a,
                region_size: SLAB_SIZE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else if (base_b..base_b + SLAB_SIZE).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: base_b,
                allocation_size: SLAB_SIZE,
                region_base: base_b,
                region_size: SLAB_SIZE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else {
            None
        }
    });

    let host = Arc::new(ReplayTestHost::new());
    *host.import_align.lock().unwrap() = Some(ALIGN as u64);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let uma_importer = Arc::new(UmaAutoImporter::new(
        Arc::clone(&host_dyn),
        Arc::clone(&buffer_addrs),
        Some(query),
        Some(Arc::new(AlwaysPin)),
        true,
    ));

    // Register a small 1 KiB placed extent inside region A BEFORE any slab is imported into
    // `buffer_addrs`, forcing `record_root_descriptor` down the Xbox fallback auto-import branch.
    let token = buffer_addrs
        .insert_placed_extent(base_a_u64, PLACED_SIZE)
        .expect("placed token");

    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::new()),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(Arc::clone(&uma_importer)),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let rs = root_sig_with_cbv_srv_uav(&host_dyn);
    let cl_ptr = cl.as_void_ptr();
    let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };

    unsafe {
        (xvt.set_compute_root_signature)(cl_ptr, rs.as_void_ptr());
        // Region A: fallback imports 256 KiB slab, then clamps to `1024 - 256 = 768`.
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 2, base_a_u64 + 256);
        // Region B: no placed resource covers `base_b_u64 + 512`, so fallback preserves full slab
        // remainder `256 KiB - 512`.
        (xvt.set_compute_root_shader_resource_view)(cl_ptr, 1, base_b_u64 + 512);
    }

    let imported = host.imported_descs.lock().unwrap().clone();
    assert_eq!(imported.len(), 2);
    let bda_a = host_dyn.buffer_address(imported[0].0).expect("bda a");
    let bda_b = host_dyn.buffer_address(imported[1].0).expect("bda b");
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(
            rec.compute_root
                .descriptors
                .get(&2)
                .map(|&(a, s, id, _)| (a, s, id)),
            Some((bda_a + 256, PLACED_SIZE - 256, Some(imported[0].0)))
        );
        assert_eq!(
            rec.compute_root
                .descriptors
                .get(&1)
                .map(|&(a, s, id, _)| (a, s, id)),
            Some((bda_b + 512, (SLAB_SIZE as u64) - 512, Some(imported[1].0)))
        );
    }

    buffer_addrs.remove_placed_extent(token);
    assert_eq!(unsafe { (xvt.close)(cl_ptr) }, S_OK);
    drop(buf_a);
    drop(buf_b);
}

#[test]
fn buffer_address_registry_tracks_uma_slab_provenance_lifo_and_aliases() {
    let dest_base: u64 = 0x4000_0000;
    let backing_base: u64 = 0x5000_0000;
    let alias_span: u64 = 0x10_0000;
    let resolver: BackingAliasResolver = Arc::new(move |va: u64, _size: u64| {
        if va >= dest_base && va < dest_base + alias_span {
            BackingAlias::ContiguousBacking {
                backing_va: backing_base + (va - dest_base),
            }
        } else {
            BackingAlias::NotAliased
        }
    });
    let reg = BufferAddressRegistry::with_backing_alias_resolver(Some(resolver));
    let host = ReplayTestHost::new();
    let mk_buf = |sz: u64| {
        host.create_buffer(
            &BufferDesc::new(
                sz,
                BufferUsage {
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("buf")
    };

    // Committed buffer (`insert`) -> `is_uma_slab = false`, never unclamped UMA even when
    // `placed_rem == None`.
    let committed_id = mk_buf(4096);
    reg.insert(0x1000_0000, 4096, committed_id);
    assert_eq!(reg.resolve_placed_remaining(0x1000_0000), None);
    assert!(!reg.resolve_is_unclamped_uma_slab(0x1000_0000));
    assert_eq!(
        reg.resolve_host_address_covering_with_provenance(&host, 0x1000_0000, 256)
            .map(|(id, _, rem, is_uma)| (id, rem, is_uma)),
        Some((committed_id, 4096, false))
    );

    // Pre-registered UMA slab (`insert_uma_slab`) -> unclamped UMA until a placed extent covers it.
    let slab_id = mk_buf(65536);
    reg.insert_uma_slab(backing_base, 65536, slab_id);
    assert!(reg.resolve_is_unclamped_uma_slab(backing_base + 512));
    assert!(reg.resolve_is_unclamped_uma_slab(dest_base + 512));

    let tok = reg
        .insert_placed_extent(dest_base, 4096)
        .expect("placed token");
    assert!(!reg.resolve_is_unclamped_uma_slab(dest_base + 512));
    assert!(reg.resolve_is_unclamped_uma_slab(dest_base + 4096));
    assert!(reg.resolve_is_unclamped_uma_slab(backing_base + 512));
    reg.remove_placed_extent(tok);
    assert!(reg.resolve_is_unclamped_uma_slab(dest_base + 512));

    // LIFO: newer committed buffer over same range overrides older UMA slab until removed.
    let newer_committed = mk_buf(4096);
    reg.insert(backing_base, 4096, newer_committed);
    assert!(!reg.resolve_is_unclamped_uma_slab(backing_base + 64));
    reg.remove_by_id(newer_committed);
    assert!(reg.resolve_is_unclamped_uma_slab(backing_base + 64));

    reg.remove_by_id(slab_id);
    reg.remove_by_id(committed_id);
}

#[test]
fn xbox_guarded_mutating_psb_bitcast_gate_matrix_and_provenance_reset() {
    use crate::cmdlist::cmd_clear_state;
    use crate::cmdlist::draws::{cmd_dispatch, cmd_set_pipeline_state};
    use crate::cmdlist::indirect::cmd_execute_indirect;
    use crate::cmdlist::roots::{
        cmd_set_compute_root_constant_buffer_view, cmd_set_compute_root_descriptor_table,
        cmd_set_compute_root_shader_resource_view, cmd_set_compute_root_signature,
        cmd_set_compute_root_unordered_access_view, cmd_set_descriptor_heaps,
    };
    use crate::command_signature::{
        IndirectArgumentDesc, ValidatedCommandSignature, new_command_signature,
    };
    use crate::device::create_device;
    use crate::heap::{
        HeapCpuBacking, encode_gpu_handle, new_descriptor_heap, try_alloc_descriptor_heap_storage,
    };
    use crate::pipeline::{ComputeSpirvMeta, new_compute_pipeline_with_meta};
    use crate::resource::{ResourceHandle, UploadTracker, new_resource};
    use crate::root_sig::NyrsRootSignature;
    use crate::trace::snapshot_gpu_execution_milestones;
    use crate::types::{
        D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD,
        DXGI_SAMPLE_DESC,
    };
    use gantry_host_api::command::DispatchArgs;
    use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind};
    use gantry_host_api::pipeline::{
        ComputePipelineDesc, ShaderCode, ShaderDesc, ShaderStage, TableRange,
    };

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _indirect_guard = super::indirect_tests::INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    const PAGE_READWRITE: u32 = 0x04;
    const GUEST_VA_SYNC_SIZE: usize = 16 * 1024;
    let mut gvs_backing = vec![0u8; GUEST_VA_SYNC_SIZE + 4096];
    let gvs_base = ((gvs_backing.as_mut_ptr() as usize) + 4095) & !4095;
    let gvs_va = gvs_base as u64;

    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if (gvs_base..gvs_base + GUEST_VA_SYNC_SIZE).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: gvs_base,
                allocation_size: GUEST_VA_SYNC_SIZE,
                region_base: gvs_base,
                region_size: GUEST_VA_SYNC_SIZE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else {
            None
        }
    });

    // Leave `import_align = None` so `UmaAutoImporter` exercises the `GuestVaSync` fallback
    // (`try_create_guest_va_sync_fallback_locked` -> `insert_uma_slab`).
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let upload_tracker = Arc::new(UploadTracker::default());
    let uma_importer = Arc::new(
        UmaAutoImporter::new(
            Arc::clone(&host_dyn),
            Arc::clone(&buffer_addrs),
            Some(query),
            Some(Arc::new(AlwaysPin)),
            true,
        )
        .with_upload_tracker(Arc::clone(&upload_tracker)),
    );

    let rs_meta = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Table {
                shader_register: 1,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 1)],
            },
        ],
        static_samplers: Vec::new(),
    };
    let rs_id = crate::root_sig_host::create_on_host(&rs_meta, &*host_dyn).expect("rs");
    let rs_com = new_root_signature(
        Arc::clone(&host_dyn),
        rs_id,
        rs_meta.parameters,
        rs_meta.static_samplers,
    );

    let mk_cs = |meta: ComputeSpirvMeta| {
        let cs_id = host_dyn
            .create_compute_pipeline(&ComputePipelineDesc::new(
                rs_id,
                ShaderDesc::new(
                    ShaderStage::Compute,
                    ShaderCode::Spirv(&[0x0723_0203]),
                    "main",
                ),
            ))
            .expect("cs");
        new_compute_pipeline_with_meta(Arc::clone(&host_dyn), cs_id, meta)
    };
    let guarded_mutating_pso = mk_cs(ComputeSpirvMeta {
        workgroup_size: [64, 1, 1],
        uses_unrooted_bda: false,
        uses_unguarded_psb_bitcast: false,
        uses_guarded_mutating_psb_bitcast: true,
        uses_unbounded_psb_bitcast: true,
        ..ComputeSpirvMeta::default()
    });
    let unguarded_pso = mk_cs(ComputeSpirvMeta {
        workgroup_size: [64, 1, 1],
        uses_unrooted_bda: false,
        uses_unguarded_psb_bitcast: true,
        uses_guarded_mutating_psb_bitcast: false,
        uses_unbounded_psb_bitcast: true,
        ..ComputeSpirvMeta::default()
    });

    // Backing buffers:
    // 1. Committed buffer (`insert`, `placed_rem == None`, bounded)
    let committed_buf = host_dyn
        .create_buffer(
            &BufferDesc::new(
                4096,
                BufferUsage {
                    constant: true,
                    shader_read: true,
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("committed buf");
    let committed_va = 0x0000_0080_0000_0000u64;
    buffer_addrs.insert(committed_va, 4096, committed_buf);

    // 2. Pre-registered UMA slab (`insert_uma_slab`) with a placed extent covering `[+0..+2048)`
    //    and unclamped remainder at `+4096`.
    let slab_buf = host_dyn
        .create_buffer(
            &BufferDesc::new(
                65536,
                BufferUsage {
                    constant: true,
                    shader_read: true,
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("slab buf");
    let slab_va = 0x0000_0090_0000_0000u64;
    buffer_addrs.insert_uma_slab(slab_va, 65536, slab_buf);
    let placed_tok = buffer_addrs
        .insert_placed_extent(slab_va, 2048)
        .expect("placed tok");
    let placed_va = slab_va + 256; // covered by placed extent -> clamped!
    let unclamped_slab_va = slab_va + 4096; // outside placed extent -> unclamped UMA!

    // Shader-visible descriptor heap for descriptor-table-only test.
    let heap_id = host_dyn
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            16,
        ))
        .expect("heap");
    let (heap_storage, _) = try_alloc_descriptor_heap_storage(16).expect("descriptor heap backing");
    let heap_com = new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 16,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        Some(heap_id),
        HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(heap_storage)),
        vec![crate::heap::CpuDescriptorSlot::Empty; 16],
    )
    .expect("cbv_srv_uav heap");
    let heap_gpu_handle = encode_gpu_handle(heap_com.state.heap_id, 0);

    // Multi-arg indirect signature updating root UAV (param 2) + Dispatch.
    let sig_dev = create_device(Arc::clone(&host_dyn));
    let sig_multi_uav = new_command_signature(
        sig_dev,
        ValidatedCommandSignature {
            byte_stride: 20,
            node_mask: 0,
            arguments: vec![
                IndirectArgumentDesc::UnorderedAccessView {
                    root_parameter_index: 2,
                },
                IndirectArgumentDesc::Dispatch,
            ],
            root_signature: Some(rs_com.clone()),
        },
    );
    let arg_buf_id = host_dyn
        .create_buffer(
            &BufferDesc::new(
                256,
                BufferUsage {
                    indirect: true,
                    shader_read: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("arg buf");
    {
        // Command 0: clamped placed root UAV -> executes (10, 1, 1)
        // Command 1: unclamped UMA slab root UAV -> skips!
        // Command 2: committed root UAV -> executes (12, 1, 1)
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&placed_va.to_le_bytes());
        bytes.extend_from_slice(&10u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&unclamped_slab_va.to_le_bytes());
        bytes.extend_from_slice(&11u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&committed_va.to_le_bytes());
        bytes.extend_from_slice(&12u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        let mut mapped = host_dyn
            .map_buffer(arg_buf_id, 0, bytes.len() as u64)
            .expect("map");
        mapped.write(0, &bytes).expect("write");
        host_dyn.unmap_buffer(mapped);
    }
    let arg_res = new_resource(
        Arc::clone(&host_dyn),
        ResourceHandle::Buffer(arg_buf_id),
        D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: 256,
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
        },
        D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        },
        0,
        MemoryClass::Upload,
        0,
        &upload_tracker,
    );

    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(Arc::clone(&uma_importer)),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cl");
    let cl_ptr = cl.as_void_ptr();

    let before = snapshot_gpu_execution_milestones();
    let (_, skips, _) = crate::frame_inspect::with_capturing_phase_for_test(|| {
        unsafe {
            let heap_ptr = heap_com.as_void_ptr();
            cmd_set_descriptor_heaps(cl_ptr, 1, &heap_ptr);
            cmd_set_compute_root_signature(cl_ptr, rs_com.as_void_ptr());
            cmd_set_pipeline_state(cl_ptr, guarded_mutating_pso.as_void_ptr());

            // 1. Descriptor-table-only (no root descriptors) -> executes (1, 1, 1).
            cmd_set_compute_root_descriptor_table(cl_ptr, 3, heap_gpu_handle);
            cmd_dispatch(cl_ptr, 1, 1, 1);

            // 2. Committed root descriptor (`placed_rem == None`, `is_uma_slab == false`) -> executes (2, 1, 1).
            cmd_set_compute_root_unordered_access_view(cl_ptr, 2, committed_va);
            cmd_dispatch(cl_ptr, 2, 1, 1);

            // 3. Placed root descriptor over UMA slab (`placed_rem == Some(_)`) -> executes (3, 1, 1).
            cmd_set_compute_root_shader_resource_view(cl_ptr, 1, placed_va);
            cmd_dispatch(cl_ptr, 3, 1, 1);

            // 4. Pre-registered unclamped UMA slab root descriptor -> skips (`guarded_mutating_psb_unclamped_uma`).
            cmd_set_compute_root_constant_buffer_view(cl_ptr, 0, unclamped_slab_va);
            assert!(
                cl.state
                    .recording
                    .lock()
                    .unwrap()
                    .compute_root
                    .has_unclamped_uma_root_descriptor()
            );
            cmd_dispatch(cl_ptr, 4, 1, 1);

            // 5. Rebind param 0 back to committed buffer -> provenance resets -> executes (5, 1, 1).
            cmd_set_compute_root_constant_buffer_view(cl_ptr, 0, committed_va);
            assert!(
                !cl.state
                    .recording
                    .lock()
                    .unwrap()
                    .compute_root
                    .has_unclamped_uma_root_descriptor()
            );
            cmd_dispatch(cl_ptr, 5, 1, 1);

            // 6. Auto-imported `GuestVaSync` fallback unclamped root descriptor -> skips (`guarded_mutating_psb_unclamped_uma`).
            cmd_set_compute_root_unordered_access_view(cl_ptr, 2, gvs_va + 256);
            assert!(
                cl.state
                    .recording
                    .lock()
                    .unwrap()
                    .compute_root
                    .has_unclamped_uma_root_descriptor()
            );
            cmd_dispatch(cl_ptr, 6, 1, 1);

            // 7. `ClearState` clears unclamped UMA provenance -> re-bind root sig + PSO + committed root -> executes (7, 1, 1).
            cmd_clear_state(cl_ptr, std::ptr::null_mut());
            assert!(
                !cl.state
                    .recording
                    .lock()
                    .unwrap()
                    .compute_root
                    .has_unclamped_uma_root_descriptor()
            );
            cmd_set_compute_root_signature(cl_ptr, rs_com.as_void_ptr());
            cmd_set_pipeline_state(cl_ptr, guarded_mutating_pso.as_void_ptr());
            cmd_set_compute_root_unordered_access_view(cl_ptr, 2, committed_va);
            cmd_dispatch(cl_ptr, 7, 1, 1);

            // 8. Unguarded PSO with committed root descriptor STILL skips (`unbounded_psb_bitcast`).
            cmd_set_pipeline_state(cl_ptr, unguarded_pso.as_void_ptr());
            cmd_dispatch(cl_ptr, 8, 1, 1);

            // 9. Multi-arg `ExecuteIndirect` with mixed clamped/unclamped/committed indirect root UAVs:
            //    even if an unclamped UMA root was previously bound on param 2, command 0 rebinds
            //    param 2 to `placed_va` (executes 10,1,1), command 1 binds `unclamped_slab_va`
            //    (skips with `guarded_mutating_psb_unclamped_uma`), command 2 binds `committed_va`
            //    (executes 12,1,1).
            cmd_set_pipeline_state(cl_ptr, guarded_mutating_pso.as_void_ptr());
            cmd_set_compute_root_unordered_access_view(cl_ptr, 2, unclamped_slab_va);
            cmd_execute_indirect(
                cl_ptr,
                sig_multi_uav.as_void_ptr(),
                3,
                arg_res.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
        }
        cl.state.snapshot_for_frame_inspect()
    });
    let close_hr = unsafe { super::cmd_close(cl_ptr) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(
            close_hr, S_OK,
            "cmd_close failed: last_error={:?} op={:?}",
            rec.last_error, rec.last_error_op
        );
    }
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta.unbounded_psb_bitcast_dispatches_skipped, 4);

    let dispatches: Vec<DispatchArgs> = host
        .captured_dispatches
        .lock()
        .unwrap()
        .iter()
        .map(|&(_, args)| args)
        .collect();
    assert_eq!(
        dispatches,
        vec![
            DispatchArgs::new(1, 1, 1),  // descriptor-table-only
            DispatchArgs::new(2, 1, 1),  // committed root
            DispatchArgs::new(3, 1, 1),  // placed root over UMA slab
            DispatchArgs::new(5, 1, 1),  // rebind unclamped -> committed
            DispatchArgs::new(7, 1, 1),  // after ClearState
            DispatchArgs::new(10, 1, 1), // multi-arg indirect cmd 0 (placed)
            DispatchArgs::new(12, 1, 1), // multi-arg indirect cmd 2 (committed)
        ]
    );

    let reasons: Vec<&str> = skips.iter().map(|s| s.reason).collect();
    assert_eq!(
        reasons,
        vec![
            "guarded_mutating_psb_unclamped_uma", // pre-registered slab
            "guarded_mutating_psb_unclamped_uma", // GuestVaSync fallback
            "unbounded_psb_bitcast",              // unguarded PSO with committed root
            "guarded_mutating_psb_unclamped_uma", // multi-arg indirect cmd 1 (unclamped slab)
        ]
    );

    let slab_oid = crate::trace::opaque_buffer_id(slab_buf);
    let committed_oid = crate::trace::opaque_buffer_id(committed_buf);

    // Skip 0: pre-registered unclamped slab bound at param 0 (CBV), param 1 (SRV placed clamped),
    // param 2 (UAV committed clamped), direct dispatch (4, 1, 1).
    assert_eq!(skips[0].dispatch_grid, Some([4, 1, 1]));
    assert_eq!(
        skips[0].unclamped_root_params,
        vec![crate::frame_inspect::SkipUnclampedRootParam {
            param_index: 0,
            kind: "cbv",
            bound_size_bytes: 65536 - 4096,
        }]
    );
    assert_eq!(
        skips[0].bound_root_buffers,
        vec![
            crate::frame_inspect::SkipBoundRootBuffer {
                param_index: 0,
                kind: "cbv",
                opaque_buffer_id: Some(slab_oid),
                size_bytes: 65536 - 4096,
                clamped: false,
                guest_extent_source: Some("unknown"),
                guest_extent_remaining_bytes: None,
            },
            crate::frame_inspect::SkipBoundRootBuffer {
                param_index: 1,
                kind: "srv",
                opaque_buffer_id: Some(slab_oid),
                size_bytes: 2048 - 256,
                clamped: true,
                guest_extent_source: Some("placed"),
                guest_extent_remaining_bytes: Some(2048 - 256),
            },
            crate::frame_inspect::SkipBoundRootBuffer {
                param_index: 2,
                kind: "uav",
                opaque_buffer_id: Some(committed_oid),
                size_bytes: 4096,
                clamped: true,
                guest_extent_source: None,
                guest_extent_remaining_bytes: None,
            },
        ]
    );

    // Skip 1: GuestVaSync fallback bound at param 2 (UAV), param 0 rebound to committed clamped,
    // param 1 still placed clamped, direct dispatch (6, 1, 1).
    assert_eq!(skips[1].dispatch_grid, Some([6, 1, 1]));
    assert_eq!(skips[1].unclamped_root_params.len(), 1);
    assert_eq!(skips[1].unclamped_root_params[0].param_index, 2);
    assert_eq!(skips[1].unclamped_root_params[0].kind, "uav");
    assert!(skips[1].unclamped_root_params[0].bound_size_bytes > 0);
    assert_eq!(skips[1].bound_root_buffers.len(), 3);
    assert_eq!(skips[1].bound_root_buffers[0].param_index, 0);
    assert_eq!(
        skips[1].bound_root_buffers[0].opaque_buffer_id,
        Some(committed_oid)
    );
    assert!(skips[1].bound_root_buffers[0].clamped);
    assert_eq!(skips[1].bound_root_buffers[1].param_index, 1);
    assert_eq!(
        skips[1].bound_root_buffers[1].opaque_buffer_id,
        Some(slab_oid)
    );
    assert!(skips[1].bound_root_buffers[1].clamped);
    assert_eq!(skips[1].bound_root_buffers[2].param_index, 2);
    assert_eq!(skips[1].bound_root_buffers[2].kind, "uav");
    assert!(!skips[1].bound_root_buffers[2].clamped);
    assert!(
        skips[1].bound_root_buffers[2].opaque_buffer_id.is_some(),
        "GuestVaSync fallback should resolve an opaque BufferId"
    );
    assert_ne!(
        skips[1].bound_root_buffers[2].opaque_buffer_id,
        Some(gvs_va + 256),
        "opaque_buffer_id must never leak the raw guest VA"
    );

    // Skip 2: unguarded PSO after ClearState with committed root UAV on param 2, dispatch (8, 1, 1).
    assert_eq!(skips[2].dispatch_grid, Some([8, 1, 1]));
    assert!(skips[2].unclamped_root_params.is_empty());
    assert_eq!(
        skips[2].bound_root_buffers,
        vec![crate::frame_inspect::SkipBoundRootBuffer {
            param_index: 2,
            kind: "uav",
            opaque_buffer_id: Some(committed_oid),
            size_bytes: 4096,
            clamped: true,
            guest_extent_source: None,
            guest_extent_remaining_bytes: None,
        }]
    );

    // Skip 3: multi-arg indirect cmd 1 rebinds param 2 to unclamped slab and dispatches (11, 1, 1).
    assert_eq!(skips[3].dispatch_grid, Some([11, 1, 1]));
    assert_eq!(
        skips[3].unclamped_root_params,
        vec![crate::frame_inspect::SkipUnclampedRootParam {
            param_index: 2,
            kind: "uav",
            bound_size_bytes: 65536 - 4096,
        }]
    );
    assert_eq!(
        skips[3].bound_root_buffers,
        vec![crate::frame_inspect::SkipBoundRootBuffer {
            param_index: 2,
            kind: "uav",
            opaque_buffer_id: Some(slab_oid),
            size_bytes: 65536 - 4096,
            clamped: false,
            guest_extent_source: Some("unknown"),
            guest_extent_remaining_bytes: None,
        }]
    );

    // `clear()` clears snapshotted `BufferId`s alongside addresses and `unclamped_uma_descriptors`.
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert!(
            rec.compute_root
                .descriptors
                .values()
                .any(|&(_, _, id, _)| id.is_some())
        );
        rec.compute_root.clear();
        assert!(rec.compute_root.descriptors.is_empty());
        assert!(rec.compute_root.unclamped_uma_descriptors.is_empty());
    }

    buffer_addrs.remove_placed_extent(placed_tok);
    buffer_addrs.remove_by_id(slab_buf);
    buffer_addrs.remove_by_id(committed_buf);
    drop(heap_com);
    drop(arg_res);
    drop(gvs_backing);
}

#[test]
fn skip_event_psb_attribution_selects_phase_root_and_falls_back_to_unknown() {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let buf_a = host_dyn
        .create_buffer(
            &BufferDesc::new(
                1024,
                BufferUsage {
                    shader_read: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("buf_a");
    let buf_b = host_dyn
        .create_buffer(
            &BufferDesc::new(
                2048,
                BufferUsage {
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("buf_b");

    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl");

    let mut rec = cl.state.recording.lock().unwrap();
    rec.graphics_root = PhaseRootState::default();
    rec.graphics_root.params = vec![RootParamMeta::Srv {
        shader_register: 0,
        register_space: 0,
    }];
    rec.graphics_root
        .set_descriptor(0, 0x1000, 1024, true, true, Some(buf_a), None);
    // Param 1 has no entry in `params` -> kind must fall back to `"unknown"`, and `None` buffer
    // ID must emit no `opaque_buffer_id`.
    rec.graphics_root
        .set_descriptor(1, 0x2000, 512, false, false, None, None);

    rec.compute_root = PhaseRootState::default();
    rec.compute_root.params = vec![RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    }];
    rec.compute_root
        .set_descriptor(0, 0x3000, 2048, true, true, Some(buf_b), None);

    rec.record_frame_inspect_skip(
        "unbounded_psb_bitcast_draws",
        Some(10),
        "guarded_mutating_psb_unclamped_uma",
    );
    rec.record_frame_inspect_skip_with_grid(
        "unbounded_psb_bitcast_dispatches",
        Some(20),
        "guarded_mutating_psb_unclamped_uma",
        [3, 5, 7],
    );
    // Non-PSB skip must not populate PSB attribution fields.
    rec.record_frame_inspect_skip("unavailable_pso_dispatches", Some(30), "unsupported_shader");

    assert_eq!(rec.local_skip_events.len(), 3);
    let draw_skip = &rec.local_skip_events[0];
    assert_eq!(draw_skip.dispatch_grid, None);
    assert_eq!(
        draw_skip.unclamped_root_params,
        vec![crate::frame_inspect::SkipUnclampedRootParam {
            param_index: 0,
            kind: "srv",
            bound_size_bytes: 1024,
        }]
    );
    assert_eq!(
        draw_skip.bound_root_buffers,
        vec![
            crate::frame_inspect::SkipBoundRootBuffer {
                param_index: 0,
                kind: "srv",
                opaque_buffer_id: Some(crate::trace::opaque_buffer_id(buf_a)),
                size_bytes: 1024,
                clamped: false,
                guest_extent_source: None,
                guest_extent_remaining_bytes: None,
            },
            crate::frame_inspect::SkipBoundRootBuffer {
                param_index: 1,
                kind: "unknown",
                opaque_buffer_id: None,
                size_bytes: 512,
                clamped: true,
                guest_extent_source: None,
                guest_extent_remaining_bytes: None,
            },
        ]
    );

    let disp_skip = &rec.local_skip_events[1];
    assert_eq!(disp_skip.dispatch_grid, Some([3, 5, 7]));
    assert_eq!(
        disp_skip.unclamped_root_params,
        vec![crate::frame_inspect::SkipUnclampedRootParam {
            param_index: 0,
            kind: "uav",
            bound_size_bytes: 2048,
        }]
    );
    assert_eq!(
        disp_skip.bound_root_buffers[0].opaque_buffer_id,
        Some(crate::trace::opaque_buffer_id(buf_b))
    );

    let non_psb = &rec.local_skip_events[2];
    assert!(non_psb.unclamped_root_params.is_empty());
    assert!(non_psb.bound_root_buffers.is_empty());
    assert!(non_psb.bound_table_buffers.is_empty());
    assert_eq!(non_psb.dispatch_grid, None);

    // Replacing param 0 with `buffer_id = None` removes the stale `BufferId`.
    rec.compute_root
        .set_descriptor(0, 0x4000, 256, false, false, None, None);
    assert_eq!(
        rec.compute_root.descriptors.get(&0),
        Some(&(0x4000, 256, None, None))
    );
}

#[test]
fn root_descriptor_buffer_id_matches_host_valid_covering_winner() {
    use crate::cmdlist::roots::{
        cmd_set_compute_root_constant_buffer_view, cmd_set_compute_root_shader_resource_view,
        cmd_set_compute_root_signature,
    };

    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let rs_com = root_sig_with_cbv_srv_uav(&host_dyn);

    let mk_buf = |size: u64| {
        host_dyn
            .create_buffer(
                &BufferDesc::new(
                    size,
                    BufferUsage {
                        constant: true,
                        shader_read: true,
                        unordered_access: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("buffer")
    };

    // Older host-valid winner covering both VAs with >= 256 bytes remaining.
    let valid_buf = mk_buf(4096);
    let valid_bda = host_dyn.buffer_address(valid_buf).expect("valid bda");

    // Case 1: newer overlapping entry has a dead/host-invalid BufferId (destroy_buffer makes
    // `host.buffer_address` fail while the registry entry still exists).
    let va_host_invalid = 0x0000_00B0_0000_0000u64;
    let stale_buf = mk_buf(4096);
    buffer_addrs.insert_uma_slab(va_host_invalid, 4096, valid_buf);
    buffer_addrs.insert_uma_slab(va_host_invalid, 4096, stale_buf);
    host_dyn.destroy_buffer(stale_buf);

    // Case 2: newer overlapping entry is host-valid but shorter than ROOT_DESC_MIN_SPAN (256).
    let va_too_short = 0x0000_00B0_0001_0000u64;
    let short_buf = mk_buf(64);
    buffer_addrs.insert_uma_slab(va_too_short, 4096, valid_buf);
    buffer_addrs.insert_uma_slab(va_too_short, 64, short_buf);

    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::new()),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl");
    let cl_ptr = cl.as_void_ptr();

    unsafe {
        cmd_set_compute_root_signature(cl_ptr, rs_com.as_void_ptr());
        cmd_set_compute_root_constant_buffer_view(cl_ptr, 0, va_host_invalid);
        cmd_set_compute_root_shader_resource_view(cl_ptr, 1, va_too_short);
    }

    let mut rec = cl.state.recording.lock().unwrap();
    assert_eq!(
        rec.compute_root
            .descriptors
            .get(&0)
            .map(|&(a, s, id, _)| (a, s, id)),
        Some((valid_bda, 4096, Some(valid_buf)))
    );
    assert_eq!(
        rec.compute_root
            .descriptors
            .get(&1)
            .map(|&(a, s, id, _)| (a, s, id)),
        Some((valid_bda, 4096, Some(valid_buf)))
    );

    rec.record_frame_inspect_skip(
        "unbounded_psb_bitcast_dispatches",
        Some(1),
        "guarded_mutating_psb_unclamped_uma",
    );
    let skip = &rec.local_skip_events[0];
    let valid_oid = crate::trace::opaque_buffer_id(valid_buf);
    assert_eq!(skip.bound_root_buffers.len(), 2);
    assert_eq!(skip.bound_root_buffers[0].opaque_buffer_id, Some(valid_oid));
    assert_eq!(skip.bound_root_buffers[1].opaque_buffer_id, Some(valid_oid));
    assert_ne!(
        skip.bound_root_buffers[0].opaque_buffer_id,
        Some(crate::trace::opaque_buffer_id(stale_buf))
    );
    assert_ne!(
        skip.bound_root_buffers[1].opaque_buffer_id,
        Some(crate::trace::opaque_buffer_id(short_buf))
    );
}

#[test]
fn xbox_slot_70_and_71_guest_va_buffer_views_clamp_to_placed_extent() {
    use crate::heap::{
        CpuDescriptorSlot, HeapCpuBacking, OwnedHeapBacking, new_descriptor_heap,
        try_alloc_descriptor_heap_storage,
    };
    use crate::types::{
        D3D12_BUFFER_SRV_FLAG_RAW, D3D12_BUFFER_UAV_FLAG_RAW, D3D12_CPU_DESCRIPTOR_HANDLE,
        D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_RESOURCE_DESC1,
        D3D12_SHADER_RESOURCE_VIEW_DESC_X, D3D12_SRV_DIMENSION_BUFFER, D3D12_UAV_DIMENSION_BUFFER,
        D3D12_UNORDERED_ACCESS_VIEW_DESC_X, DXGI_FORMAT_R32_TYPELESS,
    };
    use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind};

    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host_dyn),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );

    // Underlying 64 KiB UMA slab with a 256-byte placed buffer at offset 0.
    let slab_buf = host_dyn
        .create_buffer(
            &BufferDesc::new(
                65536,
                BufferUsage {
                    shader_read: true,
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("slab buf");
    let slab_va = 0x0000_00A0_0000_0000u64;
    let slab_bda = host_dyn.buffer_address(slab_buf).expect("slab bda");
    dev.state
        .buffer_addrs
        .insert_uma_slab(slab_va, 65536, slab_buf);
    let placed_tok = dev
        .state
        .buffer_addrs
        .insert_placed_extent(slab_va, 256)
        .expect("placed tok");

    let heap_id = host_dyn
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            8,
        ))
        .expect("heap");
    let (heap_storage, _) = try_alloc_descriptor_heap_storage(8).expect("backing");
    let heap_com = new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&dev.state.descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 8,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        Some(heap_id),
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(heap_storage)),
        vec![CpuDescriptorSlot::Empty; 8],
    )
    .expect("cbv_srv_uav heap");
    let heap_entry = dev
        .state
        .descriptors
        .get(heap_com.state.heap_id)
        .expect("heap entry");
    let cpu_start = unsafe { ((*heap_com.vtbl).get_cpu_handle)(heap_com.as_void_ptr()) };
    let inc = unsafe {
        ((*dev.vtbl).get_descriptor_handle_increment_size)(
            dev.as_void_ptr(),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        )
    } as usize;
    let cpu_handle = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: cpu_start.ptr + slot * inc,
    };

    let res_desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 4096, // inflated guest requested width (16x larger than the 256-byte placed extent)
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };

    // Slot 70 (`create_placed_resource1` slot on Xbox device vtbl, raw SRV): starts at +64 bytes
    // inside 256-byte placed buffer, requests 4096 bytes -> must clamp to `256 - 64 = 192` bytes!
    let srv_raw = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        format: DXGI_FORMAT_R32_TYPELESS,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 16,   // 16 * 4 = 64 bytes
        num_elements_or_mips: 1024, // 4096 bytes requested
        structure_byte_stride: 0,
        flags: D3D12_BUFFER_SRV_FLAG_RAW,
        gpu_virtual_address: slab_va,
        ..Default::default()
    };
    let hr0 = unsafe {
        ((*dev.vtbl).create_placed_resource1)(
            dev.as_void_ptr(),
            &res_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
            &srv_raw as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
            cpu_handle(0).ptr as *const D3D12_RESOURCE_DESC1,
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(hr0, S_OK);

    // Slot 71 (`create_sampler_feedback_unordered_access_view` slot on Xbox device vtbl,
    // structured UAV, stride=24): starts at +24 bytes inside 256-byte placed buffer
    // (placed_rem = 232), requests 2400 bytes -> clamped to 232 and floored to stride 24 = 216!
    let uav_struct = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 1,    // 1 * 24 = 24 bytes
        num_elements_or_plane: 100, // 2400 bytes requested
        structure_byte_stride: 24,
        flags: 0,
        gpu_virtual_address: slab_va,
        ..Default::default()
    };
    unsafe {
        ((*dev.vtbl).create_sampler_feedback_unordered_access_view)(
            dev.as_void_ptr(),
            &res_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
            &uav_struct as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
            cpu_handle(1),
        );
    }

    // Slot 71 (raw UAV) at VA past placed extent (`slab_va + 4096`): preserves `requested.min(rem)`.
    let uav_unplaced = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_R32_TYPELESS,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 0,
        num_elements_or_plane: 256, // 1024 bytes
        structure_byte_stride: 0,
        flags: D3D12_BUFFER_UAV_FLAG_RAW,
        gpu_virtual_address: slab_va + 4096,
        ..Default::default()
    };
    unsafe {
        ((*dev.vtbl).create_sampler_feedback_unordered_access_view)(
            dev.as_void_ptr(),
            &res_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
            &uav_unplaced as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
            cpu_handle(2),
        );
    }

    let slots = heap_entry.slots.read().unwrap();
    assert_eq!(
        slots[0],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView {
            address: slab_bda + 64,
            size: 192,
            stride: 0,
            format: None,
        }))
    );
    assert_eq!(
        slots[1],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView {
            address: slab_bda + 24,
            size: 216,
            stride: 24,
            format: None,
        }))
    );
    assert_eq!(
        slots[2],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView {
            address: slab_bda + 4096,
            size: 1024,
            stride: 0,
            format: None,
        }))
    );
    drop(slots);

    dev.state.buffer_addrs.remove_placed_extent(placed_tok);
    dev.state.buffer_addrs.remove_by_id(slab_buf);
    drop(heap_com);
}

#[test]
fn sparse_alias_remaining_and_guest_extent_precedence_and_gate_unchanged() {
    use crate::cmdlist::roots::{
        cmd_set_compute_root_constant_buffer_view, cmd_set_compute_root_shader_resource_view,
        cmd_set_compute_root_unordered_access_view,
    };
    use crate::exports::{
        BackingAlias, BackingAliasResolver, GuestVirtualAllocation, VirtualAllocationQueryCallback,
        XboxPageMappingOp,
    };
    use std::sync::atomic::AtomicUsize;

    // 1. Point lookup `resolve_sparse_alias_remaining` across map/boundary/unmap.
    let reg = BufferAddressRegistry::default();
    assert_eq!(reg.resolve_sparse_alias_remaining(0), None);
    assert_eq!(reg.resolve_sparse_alias_remaining(0x2000_0000), None);
    reg.apply_page_mapping_ops(&[XboxPageMappingOp::Map {
        dest_va: 0x2000_0000,
        backing_va: 0x3000_0000,
        byte_len: 128 * 1024,
    }]);
    assert_eq!(
        reg.resolve_sparse_alias_remaining(0x2000_0000),
        Some(128 * 1024)
    );
    assert_eq!(
        reg.resolve_sparse_alias_remaining(0x2000_4000),
        Some(112 * 1024)
    );
    assert_eq!(reg.resolve_sparse_alias_remaining(0x2002_0000), None);
    reg.apply_page_mapping_ops(&[XboxPageMappingOp::Unmap {
        dest_va: 0x2000_0000,
        byte_len: 64 * 1024,
    }]);
    assert_eq!(reg.resolve_sparse_alias_remaining(0x2000_4000), None);
    assert_eq!(
        reg.resolve_sparse_alias_remaining(0x2001_0000),
        Some(64 * 1024)
    );

    // 2. Bind-time extent precedence:
    //    placed > backing-alias placed ("sparse_alias") > non-UMA None
    //    unclamped UMA: sparse_alias > virtual_region > virtual_alloc > unknown.
    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let backing_base = 0x5000_0000u64;
    let alias_dest = 0x6000_0000u64;
    let sparse_dest = 0x7000_0000u64;
    let region_va = 0x8000_0000u64;
    let alloc_only_va = 0x9000_0000u64;
    let unknown_va = 0xA000_0000u64;
    let committed_va = 0xB000_0000u64;

    let alias_resolver: BackingAliasResolver = Arc::new(move |va, _| {
        if (alias_dest..alias_dest + 65536).contains(&va) {
            BackingAlias::ContiguousBacking {
                backing_va: backing_base + (va - alias_dest),
            }
        } else {
            BackingAlias::NotAliased
        }
    });
    let buffer_addrs = Arc::new(BufferAddressRegistry::with_backing_alias_resolver(Some(
        alias_resolver,
    )));

    let make_buf = |sz: u64| {
        host.create_buffer(
            &BufferDesc::new(
                sz,
                BufferUsage {
                    unordered_access: true,
                    constant: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("buf")
    };
    let slab_buf = make_buf(65536);
    let committed_buf = make_buf(4096);
    buffer_addrs.insert_uma_slab(backing_base, 65536, slab_buf);
    buffer_addrs.insert_uma_slab(sparse_dest, 65536, slab_buf);
    buffer_addrs.insert_uma_slab(region_va, 65536, slab_buf);
    buffer_addrs.insert_uma_slab(alloc_only_va, 65536, slab_buf);
    buffer_addrs.insert_uma_slab(unknown_va, 65536, slab_buf);
    buffer_addrs.insert(committed_va, 4096, committed_buf);
    // Backing-alias placed extent -> classifies as "sparse_alias".
    let _backing_placed = buffer_addrs
        .insert_placed_extent(backing_base, 4096)
        .expect("tok");
    // Direct sparse alias run on unclamped UMA.
    buffer_addrs.apply_page_mapping_ops(&[XboxPageMappingOp::Map {
        dest_va: sparse_dest,
        backing_va: backing_base + 0x2000,
        byte_len: 16384,
    }]);

    let query_calls = Arc::new(AtomicUsize::new(0));
    let query_calls_cb = Arc::clone(&query_calls);
    let va_query: VirtualAllocationQueryCallback = Arc::new(move |addr| {
        query_calls_cb.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let a = addr as u64;
        if a == region_va + 512 {
            Some(GuestVirtualAllocation {
                allocation_base: region_va as usize,
                allocation_size: 256 * 1024,
                region_base: region_va as usize,
                region_size: 32 * 1024,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        } else if a == alloc_only_va + 256 {
            Some(GuestVirtualAllocation {
                allocation_base: alloc_only_va as usize,
                allocation_size: 64 * 1024,
                region_base: alloc_only_va as usize,
                region_size: 0, // unusable region_size -> fallback to virtual_alloc
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        } else {
            None
        }
    });
    let importer = Arc::new(UmaAutoImporter::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Some(va_query),
        None,
        true,
    ));
    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(importer),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl");

    let params = vec![
        RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ];
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.compute_root = PhaseRootState::default();
        rec.compute_root.params = params;
        // Over 16 bits in mask -> cap at 16 AND force mutating_unknown_root = true.
        rec.compute_pso_mutating_root_param_mask = (1u64 << 20) - 1;
        rec.compute_pso_mutating_unknown_root = false;
    }

    // Ordinary committed buffer, backing-alias placed buffer, and unclamped UMA buffer binds must
    // ALL perform ZERO `virtual_allocation_query` calls when frame inspection is not capturing.
    unsafe {
        cmd_set_compute_root_constant_buffer_view(cl.as_void_ptr(), 0, committed_va);
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 1, alias_dest + 256);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 2, sparse_dest + 512);
    }
    assert_eq!(query_calls.load(std::sync::atomic::Ordering::Relaxed), 0);
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.compute_root.descriptors.get(&0).unwrap().3, None);
        let e1 = rec.compute_root.descriptors.get(&1).unwrap().3.unwrap();
        assert_eq!(e1.placed_rem_src, Some((4096 - 256, true)));
        assert_eq!(e1.guest_va, 0);
        let e2 = rec.compute_root.descriptors.get(&2).unwrap().3.unwrap();
        assert_eq!(e2.placed_rem_src, None);
        assert_eq!(e2.guest_va, sparse_dest + 512);
    }

    // 3. Emit skip events while capturing and resolve unclamped UMA extents OUTSIDE `rec`:
    //    sparse_alias, virtual_region, virtual_alloc, unknown; verify >16-bit mask truncation
    //    forces mutating_unknown_root = true; verify `xbox_compute_psb_bitcast_skip_reason` is
    //    completely unchanged.
    let resolve_skip_for_va = |va: u64| -> (Option<&'static str>, Option<u64>) {
        let before = query_calls.load(std::sync::atomic::Ordering::Relaxed);
        unsafe {
            cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 2, va);
        }
        assert_eq!(
            query_calls.load(std::sync::atomic::Ordering::Relaxed),
            before
        );
        let mut out = (None, None);
        crate::frame_inspect::with_capturing_phase_for_test(|| {
            let mut rec = cl.state.recording.lock().unwrap();
            let pending = rec.record_frame_inspect_skip(
                "unbounded_psb_bitcast_dispatches",
                Some(99),
                "guarded_mutating_psb_unclamped_uma",
            );
            drop(rec);
            if let Some((ev_idx, probes)) = pending {
                crate::cmdlist::recording::resolve_and_patch_psb_skip_extents(&cl, ev_idx, &probes);
            }
            let rec = cl.state.recording.lock().unwrap();
            let ev = rec.local_skip_events.last().expect("skip event");
            out = (
                ev.bound_root_buffers[2].guest_extent_source,
                ev.bound_root_buffers[2].guest_extent_remaining_bytes,
            );
        });
        out
    };

    assert_eq!(
        resolve_skip_for_va(sparse_dest + 512),
        (Some("sparse_alias"), Some(16384 - 512))
    );
    assert_eq!(query_calls.load(std::sync::atomic::Ordering::Relaxed), 0);
    assert_eq!(
        resolve_skip_for_va(region_va + 512),
        (Some("virtual_region"), Some(32 * 1024 - 512))
    );
    assert_eq!(query_calls.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert_eq!(
        resolve_skip_for_va(alloc_only_va + 256),
        (Some("virtual_alloc"), Some(64 * 1024 - 256))
    );
    assert_eq!(query_calls.load(std::sync::atomic::Ordering::Relaxed), 2);
    assert_eq!(
        resolve_skip_for_va(unknown_va + 256),
        (Some("unknown"), None)
    );
    assert_eq!(query_calls.load(std::sync::atomic::Ordering::Relaxed), 3);

    crate::frame_inspect::with_capturing_phase_for_test(|| {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.is_xbox = true;
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        assert_eq!(
            rec.xbox_compute_psb_bitcast_skip_reason(),
            Some("guarded_mutating_psb_unclamped_uma")
        );
        rec.compute_pso_uses_unguarded_psb_bitcast = true;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = false;
        assert_eq!(
            rec.xbox_compute_psb_bitcast_skip_reason(),
            Some("unbounded_psb_bitcast")
        );
        rec.is_xbox = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        assert_eq!(rec.xbox_compute_psb_bitcast_skip_reason(), None);
        rec.is_xbox = true;
        let _ = rec.record_frame_inspect_skip(
            "unbounded_psb_bitcast_dispatches",
            Some(99),
            "guarded_mutating_psb_unclamped_uma",
        );
        let ev = rec.local_skip_events.last().expect("skip event");
        assert_eq!(
            ev.mutating_root_params.len(),
            crate::frame_inspect::MAX_SKIP_MUTATING_ROOT_PARAMS
        );
        assert!(ev.mutating_unknown_root);
        assert_eq!(ev.bound_root_buffers[0].guest_extent_source, None);
        assert_eq!(
            ev.bound_root_buffers[1].guest_extent_source,
            Some("sparse_alias")
        );
        assert_eq!(
            ev.bound_root_buffers[1].guest_extent_remaining_bytes,
            Some(4096 - 256)
        );
        assert_eq!(
            ev.bound_root_buffers[2].guest_extent_source,
            Some("unknown")
        );
        assert_eq!(ev.bound_root_buffers[2].guest_extent_remaining_bytes, None);
    });
}

#[test]
fn diag_psb_uma_verified_extent_clamping_admission_and_fail_closed_invariants() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    use crate::cmdlist::roots::{
        cmd_set_compute_root_shader_resource_view, cmd_set_compute_root_unordered_access_view,
    };
    use crate::exports::{
        D3D12RuntimeContext, GuestLogicalExtent, GuestLogicalExtentQueryCallback,
        GuestLogicalExtentSource, GuestVirtualAllocation, VirtualAllocationQueryCallback,
        XboxPageMappingOp,
    };
    use crate::rt_control::DiagPsbUmaMode;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());

    let committed_va: u64 = 0x5000_0000;
    let sparse_dest: u64 = 0x5100_0000;
    let xmem_alloc_va: u64 = 0x5200_0000;
    let xmem_map_va: u64 = 0x5300_0000;
    let coarse_region_va: u64 = 0x5400_0000;
    let coarse_alloc_va: u64 = 0x5500_0000;
    let backing_base: u64 = 0x5600_0000;
    let slab_size: u64 = 65536;

    let make_buf = |sz: u64| {
        host.create_buffer(
            &BufferDesc::new(
                sz,
                BufferUsage {
                    unordered_access: true,
                    constant: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("buf")
    };
    let slab_buf = make_buf(slab_size);
    let committed_buf = make_buf(4096);
    buffer_addrs.insert(committed_va, 4096, committed_buf);
    buffer_addrs.insert_uma_slab(sparse_dest, slab_size, slab_buf);
    buffer_addrs.insert_uma_slab(xmem_alloc_va, slab_size, slab_buf);
    buffer_addrs.insert_uma_slab(xmem_map_va, slab_size, slab_buf);
    buffer_addrs.insert_uma_slab(coarse_region_va, slab_size, slab_buf);
    buffer_addrs.insert_uma_slab(coarse_alloc_va, slab_size, slab_buf);
    buffer_addrs.insert_uma_slab(backing_base, slab_size, slab_buf);
    buffer_addrs.apply_page_mapping_ops(&[XboxPageMappingOp::Map {
        dest_va: sparse_dest,
        backing_va: backing_base,
        byte_len: 12288,
    }]);

    let logical_calls = Arc::new(AtomicUsize::new(0));
    let logical_calls_cb = Arc::clone(&logical_calls);
    let logical_query: GuestLogicalExtentQueryCallback = Arc::new(move |addr| {
        logical_calls_cb.fetch_add(1, Ordering::Relaxed);
        let a = addr as u64;
        if a == xmem_alloc_va + 256 {
            Some(GuestLogicalExtent {
                source: GuestLogicalExtentSource::XMemAlloc,
                remaining_bytes: 1024,
            })
        } else if a == xmem_map_va + 512 {
            Some(GuestLogicalExtent {
                source: GuestLogicalExtentSource::XMemMapping,
                remaining_bytes: 2048,
            })
        } else if a == sparse_dest + 256 {
            // Must lose to higher-precedence `sparse_alias` in skip attribution and clamping.
            Some(GuestLogicalExtent {
                source: GuestLogicalExtentSource::XMemAlloc,
                remaining_bytes: 9999,
            })
        } else {
            None
        }
    });

    let va_calls = Arc::new(AtomicUsize::new(0));
    let va_calls_cb = Arc::clone(&va_calls);
    let va_query: VirtualAllocationQueryCallback = Arc::new(move |addr| {
        va_calls_cb.fetch_add(1, Ordering::Relaxed);
        let a = addr as u64;
        if a == coarse_region_va + 256 {
            Some(GuestVirtualAllocation {
                allocation_base: coarse_region_va as usize,
                allocation_size: slab_size as usize,
                region_base: coarse_region_va as usize,
                region_size: 32768,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        } else if a == coarse_alloc_va + 256 {
            Some(GuestVirtualAllocation {
                allocation_base: coarse_alloc_va as usize,
                allocation_size: slab_size as usize,
                region_base: coarse_alloc_va as usize,
                region_size: 0,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        } else {
            None
        }
    });

    let _rt_guard =
        D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(crate::FrameSink::new()), None)
            .with_guest_logical_extent_query(logical_query)
            .with_virtual_allocation_query(va_query)
            .enter();

    let importer = Arc::new(UmaAutoImporter::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        None,
        None,
        true,
    ));
    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(importer),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl");

    let params = vec![
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 1,
            register_space: 0,
        },
    ];
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.is_xbox = true;
        rec.compute_root = PhaseRootState::default();
        rec.compute_root.params = params;
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = 1u64 << 1;
        rec.compute_pso_mutating_unknown_root = false;
    }

    // Default `Off`: zero extra extent queries on bind and remains fail-closed.
    assert_eq!(cl.state.rt_control.diag_psb_uma_mode(), DiagPsbUmaMode::Off);
    let before_off = crate::trace::snapshot_gpu_execution_milestones();
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, coarse_region_va + 256);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, xmem_alloc_va + 256);
    }
    assert_eq!(logical_calls.load(Ordering::Relaxed), 0);
    assert_eq!(va_calls.load(Ordering::Relaxed), 0);
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert_eq!(
            rec.eval_compute_psb_bitcast_skip_reason(DiagPsbUmaMode::Off),
            Some("guarded_mutating_psb_unclamped_uma")
        );
        // Bind size is NOT clamped in default Off mode.
        assert_eq!(
            rec.compute_root.descriptors.get(&1).unwrap().1,
            slab_size - 256
        );
        assert!(rec.compute_root.verified_bounded_descriptors.is_empty());
    }
    let after_off = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before_off);
    assert_eq!(after_off.diag_psb_uma_admitted, 0);
    assert_eq!(after_off.diag_psb_uma_rejected_unknown, 0);

    // Enable `VerifiedExtent` without mutating process env vars.
    cl.state
        .rt_control
        .set_diag_psb_uma_mode(DiagPsbUmaMode::VerifiedExtent);

    // (a) Read-only unclamped SRV (param 0) + clamped/committed mutating UAV (param 1):
    //     admitted ONLY when `!mutating_unknown_root`.
    let before_a = crate::trace::snapshot_gpu_execution_milestones();
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, coarse_region_va + 256);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, committed_va);
    }
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert_eq!(
            rec.eval_compute_psb_bitcast_skip_reason(DiagPsbUmaMode::VerifiedExtent),
            None
        );
        assert!(rec.diag_psb_uma_admitted_in_list);
        // Flipping `mutating_unknown_root` forces fail-closed even though param 1 is committed.
        rec.compute_pso_mutating_unknown_root = true;
        assert_eq!(
            rec.eval_compute_psb_bitcast_skip_reason(DiagPsbUmaMode::VerifiedExtent),
            Some("guarded_mutating_psb_unclamped_uma")
        );
        // `uses_unguarded` always stays fail-closed as `unbounded_psb_bitcast`.
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_uses_unguarded_psb_bitcast = true;
        assert_eq!(
            rec.eval_compute_psb_bitcast_skip_reason(DiagPsbUmaMode::VerifiedExtent),
            Some("unbounded_psb_bitcast")
        );
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
    }
    let delta_a = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before_a);
    assert_eq!(delta_a.diag_psb_uma_admitted, 1);
    assert_eq!(delta_a.diag_psb_uma_rejected_unknown, 1);

    // (b) Trustworthy `xmem_alloc`, `xmem_mapping`, and `sparse_alias` clamp bound size BEFORE
    //     root block materialization and admit execution.
    for (va, expected_rem) in [
        (xmem_alloc_va + 256, 1024u64),
        (xmem_map_va + 512, 2048u64),
        (sparse_dest + 256, 12288u64 - 256),
    ] {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        unsafe {
            cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, va);
        }
        {
            let mut rec = cl.state.recording.lock().unwrap();
            assert_eq!(
                rec.compute_root.descriptors.get(&1).unwrap().1,
                expected_rem,
                "bound size must be clamped to trustworthy logical extent before root flush"
            );
            assert!(rec.compute_root.verified_bounded_descriptors.contains(&1));
            assert_eq!(
                rec.eval_compute_psb_bitcast_skip_reason(DiagPsbUmaMode::VerifiedExtent),
                None
            );
        }
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_admitted, 1);
    }

    // (c) Coarse `virtual_region` / `virtual_alloc` rebinds clear verification and fail closed;
    //     missing/unbound mutating root param also stays fail-closed.
    for coarse_va in [coarse_region_va + 256, coarse_alloc_va + 256] {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        unsafe {
            cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, coarse_va);
        }
        {
            let mut rec = cl.state.recording.lock().unwrap();
            assert!(!rec.compute_root.verified_bounded_descriptors.contains(&1));
            assert_eq!(
                rec.compute_root.descriptors.get(&1).unwrap().1,
                slab_size - 256
            );
            assert_eq!(
                rec.eval_compute_psb_bitcast_skip_reason(DiagPsbUmaMode::VerifiedExtent),
                Some("guarded_mutating_psb_unclamped_uma")
            );
        }
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_rejected_unknown, 1);
    }
    {
        let before = crate::trace::snapshot_gpu_execution_milestones();
        let mut rec = cl.state.recording.lock().unwrap();
        // Param 2 is unbound in `compute_root.descriptors` -> fail closed.
        rec.compute_pso_mutating_root_param_mask = (1u64 << 1) | (1u64 << 2);
        rec.compute_root.descriptors.remove(&2);
        rec.compute_root
            .set_descriptor(1, 0x1000, 1024, false, false, None, None);
        assert_eq!(
            rec.eval_compute_psb_bitcast_skip_reason(DiagPsbUmaMode::VerifiedExtent),
            Some("guarded_mutating_psb_unclamped_uma")
        );
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.diag_psb_uma_rejected_unknown, 1);
    }

    // (d) Off-bind-path attribution precedence: sparse_alias > xmem_alloc > xmem_mapping >
    //     virtual_region > virtual_alloc > unknown.
    let resolve_skip_source = |va: u64| -> (Option<&'static str>, Option<u64>) {
        cl.state
            .rt_control
            .set_diag_psb_uma_mode(DiagPsbUmaMode::Off);
        unsafe {
            cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, va);
        }
        let mut out = (None, None);
        crate::frame_inspect::with_capturing_phase_for_test(|| {
            let mut rec = cl.state.recording.lock().unwrap();
            let pending = rec.record_frame_inspect_skip(
                "unbounded_psb_bitcast_dispatches",
                Some(123),
                "guarded_mutating_psb_unclamped_uma",
            );
            drop(rec);
            if let Some((ev_idx, probes)) = pending {
                crate::cmdlist::recording::resolve_and_patch_psb_skip_extents(&cl, ev_idx, &probes);
            }
            let rec = cl.state.recording.lock().unwrap();
            let ev = rec.local_skip_events.last().expect("skip event");
            out = (
                ev.bound_root_buffers[1].guest_extent_source,
                ev.bound_root_buffers[1].guest_extent_remaining_bytes,
            );
        });
        out
    };
    assert_eq!(
        resolve_skip_source(sparse_dest + 256),
        (Some("sparse_alias"), Some(12288 - 256))
    );
    assert_eq!(
        resolve_skip_source(xmem_alloc_va + 256),
        (Some("xmem_alloc"), Some(1024))
    );
    assert_eq!(
        resolve_skip_source(xmem_map_va + 512),
        (Some("xmem_mapping"), Some(2048))
    );
    assert_eq!(
        resolve_skip_source(coarse_region_va + 256),
        (Some("virtual_region"), Some(32768 - 256))
    );
    assert_eq!(
        resolve_skip_source(coarse_alloc_va + 256),
        (Some("virtual_alloc"), Some(slab_size - 256))
    );
}

#[test]
fn guest_logical_extent_query_setter_survives_worker_thread_without_importer_query() {
    use crate::exports::{
        GuestLogicalExtent, GuestLogicalExtentQueryCallback, GuestLogicalExtentSource,
    };

    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let target_va = 0x7700_0000usize;
    let query: GuestLogicalExtentQueryCallback = Arc::new(move |addr| {
        (addr == target_va).then_some(GuestLogicalExtent {
            source: GuestLogicalExtentSource::XMemAlloc,
            remaining_bytes: 512,
        })
    });
    let importer = Arc::new(UmaAutoImporter::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        None,
        None,
        true,
    ));
    assert!(importer.guest_logical_extent_query().is_none());
    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(importer),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl");
    cl.state.set_guest_logical_extent_query(Some(query));

    let state = &cl.state;
    let resolved = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                // Worker thread never enters a `D3D12RuntimeContext`; resolution must come from
                // the callback installed via `set_guest_logical_extent_query` alone.
                state
                    .guest_logical_extent_query()
                    .and_then(|q| q(target_va))
            })
            .join()
            .expect("worker thread join")
    });
    assert_eq!(
        resolved,
        Some(GuestLogicalExtent {
            source: GuestLogicalExtentSource::XMemAlloc,
            remaining_bytes: 512,
        })
    );
}

#[test]
fn guest_logical_extent_query_importer_fallback_survives_worker_thread_without_setter() {
    use crate::exports::{
        GuestLogicalExtent, GuestLogicalExtentQueryCallback, GuestLogicalExtentSource,
    };

    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let target_va = 0x7700_0000usize;
    let query: GuestLogicalExtentQueryCallback = Arc::new(move |addr| {
        (addr == target_va).then_some(GuestLogicalExtent {
            source: GuestLogicalExtentSource::XMemAlloc,
            remaining_bytes: 512,
        })
    });
    let importer = Arc::new(
        UmaAutoImporter::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            None,
            None,
            true,
        )
        .with_guest_logical_extent_query(Some(query)),
    );
    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(importer),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl");
    // Fresh command list: never call `set_guest_logical_extent_query`, exercising the
    // `UmaAutoImporter` fallback at `cmdlist/mod.rs`.
    assert!(cl.state.guest_logical_extent_query.get().is_none());

    let state = &cl.state;
    let resolved = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                state
                    .guest_logical_extent_query()
                    .and_then(|q| q(target_va))
            })
            .join()
            .expect("worker thread join")
    });
    assert_eq!(
        resolved,
        Some(GuestLogicalExtent {
            source: GuestLogicalExtentSource::XMemAlloc,
            remaining_bytes: 512,
        })
    );
}

#[test]
fn fused_buffer_view_and_root_descriptor_fast_paths_match_and_avoid_redundant_alias_calls() {
    use crate::exports::{BackingAlias, BackingAliasResolver, XboxPageMappingOp};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let resolver_calls = Arc::new(AtomicUsize::new(0));
    let backing_base = 0x5000_0000u64;
    let alias_dest = 0x6000_0000u64;
    let non_aliased = 0x7000_0000u64;
    let calls_ref = Arc::clone(&resolver_calls);
    let resolver: BackingAliasResolver = Arc::new(move |va, _size| {
        calls_ref.fetch_add(1, Ordering::Relaxed);
        if (alias_dest..alias_dest + 0x1_0000).contains(&va) {
            BackingAlias::ContiguousBacking {
                backing_va: backing_base + (va - alias_dest),
            }
        } else {
            BackingAlias::NotAliased
        }
    });
    let reg = BufferAddressRegistry::with_backing_alias_resolver(Some(resolver));

    let usage = BufferUsage {
        unordered_access: true,
        constant: true,
        ..BufferUsage::NONE
    };
    let backing_buf = host
        .create_buffer(&BufferDesc::new(0x1_0000, usage).in_memory(MemoryClass::Upload))
        .expect("backing buffer");
    let backing_bda = host.buffer_address(backing_buf).expect("backing bda");
    let plain_buf = host
        .create_buffer(&BufferDesc::new(0x4000, usage).in_memory(MemoryClass::Upload))
        .expect("plain buffer");
    let plain_bda = host.buffer_address(plain_buf).expect("plain bda");

    reg.insert_uma_slab(backing_base, 0x1_0000, backing_buf);
    reg.insert(non_aliased, 0x4000, plain_buf);

    // Sparse alias emptiness flag transitions empty -> non-empty -> empty.
    assert_eq!(reg.active_sparse_alias_count(), 0);
    assert_eq!(reg.resolve_sparse_alias_remaining(alias_dest), None);
    assert_eq!(reg.try_translate_lookup_va(alias_dest), Some(None));
    reg.apply_page_mapping_ops(&[XboxPageMappingOp::Map {
        dest_va: alias_dest,
        backing_va: backing_base,
        byte_len: 0x1_0000,
    }]);
    assert_eq!(reg.active_sparse_alias_count(), 1);
    assert_eq!(
        reg.resolve_sparse_alias_remaining(alias_dest),
        Some(0x1_0000)
    );
    assert_eq!(
        reg.try_translate_lookup_va(alias_dest + 0x100),
        Some(Some(backing_base + 0x100))
    );
    reg.apply_page_mapping_ops(&[XboxPageMappingOp::Unmap {
        dest_va: alias_dest,
        byte_len: 0x1_0000,
    }]);
    assert_eq!(reg.active_sparse_alias_count(), 0);
    assert_eq!(reg.resolve_sparse_alias_remaining(alias_dest), None);

    // Placed extent emptiness flag + non-aliased single-resolver call guarantee.
    let tok = reg.insert_placed_extent(0x8000_0000, 0x1000).expect("tok");
    assert_eq!(reg.live_placed_extent_count(), 1);

    resolver_calls.store(0, Ordering::Relaxed);
    let (placed_src, whole_placed, covering) =
        reg.resolve_root_descriptor_fast(&*host, non_aliased + 0x100, 256);
    assert_eq!(placed_src, None);
    assert_eq!(whole_placed, None);
    assert_eq!(
        covering,
        Some((plain_buf, plain_bda + 0x100, 0x4000 - 0x100, false, false))
    );
    assert_eq!(
        resolver_calls.load(Ordering::Relaxed),
        1,
        "non-aliased root lookup must invoke backing_alias_resolver only once"
    );

    resolver_calls.store(0, Ordering::Relaxed);
    let fast_plain = reg
        .resolve_xbox_buffer_view_fast(&*host, non_aliased + 0x100, 0x200)
        .expect("fast plain hit");
    assert_eq!(fast_plain.slab_id, plain_buf);
    assert_eq!(fast_plain.slab_offset, 0x100);
    assert_eq!(fast_plain.host_addr, plain_bda + 0x100);
    assert_eq!(fast_plain.rem, 0x4000 - 0x100);
    assert_eq!(fast_plain.placed_rem, None);
    assert_eq!(
        resolver_calls.load(Ordering::Relaxed),
        1,
        "non-aliased buffer view lookup must invoke backing_alias_resolver only once"
    );

    // Aliased buffer view hit resolves through backing pool cleanly.
    let fast_alias = reg
        .resolve_xbox_buffer_view_fast(&*host, alias_dest + 0x200, 0x400)
        .expect("fast alias hit");
    assert_eq!(fast_alias.slab_id, backing_buf);
    assert_eq!(fast_alias.slab_offset, 0x200);
    assert_eq!(fast_alias.host_addr, backing_bda + 0x200);
    assert_eq!(fast_alias.rem, 0x1_0000 - 0x200);
    assert_eq!(fast_alias.placed_rem, None);

    // Short-span miss returns None so SRV/UAV falls back cleanly to auto-import.
    assert!(
        reg.resolve_xbox_buffer_view_fast(&*host, non_aliased + 0x3F00, 0x200)
            .is_none()
    );

    // Placed-extent clamping matches and empties cleanly on removal.
    let tok_plain = reg.insert_placed_extent(non_aliased, 0x400).expect("tok2");
    let fast_clamped = reg
        .resolve_xbox_buffer_view_fast(&*host, non_aliased + 0x100, 0x800)
        .expect("fast clamped hit");
    assert_eq!(fast_clamped.placed_rem, Some(0x300));
    assert_eq!(fast_clamped.slab_id, plain_buf);

    reg.remove_placed_extent(tok_plain);
    reg.remove_placed_extent(tok);
    assert_eq!(reg.live_placed_extent_count(), 0);
}
