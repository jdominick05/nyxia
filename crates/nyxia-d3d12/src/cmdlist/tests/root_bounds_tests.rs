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
            rec.compute_root.descriptors.get(&2),
            Some(&(slab_bda + PLACED_OFFSET, PLACED_SIZE))
        );
        assert_eq!(
            rec.compute_root.descriptors.get(&1),
            Some(&(slab_bda + PLACED_OFFSET + 4000, PLACED_SIZE - 4000))
        );
        assert_eq!(
            rec.compute_root.descriptors.get(&0),
            Some(&(
                slab_bda + PLACED_OFFSET + PLACED_SIZE,
                (SLAB_SIZE as u64) - (PLACED_OFFSET + PLACED_SIZE)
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
            rec.compute_root.descriptors.get(&2),
            Some(&(slab_bda + PLACED_OFFSET + 512, PLACED_SIZE - 512))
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
            rec.compute_root.descriptors.get(&2),
            Some(&(slab_bda + PLACED_OFFSET, (SLAB_SIZE as u64) - PLACED_OFFSET))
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
            rec.compute_root.descriptors.get(&2),
            Some(&(bda_a + 256, PLACED_SIZE - 256))
        );
        assert_eq!(
            rec.compute_root.descriptors.get(&1),
            Some(&(bda_b + 512, (SLAB_SIZE as u64) - 512))
        );
    }

    buffer_addrs.remove_placed_extent(token);
    assert_eq!(unsafe { (xvt.close)(cl_ptr) }, S_OK);
    drop(buf_a);
    drop(buf_b);
}
