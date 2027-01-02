//! Descriptor heap validation, allocation, creation, and handle increment size.

use crate::com::{E_FAIL, E_INVALIDARG, E_OUTOFMEMORY, GUID, HRESULT, S_FALSE, S_OK};
use crate::device::return_device_child;
use crate::heap::{
    CpuDescriptorSlot, DESCRIPTOR_HANDLE_INCREMENT, HeapCpuBacking,
    MAX_DESCRIPTOR_HEAP_DESCRIPTORS, OwnedHeapBacking, RegistryInsertError,
    new_descriptor_heap_with_last_synced, try_alloc_descriptor_heap_backing_or_release,
    try_alloc_descriptor_heap_last_synced, try_alloc_descriptor_heap_mirror,
    try_alloc_descriptor_heap_storage,
};
use crate::placement::{
    DescriptorPlacementExtension, classify_placement_extension, read_placement_extension,
    validate_placement_range,
};
use crate::trace::{trace_create_descriptor_heap, trace_device_slot};
use crate::types::{
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
};
use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind};
use gantry_host_api::{DescriptorHeapId, GpuError};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::Arc;

use super::super::{DEVICE_NODE_COUNT, DeviceOrigin, ID3D12Device, is_active_device};

const DESCRIPTOR_HEAP_BACKING_NONE: &str = "none";

const DESCRIPTOR_HEAP_BACKING_CBV_SRV_UAV: &str = "host-cbv-srv-uav";

const DESCRIPTOR_HEAP_BACKING_SAMPLER: &str = "host-sampler";

const DESCRIPTOR_HEAP_BACKING_CPU_ONLY: &str = "cpu-only";

const DESCRIPTOR_HEAP_BACKING_PLACED_CBV_SRV_UAV: &str = "placed-cbv-srv-uav";

const DESCRIPTOR_HEAP_BACKING_PLACED_SAMPLER: &str = "placed-sampler";

const DESCRIPTOR_HEAP_BACKING_PLACED_CPU_ONLY: &str = "placed-cpu-only";

pub(in crate::device) fn is_valid_node_mask(node_mask: u32, node_count: u32) -> bool {
    if node_mask == 0 {
        return true;
    }
    if node_mask.count_ones() != 1 {
        return false;
    }
    if node_count >= 32 {
        return true;
    }
    let valid_bits = (1u32 << node_count) - 1;
    node_mask & !valid_bits == 0
}

pub(in crate::device) fn validate_descriptor_heap_desc(
    desc: &D3D12_DESCRIPTOR_HEAP_DESC,
) -> HRESULT {
    if desc.num_descriptors == 0 {
        return E_INVALIDARG;
    }
    if desc.num_descriptors > MAX_DESCRIPTOR_HEAP_DESCRIPTORS {
        return E_OUTOFMEMORY;
    }
    if desc.flags & !D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0 {
        return E_INVALIDARG;
    }
    if !is_valid_node_mask(desc.node_mask, DEVICE_NODE_COUNT) {
        return E_INVALIDARG;
    }
    match desc.ty {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => S_OK,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV | D3D12_DESCRIPTOR_HEAP_TYPE_DSV => {
            if desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0 {
                E_INVALIDARG
            } else {
                S_OK
            }
        }
        _ => E_INVALIDARG,
    }
}

fn map_descriptor_heap_host_error(error: GpuError) -> HRESULT {
    match error {
        GpuError::OutOfMemory => E_OUTOFMEMORY,
        _ => E_FAIL,
    }
}

fn create_descriptor_heap_inner(
    this: *mut c_void,
    desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    riid: *const GUID,
    pp_heap: *mut *mut c_void,
    desc_out: &mut Option<D3D12_DESCRIPTOR_HEAP_DESC>,
    riid_out: &mut Option<GUID>,
) -> (HRESULT, &'static str) {
    create_descriptor_heap_inner_with_probe(
        this,
        desc,
        riid,
        pp_heap,
        desc_out,
        riid_out,
        read_placement_extension,
        validate_placement_range,
    )
}

pub(in crate::device) fn create_descriptor_heap_inner_with_probe<R, V>(
    this: *mut c_void,
    desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    riid: *const GUID,
    pp_heap: *mut *mut c_void,
    desc_out: &mut Option<D3D12_DESCRIPTOR_HEAP_DESC>,
    riid_out: &mut Option<GUID>,
    read_extension: R,
    validate_range: V,
) -> (HRESULT, &'static str)
where
    R: FnOnce(*const D3D12_DESCRIPTOR_HEAP_DESC) -> Option<DescriptorPlacementExtension>,
    V: FnOnce(usize, usize) -> bool,
{
    if !is_active_device(this) {
        if !pp_heap.is_null() && (pp_heap as usize).is_multiple_of(align_of::<*mut c_void>()) {
            // SAFETY: Checked non-null and pointer-aligned caller output slot.
            unsafe { *pp_heap = std::ptr::null_mut() };
        }
        return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered device pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
    };
    if pp_heap.is_null() {
        // Capability-test path: validate the descriptor but never read `riid`, probe the
        // extension, allocate storage, or call the host.
        if desc.is_null() {
            return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
        }
        // SAFETY: Checked non-null caller descriptor; copied once with an unaligned read.
        let d = unsafe { std::ptr::read_unaligned(desc) };
        *desc_out = Some(d);
        let hr = validate_descriptor_heap_desc(&d);
        if hr != S_OK {
            return (hr, DESCRIPTOR_HEAP_BACKING_NONE);
        }
        return (S_FALSE, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    if !(pp_heap as usize).is_multiple_of(align_of::<*mut c_void>()) {
        return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    // Clear the caller output before any fallible work.
    // SAFETY: `pp_heap` was checked non-null and pointer-aligned.
    unsafe { *pp_heap = std::ptr::null_mut() };
    if desc.is_null() {
        return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    // SAFETY: Checked non-null caller descriptor; copied once with an unaligned read.
    let d = unsafe { std::ptr::read_unaligned(desc) };
    *desc_out = Some(d);
    let validation = validate_descriptor_heap_desc(&d);
    if validation != S_OK {
        return (validation, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    let riid_copy = if riid.is_null() {
        None
    } else {
        // SAFETY: Checked non-null caller IID; copied once with an unaligned read.
        let guid = unsafe { std::ptr::read_unaligned(riid) };
        *riid_out = Some(guid);
        Some(guid)
    };
    // Placement detection happens only after descriptor validation and only for real creation.
    let extension = read_extension(desc);
    let placement_backing = match classify_placement_extension(&d, extension, validate_range) {
        Ok(backing) => backing,
        Err(hr) => return (hr, DESCRIPTOR_HEAP_BACKING_NONE),
    };
    if let Some(backing) = placement_backing {
        if !dev
            .state
            .descriptors
            .cpu_range_available(backing.address, backing.byte_len)
        {
            return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
        }
    }
    let placed = placement_backing.is_some();
    let shader_visible = d.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0;
    let is_shader_heap = d.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        || d.ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    // When write tracking is enabled on a placed shader-visible descriptor heap, evict only
    // overlapping auto-imported UMA slabs first, then bar future host buffer imports over the
    // non-overlapping chunk subranges so `write_track` protects free heap pages. Pre-existing
    // explicit placed-buffer imports must never be evicted here because unified-memory titles
    // can alias live GPU UAVs, root views, and indirect buffers inside the overlapped range.
    let no_import_guards = if let Some(backing) = placement_backing
        && shader_visible
        && is_shader_heap
        && dev.state.descriptors.tracks_writes()
        && let Some((chunk_start, chunk_end)) =
            crate::resource::ActiveHostImportRegistry::excluded_chunk_range(
                backing.address,
                backing.byte_len,
            ) {
        let _ = dev.state.uma_importer.evict_overlapping_slabs_detailed(
            &[(chunk_start as u64, chunk_end as u64)],
            crate::cmdlist::EvictSlabScope::AutoOnly,
        );
        dev.state
            .active_host_imports
            .exclude_non_overlapping_ranges(backing.address, backing.byte_len)
    } else {
        Vec::new()
    };
    // Which memory a heap that every submission reads in full lives in: physical memory can
    // have a second mapping, which decides whether its writes could be tracked.
    if let Some(backing) = placement_backing
        && shader_visible
        && d.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        && let Some(info) = dev
            .state
            .virtual_allocation_query
            .as_ref()
            .and_then(|query| query(backing.address))
    {
        eprintln!(
            "[nyxia-d3d12] placed descriptor heap slots={} physical_memory={} protection={:#x} \
             allocation_bytes={}",
            d.num_descriptors, info.is_physical, info.protection, info.allocation_size
        );
    }
    // Create the host heap before allocating local storage/mirror so a host size/memory refusal
    // cannot trigger an eager multi-MiB local allocation first.
    let mut host_heap: Option<DescriptorHeapId> = None;
    let backing_label = match d.ty {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => {
            let mut hd =
                DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, d.num_descriptors);
            hd.shader_visible = shader_visible;
            match dev.state.host.create_descriptor_heap(&hd) {
                Ok(id) => {
                    host_heap = Some(id);
                    if placed {
                        DESCRIPTOR_HEAP_BACKING_PLACED_CBV_SRV_UAV
                    } else {
                        DESCRIPTOR_HEAP_BACKING_CBV_SRV_UAV
                    }
                }
                Err(error) => {
                    return (
                        map_descriptor_heap_host_error(error),
                        DESCRIPTOR_HEAP_BACKING_NONE,
                    );
                }
            }
        }
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => {
            let mut hd = DescriptorHeapDesc::new(DescriptorKind::Sampler, d.num_descriptors);
            hd.shader_visible = shader_visible;
            match dev.state.host.create_descriptor_heap(&hd) {
                Ok(id) => {
                    host_heap = Some(id);
                    if placed {
                        DESCRIPTOR_HEAP_BACKING_PLACED_SAMPLER
                    } else {
                        DESCRIPTOR_HEAP_BACKING_SAMPLER
                    }
                }
                Err(error) => {
                    return (
                        map_descriptor_heap_host_error(error),
                        DESCRIPTOR_HEAP_BACKING_NONE,
                    );
                }
            }
        }
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV | D3D12_DESCRIPTOR_HEAP_TYPE_DSV => {
            if placed {
                DESCRIPTOR_HEAP_BACKING_PLACED_CPU_ONLY
            } else {
                DESCRIPTOR_HEAP_BACKING_CPU_ONLY
            }
        }
        _ => return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE),
    };
    let allocate_last_synced = dev.state.device_origin == DeviceOrigin::Xbox;
    let allocated: Result<
        (
            HeapCpuBacking,
            Vec<CpuDescriptorSlot>,
            crate::heap::SyncedWords,
        ),
        HRESULT,
    > = match placement_backing {
        Some(placed_backing) => try_alloc_descriptor_heap_backing_or_release(
            host_heap,
            || {
                let mirror = try_alloc_descriptor_heap_mirror(d.num_descriptors)?;
                let last_synced = try_alloc_descriptor_heap_last_synced(&d, allocate_last_synced)?;
                Ok((HeapCpuBacking::Placed(placed_backing), mirror, last_synced))
            },
            |id| dev.state.host.destroy_descriptor_heap(id),
        ),
        None => {
            let want_watched = dev.state.device_origin == DeviceOrigin::Xbox
                && shader_visible
                && (d.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
                    || d.ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
                && d.num_descriptors > 0;
            let dirty_tracker = if want_watched {
                dev.state.upload_tracker.dirty_page_tracker()
            } else {
                None
            };
            try_alloc_descriptor_heap_backing_or_release(
                host_heap,
                || {
                    let byte_len =
                        (d.num_descriptors as usize).checked_mul(DESCRIPTOR_HANDLE_INCREMENT);
                    let owned = if let (Some(tracker), Some(len)) = (dirty_tracker, byte_len)
                        && let Some(memory) = tracker.allocate_watched(len)
                        && memory.capacity() >= len
                        && memory.base_addr() != 0
                        && memory
                            .base_addr()
                            .is_multiple_of(DESCRIPTOR_HANDLE_INCREMENT)
                    {
                        let mirror = try_alloc_descriptor_heap_mirror(d.num_descriptors)?;
                        (
                            OwnedHeapBacking::Watched {
                                memory,
                                num_descriptors: d.num_descriptors as usize,
                            },
                            mirror,
                        )
                    } else {
                        let (storage, mirror) =
                            try_alloc_descriptor_heap_storage(d.num_descriptors)?;
                        (OwnedHeapBacking::Heap(storage), mirror)
                    };
                    let last_synced =
                        try_alloc_descriptor_heap_last_synced(&d, allocate_last_synced)?;
                    Ok((HeapCpuBacking::Owned(owned.0), owned.1, last_synced))
                },
                |id| dev.state.host.destroy_descriptor_heap(id),
            )
        }
    };
    let (cpu_backing, slots, last_synced) = match allocated {
        Ok(allocated) => allocated,
        Err(hr) => return (hr, DESCRIPTOR_HEAP_BACKING_NONE),
    };
    let heap = match new_descriptor_heap_with_last_synced(
        Arc::clone(&dev.state.host),
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.deferred_view_reaper),
        Arc::clone(&dev.state.deferred_host_handle_reaper),
        d,
        host_heap,
        cpu_backing,
        slots,
        last_synced,
    ) {
        Ok(heap) => heap,
        Err(RegistryInsertError::RangeConflict) => {
            return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
        }
        Err(RegistryInsertError::IdExhausted) => {
            return (E_OUTOFMEMORY, DESCRIPTOR_HEAP_BACKING_NONE);
        }
    };
    if !no_import_guards.is_empty() {
        dev.state
            .descriptors
            .set_no_import_guards(heap.state.heap_id, no_import_guards);
    }
    let hr = match riid_copy {
        Some(guid) => return_device_child(this, heap, &guid as *const GUID, pp_heap),
        None => return_device_child(this, heap, std::ptr::null(), pp_heap),
    };
    (hr, backing_label)
}

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_create_descriptor_heap(
    this: *mut c_void,
    desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    riid: *const GUID,
    pp_heap: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(14, "CreateDescriptorHeap", this);
    let mut desc_copy = None;
    let mut riid_copy = None;
    let (hr, backing) =
        create_descriptor_heap_inner(this, desc, riid, pp_heap, &mut desc_copy, &mut riid_copy);
    trace_create_descriptor_heap(this, desc_copy, pp_heap.is_null(), riid_copy, backing, hr);
    hr
}
}

nyxia_guest_fn! {
/// `ID3D12Device::GetDescriptorHandleIncrementSize` (slot 15): uniform `32` bytes per slot.
///
/// Public docs leave the increment implementation/device specific (it includes padding), but
/// this crate's CPU/GPU handles are self-encoded by `heap.rs` with the single stride
/// `DESCRIPTOR_HANDLE_INCREMENT = 32`, so every `D3D12_DESCRIPTOR_HEAP_TYPE` (including valid
/// types `0..=3`) returns `32` to keep guest handle arithmetic and decoding consistent.
pub(in crate::device) unsafe extern "win64" fn dev_get_descriptor_handle_increment_size(
    this: *mut c_void,
    _ty: D3D12_DESCRIPTOR_HEAP_TYPE,
) -> u32 {
    trace_device_slot(15, "GetDescriptorHandleIncrementSize", this);
    DESCRIPTOR_HANDLE_INCREMENT as u32
}
}
