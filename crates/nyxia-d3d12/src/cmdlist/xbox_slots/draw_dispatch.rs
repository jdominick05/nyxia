//! Xbox-origin `DispatchX` (slot 80) and inline command-buffer upload allocation (slot 148).

use crate::exports::{
    GuestAllocationOutcome, GuestVirtualAllocation, VirtualAllocationQueryCallback,
};
use crate::resource::{
    GuestVaSync, new_guest_va_sync_buffer_inner, range_touches_physical_allocation,
};
use crate::types::d3d12_guest_committed_resource_attributes;
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use std::ffi::c_void;
use std::sync::Arc;

use super::super::copy::align_up_u64;
use super::super::draws::cmd_dispatch_with_flags;
use super::super::recording::{
    AlignedHeapBlock, InlineUploadBacking, InlineUploadBlock, InlineUploadCpuBacking,
};
use super::super::{ID3D12GraphicsCommandList, is_active_cmdlist};

nyxia_guest_fn! {
/// Xbox-origin `ID3D12GraphicsCommandList::DispatchX` handler (slot 80, offset `0x280`).
///
/// Exact 5-argument Win64 ABI matching `Dispatch(x, y, z)` plus trailing `UINT Flags` on the
/// stack. When `flags & 0x20 != 0` (`THREAD_DIMENSIONS`), `(x, y, z)` are thread dimensions and
/// are divided by the active compute pipeline's SPIR-V `LocalSize` via `div_ceil` (preserving `0`
/// as `0`). Otherwise `(x, y, z)` are forwarded as threadgroup dimensions. Validates live `this`
/// via [`is_active_cmdlist`] and delegates to [`cmd_dispatch_with_flags`], preserving closed-list
/// rejection, `PipelineKind::Unavailable` skip, no-PSO rejection, inline-upload raw-VA guarding,
/// compute-segment switching, and compute root flushing.
pub(in crate::cmdlist) unsafe extern "win64" fn xbox_cmdlist_ext_slot_80(
    this: *mut c_void,
    x: u32,
    y: u32,
    z: u32,
    flags: u32,
) {
    if !is_active_cmdlist(this) {
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    unsafe { cmd_dispatch_with_flags(this, x, y, z, flags) };
}
}

/// Default chunk size for Xbox slot-148 inline command-buffer upload allocations (256 KiB).
///
/// Always `>= 64 KiB` so `XMemAllocDefault` routes guest chunks through `WindowsMemory::reserve`
/// (`< 40-bit` GPU VA space on Windows) while amortizing buffer creation across small inline
/// constant and shader-parameter allocations.
pub(in crate::cmdlist) const DEFAULT_INLINE_UPLOAD_CHUNK_BYTES: u64 = 256 * 1024;

/// Maximum single allocation size accepted by Xbox slot-148 inline upload allocation (64 MiB).
pub(in crate::cmdlist) const MAX_INLINE_UPLOAD_ALLOC_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum explicit power-of-two alignment accepted by Xbox slot-148 inline upload allocation
/// (64 KiB).
pub(in crate::cmdlist) const MAX_INLINE_UPLOAD_ALIGNMENT: u64 = 64 * 1024;

/// Minimum remaining buffer span guaranteed past any slot-148 pointer so `record_root_descriptor`
/// resolves on its `ROOT_DESC_MIN_SPAN` (256 B) fast path.
const INLINE_UPLOAD_ROOT_DESC_MIN_SPAN: u64 = 256;

/// Minimum 64 KiB chunk granularity for guest-allocator / virtual-memory backing.
const INLINE_UPLOAD_CHUNK_GRANULARITY: u64 = 64 * 1024;

/// Build an owned-range query callback confirming `[base .. base + size)` is committed and
/// CPU-readable for slot-148 `GuestVaSync` fallback blocks.
fn owned_inline_upload_allocation_query(
    base: usize,
    size: usize,
) -> VirtualAllocationQueryCallback {
    const PAGE_READWRITE: u32 = 0x04;
    let end = base.checked_add(size);
    Arc::new(move |addr: usize| {
        let end = end?;
        if base == 0 || size == 0 || addr < base || addr >= end {
            return None;
        }
        Some(GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: size,
            region_base: base,
            region_size: size,
            committed: true,
            protection: PAGE_READWRITE,
            is_physical: false,
        })
    })
}

nyxia_guest_fn! {
/// Xbox-origin inline command-buffer upload allocation handler (slot 148, offset `0x4a0`).
///
/// Exact 3-argument Win64 ABI `(this, size: u64, alignment: u64) -> *mut u8`.
/// - Returns null fail-closed when `this` is invalid/unregistered, the command list is closed,
///   `size == 0` or exceeds [`MAX_INLINE_UPLOAD_ALLOC_BYTES`] / `max_buffer_bytes`, or `alignment`
///   is non-zero and not a power of two `<= 64 KiB`.
/// - Normalizes `alignment == 0` to `16` and enforces a minimum 4-byte alignment so every returned
///   pointer satisfies Gantry root-descriptor alignment requirements.
/// - Bump-allocates zero-initialized slices from per-command-list chunks backed by a GPU-visible
///   host buffer registered in `BufferAddressRegistry` (zero-copy `import_host_buffer` preferred,
///   falling back cleanly to `MemoryClass::Upload` + `GuestVaSync` / `Close()` upload flush).
pub(in crate::cmdlist) unsafe extern "win64" fn xbox_cmdlist_ext_slot_148(
    this: *mut c_void,
    size: u64,
    alignment: u64,
) -> *mut u8 {
    if !is_active_cmdlist(this) {
        return std::ptr::null_mut();
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return std::ptr::null_mut();
    };
    if size == 0
        || size > MAX_INLINE_UPLOAD_ALLOC_BYTES
        || size > isize::MAX as u64
        || usize::try_from(size).is_err()
    {
        return std::ptr::null_mut();
    }
    if alignment != 0 && (!alignment.is_power_of_two() || alignment > MAX_INLINE_UPLOAD_ALIGNMENT) {
        return std::ptr::null_mut();
    }
    let effective_align = (if alignment == 0 { 16 } else { alignment }).max(4);
    let host_max_buffer_bytes = obj.state.host.features().max_buffer_bytes;
    if host_max_buffer_bytes != 0 && size > host_max_buffer_bytes {
        return std::ptr::null_mut();
    }
    let min_tail = if host_max_buffer_bytes != 0 {
        INLINE_UPLOAD_ROOT_DESC_MIN_SPAN.min(host_max_buffer_bytes)
    } else {
        INLINE_UPLOAD_ROOT_DESC_MIN_SPAN
    };

    // Fast path: bump-allocate from an existing chunk on this command list.
    {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if rec.closed {
            return std::ptr::null_mut();
        }
        for block in rec.inline_upload_blocks.iter_mut().rev() {
            if let Some(ptr) = block.try_bump_alloc(size, effective_align, min_tail) {
                return ptr;
            }
        }
    }

    // Slow path (outside the `Recording` lock): allocate a new backing chunk and host buffer.
    let import_align_opt = obj
        .state
        .host
        .host_memory_import_alignment()
        .filter(|&a| a != 0 && a.is_power_of_two());
    let min_needed = size.max(min_tail);
    let mut target_usable = DEFAULT_INLINE_UPLOAD_CHUNK_BYTES.max(min_needed);
    if host_max_buffer_bytes != 0 {
        target_usable = target_usable.min(host_max_buffer_bytes).max(min_needed);
    }
    let chunk_gran = match import_align_opt {
        Some(ia) if ia <= MAX_INLINE_UPLOAD_ALLOC_BYTES => INLINE_UPLOAD_CHUNK_GRANULARITY.max(ia),
        _ => INLINE_UPLOAD_CHUNK_GRANULARITY,
    };
    let usable_size = if let Some(aligned) = align_up_u64(target_usable, chunk_gran)
        && aligned <= isize::MAX as u64
        && (host_max_buffer_bytes == 0 || aligned <= host_max_buffer_bytes)
    {
        aligned
    } else if let Some(ia) = import_align_opt
        && let Some(aligned) = align_up_u64(min_needed, ia)
        && aligned <= isize::MAX as u64
        && (host_max_buffer_bytes == 0 || aligned <= host_max_buffer_bytes)
    {
        aligned
    } else if let Some(aligned) = align_up_u64(target_usable, 4)
        && aligned <= isize::MAX as u64
        && (host_max_buffer_bytes == 0 || aligned <= host_max_buffer_bytes)
    {
        aligned
    } else if let Some(aligned) = align_up_u64(min_needed, 4)
        && aligned <= isize::MAX as u64
        && (host_max_buffer_bytes == 0 || aligned <= host_max_buffer_bytes)
    {
        aligned
    } else {
        min_needed
    };
    let Ok(usable_size_usize) = usize::try_from(usable_size) else {
        return std::ptr::null_mut();
    };
    let block_align = match import_align_opt {
        Some(ia) if ia <= MAX_INLINE_UPLOAD_ALLOC_BYTES => effective_align.max(ia).max(4096),
        _ => effective_align.max(4096),
    };
    let Ok(block_align_usize) = usize::try_from(block_align) else {
        return std::ptr::null_mut();
    };

    let (usable_base, cpu_backing, is_guest_alloc) =
        if let Some(allocator) = obj.state.resource_allocator() {
            let slack = block_align.saturating_sub(1);
            let Some(raw_req_u64) = usable_size.checked_add(slack) else {
                return std::ptr::null_mut();
            };
            // Keep `alloc_size >= 64 KiB` so `XMemAllocDefault` routes through
            // `WindowsMemory::reserve` (`< 40-bit` GPU VA space on Windows).
            let Some(alloc_size_u64) = align_up_u64(
                raw_req_u64.max(INLINE_UPLOAD_CHUNK_GRANULARITY),
                INLINE_UPLOAD_CHUNK_GRANULARITY,
            ) else {
                return std::ptr::null_mut();
            };
            let Ok(alloc_size) = usize::try_from(alloc_size_u64) else {
                return std::ptr::null_mut();
            };
            if alloc_size > isize::MAX as usize {
                return std::ptr::null_mut();
            }
            let attributes = d3d12_guest_committed_resource_attributes(alloc_size_u64);
            match allocator.allocate(alloc_size, attributes) {
                GuestAllocationOutcome::Allocated(raw_addr) if raw_addr != 0 => {
                    let Some(raw_end) = raw_addr.checked_add(alloc_size) else {
                        allocator.free(raw_addr, attributes);
                        return std::ptr::null_mut();
                    };
                    let Some(aligned_base_u64) = align_up_u64(raw_addr as u64, block_align) else {
                        allocator.free(raw_addr, attributes);
                        return std::ptr::null_mut();
                    };
                    let Ok(aligned_base) = usize::try_from(aligned_base_u64) else {
                        allocator.free(raw_addr, attributes);
                        return std::ptr::null_mut();
                    };
                    let Some(usable_end) = aligned_base.checked_add(usable_size_usize) else {
                        allocator.free(raw_addr, attributes);
                        return std::ptr::null_mut();
                    };
                    if aligned_base == 0 || usable_end > raw_end {
                        allocator.free(raw_addr, attributes);
                        return std::ptr::null_mut();
                    }
                    (
                        aligned_base,
                        InlineUploadCpuBacking::Guest {
                            allocator,
                            raw_addr,
                            attributes,
                        },
                        true,
                    )
                }
                GuestAllocationOutcome::Allocated(_) | GuestAllocationOutcome::Failed => {
                    return std::ptr::null_mut();
                }
                GuestAllocationOutcome::Skipped => {
                    let heap_align = block_align_usize.max(4096);
                    let Some(heap) = AlignedHeapBlock::new_zeroed(usable_size_usize, heap_align)
                    else {
                        return std::ptr::null_mut();
                    };
                    (heap.base_addr(), InlineUploadCpuBacking::Heap(heap), false)
                }
            }
        } else {
            let heap_align = block_align_usize.max(4096);
            let Some(heap) = AlignedHeapBlock::new_zeroed(usable_size_usize, heap_align) else {
                return std::ptr::null_mut();
            };
            (heap.base_addr(), InlineUploadCpuBacking::Heap(heap), false)
        };

    let usage = BufferUsage {
        copy_source: true,
        copy_dest: true,
        vertex: true,
        index: true,
        constant: true,
        shader_read: true,
        unordered_access: true,
        indirect: true,
    };
    let buf_desc = BufferDesc::new(usable_size, usage).in_memory(MemoryClass::Upload);
    let touches_physical = is_guest_alloc
        && obj.state.virtual_allocation_query().is_some_and(|q| {
            range_touches_physical_allocation(&q, usable_base as u64, usable_size)
        });
    let import_eligible = !touches_physical
        && import_align_opt.is_some_and(|ia| {
            (usable_base as u64).is_multiple_of(ia) && usable_size.is_multiple_of(ia)
        });

    let mut imported_buf = None;
    if import_eligible {
        let reserve_result = match obj.state.uma_importer.as_ref() {
            Some(uma) => uma
                .active_host_imports
                .try_reserve(usable_base, usable_size_usize)
                .map(Some),
            None => Some(None),
        };
        if let Some(mut range_guard) = reserve_result {
            // Without an importer there is no guard to keep write tracking off these pages.
            if range_guard.is_none() {
                nyxia_os::write_track::device_access(usable_base, usable_size_usize);
            }
            // SAFETY: `[usable_base .. usable_base + usable_size_usize)` is owned by
            // `cpu_backing` (which remains committed and CPU-accessible until after GPU completion
            // and `destroy_buffer`, or leaked on quiesce failure), non-physical, reserved in
            // `active_host_imports` against overlapping imports, and aligned to
            // `host_memory_import_alignment()`.
            match unsafe { obj.state.host.import_host_buffer(&buf_desc, usable_base) } {
                Ok(buf_id) => {
                    if let Some(reaper) = obj
                        .state
                        .uma_importer
                        .as_ref()
                        .and_then(|u| u.deferred_buffer_reaper_ref())
                    {
                        reaper.note_live_buffer(&*obj.state.host, buf_id, buf_desc.size);
                    }
                    // The aligned-heap fallback is emulator memory, not a guest import.
                    if is_guest_alloc && let Some(guard) = range_guard.as_mut() {
                        guard.mark_guest_import();
                    }
                    imported_buf = Some((buf_id, range_guard));
                }
                Err(_) => drop(range_guard),
            }
        }
    }

    let mut block = if let Some((buf_id, import_range)) = imported_buf {
        InlineUploadBlock {
            buf_id,
            usable_base,
            usable_size,
            cursor: 0,
            backing: InlineUploadBacking::Imported {
                import_range,
                cpu_backing,
            },
        }
    } else {
        // Zero guest-allocated fallback chunks once so `GuestVaSync` diffs and `Close()` uploads
        // never read stale bytes in inter-slice alignment padding.
        if is_guest_alloc {
            // SAFETY: `[usable_base .. usable_base + usable_size_usize)` lies strictly inside our
            // newly allocated `Guest` backing.
            unsafe { (usable_base as *mut u8).write_bytes(0, usable_size_usize) };
        }
        let Ok(buf_id) = obj.state.host.create_buffer(&buf_desc) else {
            drop(cpu_backing);
            return std::ptr::null_mut();
        };
        if let Some(reaper) = obj
            .state
            .uma_importer
            .as_ref()
            .and_then(|u| u.deferred_buffer_reaper_ref())
        {
            reaper.note_live_buffer(&*obj.state.host, buf_id, buf_desc.size);
        }
        let backing = if let Some(upload_tracker) = obj
            .state
            .uma_importer
            .as_ref()
            .and_then(|u| u.upload_tracker.as_ref())
        {
            let owned_query = owned_inline_upload_allocation_query(usable_base, usable_size_usize);
            let pin: Box<dyn crate::exports::GuestMemoryPin> = Box::new(cpu_backing);
            let guest_va_sync = GuestVaSync::with_initial_and_pin(
                usable_base,
                usable_size_usize,
                owned_query,
                Vec::new(),
                pin,
            );
            let resource_inner = new_guest_va_sync_buffer_inner(
                Arc::clone(&obj.state.host),
                buf_id,
                usable_size,
                usable_base as u64,
                upload_tracker,
                guest_va_sync,
            );
            InlineUploadBacking::GuestVaSync { resource_inner }
        } else {
            InlineUploadBacking::HostUploadFallback { cpu_backing }
        };
        InlineUploadBlock {
            buf_id,
            usable_base,
            usable_size,
            cursor: 0,
            backing,
        }
    };

    let Some(ptr) = block.try_bump_alloc(size, effective_align, min_tail) else {
        block.destroy_after_quiesce(&*obj.state.host);
        return std::ptr::null_mut();
    };

    let buf_id = block.buf_id;
    {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if rec.closed {
            drop(rec);
            block.destroy_after_quiesce(&*obj.state.host);
            return std::ptr::null_mut();
        }
        rec.ensure_recording_epoch();
        obj.state
            .buffer_addrs
            .insert(usable_base as u64, usable_size, buf_id);
        rec.inline_upload_blocks.push(block);
    }
    crate::frame_inspect::register_buffer_if_enabled(&obj.state.host, buf_id);
    ptr
}
}
