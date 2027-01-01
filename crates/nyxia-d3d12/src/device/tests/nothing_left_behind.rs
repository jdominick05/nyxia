//! The same frame a thousand times leaves nothing behind.

use super::*;
use crate::com::IID_ID3D12RESOURCE;
use crate::types::{
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SRV_DIMENSION_BUFFER, D3D12_UAV_DIMENSION_BUFFER,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, DXGI_FORMAT_UNKNOWN,
};

/// Views the frame makes into the ring, at addresses and sizes no earlier frame used.
const VIEWS: u32 = 16;
/// Every view of a frame: those, one of the frame's own buffer, and an SRV and a UAV.
const SLOTS: u32 = VIEWS + 3;
const RING: u64 = 1 << 20;
const TRANSIENT: u64 = 64 * 1024;

/// What a frame could leave behind.
#[derive(Debug, PartialEq)]
struct Left {
    /// Live tokens, live texture tokens and table rows.
    tokens: (u64, u64, u64),
    registry_entries: usize,
    buffers_waiting: usize,
    uploads_tracked: usize,
    views_in_heap: usize,
}

#[test]
fn a_thousand_frames_with_views_at_ever_new_addresses_leave_nothing_behind() {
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
    let visible = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    let staging = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, SLOTS, 0);
    let heap = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, SLOTS, visible);
    let ring = host
        .create_buffer(&BufferDesc::new(RING, BufferUsage::CONSTANT))
        .unwrap();
    let ring_address = host.buffer_address(ring).unwrap();
    dev.state.buffer_addrs.insert(ring_address, RING, ring);
    let queue = crate::queue::new_command_queue_for_origin_with_descriptors(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&dev.state.upload_tracker),
        Arc::clone(&dev.state.descriptors),
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Xbox,
    );

    let committed = |heap_type, flags, state| {
        let properties = D3D12_HEAP_PROPERTIES::new(heap_type);
        let shape = D3D12_RESOURCE_DESC::buffer(TRANSIENT, flags);
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: live device, well-formed descriptions and out pointer.
        let hr = unsafe {
            crate::device::resources::dev_create_committed_resource(
                dev.as_void_ptr(),
                &properties,
                D3D12_HEAP_FLAG_NONE,
                &shape,
                state,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut raw,
            )
        };
        assert_eq!(hr, S_OK);
        // SAFETY: the call above returned one reference.
        unsafe { ComPtr::from_raw_owned(raw.cast::<ID3D12Resource>()) }
    };
    // A buffer that stays, for views of a resource.
    let lasting = committed(
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let slot_at = |base: usize, slot: u32| base + slot as usize * DESCRIPTOR_HANDLE_INCREMENT;

    let mut at = 0_u64;
    let mut frame = |number: u64| {
        // A buffer the title makes for this frame alone, written and given back.
        let resource = committed(
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let raw = resource.as_void_ptr();
        let mut mapped: *mut c_void = std::ptr::null_mut();
        // SAFETY: a live upload buffer and its own vtable.
        unsafe {
            let map = (*resource.vtbl).map;
            assert_eq!(map(raw, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::write_bytes(mapped.cast::<u8>(), number as u8, TRANSIENT as usize);
            ((*resource.vtbl).unmap)(raw, 0, std::ptr::null());
        }
        for view in 0..VIEWS {
            // Sizes change with the frame, so no address and size comes twice.
            let size = 256 + 16 * (number % 61) as u32;
            at = (at + 0x1100) % (RING - 0x2000);
            let slot = slot_at(staging.state.entry.cpu_base(), view);
            write_test_cbv(&dev, ring_address + at, size, slot);
        }
        let slot = slot_at(staging.state.entry.cpu_base(), VIEWS);
        write_test_cbv(&dev, resource.state.inner.gpu_address, 256, slot);
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: D3D12_SRV_DIMENSION_BUFFER,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: number % 1000,
            num_elements_or_mips: 8,
            structure_byte_stride: 16,
        };
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: D3D12_UAV_DIMENSION_BUFFER,
            first_element_or_mip: number % 999,
            num_elements_or_plane: 8,
            structure_byte_stride: 16,
        };
        // SAFETY: live device and resource, and slots inside the staging heap.
        unsafe {
            crate::device::descriptors::dev_create_shader_resource_view(
                dev.as_void_ptr(),
                lasting.as_void_ptr(),
                &srv,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: slot_at(staging.state.entry.cpu_base(), VIEWS + 1),
                },
            );
            dev_create_unordered_access_view(
                dev.as_void_ptr(),
                lasting.as_void_ptr(),
                std::ptr::null_mut(),
                &uav,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: slot_at(staging.state.entry.cpu_base(), VIEWS + 2),
                },
            );
        }
        // The title copies the token bytes itself.
        // SAFETY: both heaps hold `SLOTS` slots.
        unsafe {
            std::ptr::copy_nonoverlapping(
                staging.state.entry.cpu_base() as *const u8,
                heap.state.entry.cpu_base() as *mut u8,
                SLOTS as usize * DESCRIPTOR_HANDLE_INCREMENT,
            );
        }
        let list = crate::cmdlist::new_xbox_command_list(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            Arc::clone(&dev.state.dual_depth_uav_textures),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .unwrap();
        // Simulate a bindless list so submission performs the full shader-visible heap sync.
        list.state.set_uses_directly_indexed_heap_for_test(true);
        // SAFETY: the list, queue and heap are live; an Xbox list has its own slot layout.
        unsafe {
            let vtbl = &*(list.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl
                as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
            let heaps = [heap.as_void_ptr()];
            (vtbl.set_descriptor_heaps)(list.as_void_ptr(), 1, heaps.as_ptr());
            assert_eq!(((*list.vtbl).close)(list.as_void_ptr()), S_OK);
            let lists = [list.as_void_ptr()];
            ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
        }
        // What the table sync gave the visible heap is what creation gave the staging heap,
        // once the buffers behind the views are looked up.
        let entry = &heap.state.entry;
        crate::heap::fill_slabs(
            entry.buffer_view_meta.write().unwrap().values_mut(),
            &*dev.state.host,
            &dev.state.buffer_addrs,
        );
        for slot in 0..SLOTS {
            let made = staging.state.entry.get_buffer_view_meta(slot);
            assert!(made.is_some(), "slot {slot}");
            assert_eq!(
                heap.state.entry.get_buffer_view_meta(slot),
                made,
                "slot {slot}"
            );
        }
        let gone = Arc::downgrade(&resource.state.inner);
        let ResourceHandle::Buffer(buffer) = resource.state.inner.handle else {
            panic!("a buffer");
        };
        drop(list);
        drop(resource);
        dev.state
            .deferred_buffer_reaper
            .reap_completed(&*dev.state.host);
        // Nothing keeps the frame's buffer: not the object with its shadow, nor the host's.
        assert!(gone.upgrade().is_none(), "frame {number}");
        assert!(host.buffer_desc(buffer).is_err(), "frame {number}");
    };
    let left = || Left {
        tokens: dev.state.descriptors.token_counts(),
        registry_entries: dev
            .state
            .buffer_addrs
            .snapshot_raw_state()
            .telemetry
            .live_entry_count,
        buffers_waiting: dev.state.deferred_buffer_reaper.pending_count(),
        uploads_tracked: dev.state.upload_tracker.tracked_upload_count(),
        views_in_heap: heap.state.entry.buffer_view_meta.read().unwrap().len(),
    };

    for number in 0..100 {
        frame(number);
    }
    let warm = left();
    for number in 100..1100 {
        frame(number);
    }
    assert_eq!(left(), warm);
    assert_eq!(warm.tokens, (0, 0, 0), "buffer views need no table row");
    assert_eq!(dev.state.descriptors.token_buffer_rows(), 0);
}

#[test]
fn a_view_copied_with_copy_descriptors_takes_no_row_and_keeps_its_view() {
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
    let staging = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, 0);
    let visible = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    let heap = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, visible);
    let buffer = host
        .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
        .unwrap();
    let address = host.buffer_address(buffer).unwrap();
    dev.state.buffer_addrs.insert(address, 512, buffer);
    write_test_cbv(&dev, address + 256, 256, staging.state.entry.cpu_base());

    let second = DESCRIPTOR_HANDLE_INCREMENT;
    // SAFETY: the device and both heaps live for the test, and each range is one slot.
    unsafe {
        dev_copy_descriptors_simple(
            dev.as_void_ptr(),
            1,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: heap.state.entry.cpu_base() + second,
            },
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: staging.state.entry.cpu_base(),
            },
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }

    let words = |slot: usize| {
        // SAFETY: a slot of a heap that lives for the test is four words.
        unsafe { *(slot as *const [u64; 4]) }
    };
    let made = words(staging.state.entry.cpu_base());
    assert!(crate::heap::is_token_word(made[0]));
    assert_eq!(words(heap.state.entry.cpu_base() + second), made);
    assert_eq!(
        heap.state.entry.get_buffer_view_meta(1),
        staging.state.entry.get_buffer_view_meta(0)
    );
    assert_eq!(dev.state.descriptors.token_counts(), (0, 0, 0));
    assert_eq!(dev.state.descriptors.token_buffer_rows(), 0);
}
