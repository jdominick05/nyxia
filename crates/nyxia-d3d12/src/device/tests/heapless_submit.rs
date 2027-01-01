//! A submission whose lists set no descriptor heap is not synced, and the guest's plain stores
//! made meanwhile reach the host with the next submission that sets one.

use super::*;

#[test]
fn a_slot_overwritten_before_a_list_that_sets_a_heap_reaches_the_host() {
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
    let heap = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, visible);
    let samplers = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 4, visible);
    let host_heap = heap.state.entry.host_heap_id().unwrap();

    let buffer = host
        .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
        .unwrap();
    let address = host.buffer_address(buffer).unwrap();
    dev.state.buffer_addrs.insert(address, 512, buffer);
    for (index, size) in [256u32, 128].into_iter().enumerate() {
        let slot = staging.state.entry.cpu_base() + index * DESCRIPTOR_HANDLE_INCREMENT;
        write_test_cbv(&dev, address, size, slot);
    }
    // The guest stores a token into the shader-visible heap with no call the runtime sees.
    let store = |token: usize| unsafe {
        std::ptr::copy_nonoverlapping(
            (staging.state.entry.cpu_base() + token * DESCRIPTOR_HANDLE_INCREMENT) as *const u8,
            heap.state.entry.cpu_base() as *mut u8,
            DESCRIPTOR_HANDLE_INCREMENT,
        );
    };

    let queue = crate::queue::new_command_queue_for_origin_with_descriptors(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&dev.state.upload_tracker),
        Arc::clone(&dev.state.descriptors),
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Xbox,
    );
    let execute = |heaps: &[*mut c_void], directly_indexed: bool| {
        let list = crate::cmdlist::new_xbox_command_list(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            Arc::clone(&dev.state.dual_depth_uav_textures),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .unwrap();
        if directly_indexed {
            list.state.set_uses_directly_indexed_heap_for_test(true);
        }
        // SAFETY: the list and queue are live, and `heaps` holds live heap objects.
        unsafe {
            if !heaps.is_empty() {
                let count = heaps.len() as u32;
                // An Xbox list has its own slot layout.
                let vtbl = &*(list.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl
                    as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
                (vtbl.set_descriptor_heaps)(list.as_void_ptr(), count, heaps.as_ptr());
            }
            assert_eq!(((*list.vtbl).close)(list.as_void_ptr()), S_OK);
            let lists = [list.as_void_ptr()];
            ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
        }
    };
    let written = |size| Descriptor::Buffer(BufferView::structured(address, size, 16));

    store(0);
    execute(&[], false);
    assert_eq!(host.write_count(host_heap, 0), 0);
    store(1);
    execute(&[], false);
    assert_eq!(host.write_count(host_heap, 0), 0);
    // Bare `SetDescriptorHeaps` with no bound tables and no directly-indexed draw/dispatch skips
    // full heap scans as well.
    execute(&[samplers.as_void_ptr()], false);
    assert_eq!(host.write_count(host_heap, 0), 0);
    execute(&[heap.as_void_ptr()], false);
    assert_eq!(host.write_count(host_heap, 0), 0);
    // Once a directly-indexed submission runs, the overwritten slot reaches the host.
    execute(&[samplers.as_void_ptr()], true);
    assert_eq!(host.last_write(host_heap, 0), Some(written(128)));
    assert_eq!(host.write_count(host_heap, 0), 1);
    store(0);
    execute(&[heap.as_void_ptr()], true);
    assert_eq!(host.last_write(host_heap, 0), Some(written(256)));
    host.destroy_buffer(buffer);
}
