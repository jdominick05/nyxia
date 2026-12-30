//! Levels of a plain texture whose content arrives in parts.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use gantry_host_api::HostGpu;
use gantry_host_api::descriptor::BufferView;
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{TextureAspect, TextureViewDesc, TextureViewDimension};

use super::super::descriptors::write_shader_descriptor;
use super::super::resources::{IDLE_AGE, resolve_or_create_xbox_texture};
use super::*;
use crate::com::{IID_ID3D12RESOURCE, S_OK};
use crate::exports::{GuestVirtualAllocation, VirtualAllocationQueryCallback};
use crate::heap::new_test_heap_entry;
use crate::resource::{
    ID3D12Resource, XboxTextureGuestBacking, XboxTextureLayout, compute_xbox_texture_layout,
};
use crate::types::{D3D12_BARRIER_LAYOUT_COMMON, DXGI_FORMAT_R8G8B8A8_UNORM};

const EDGE: u32 = 512;

fn streamed_desc() -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: u64::from(EDGE),
        height: EDGE,
        depth_or_array_size: 1,
        mip_levels: 10,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: 0x109,
        flags: D3D12_RESOURCE_FLAG_NONE,
    }
}

/// Guest memory of which only the first `committed` bytes are there.
struct Guest {
    bytes: Vec<u8>,
    committed: Arc<AtomicUsize>,
    query: VirtualAllocationQueryCallback,
}

impl Guest {
    fn new(len: usize, committed: usize) -> Self {
        let bytes = vec![1u8; len];
        let base = bytes.as_ptr() as usize;
        let committed = Arc::new(AtomicUsize::new(committed));
        let there = Arc::clone(&committed);
        let query: VirtualAllocationQueryCallback = Arc::new(move |addr| {
            let edge = base + there.load(Ordering::SeqCst);
            (addr >= base && addr < base + len).then(|| {
                let (region_base, region_end) = if addr < edge {
                    (base, edge)
                } else {
                    (edge, base + len)
                };
                GuestVirtualAllocation {
                    allocation_base: base,
                    allocation_size: len,
                    region_base,
                    region_size: region_end - region_base,
                    committed: addr < edge,
                    protection: 0x04, // PAGE_READWRITE
                    is_physical: false,
                }
            })
        });
        Self {
            bytes,
            committed,
            query,
        }
    }
}

/// A device of an Xbox title over `host`, with `guest` as its memory.
fn device(host: Arc<dyn HostGpu>, guest: &Guest) -> ComPtr<ID3D12Device> {
    create_device_with_callbacks_and_origin(
        host,
        None,
        Some(Arc::clone(&guest.query)),
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    )
}

struct Placed {
    // Before the device, which it is released ahead of.
    _resource: ComPtr<ID3D12Resource>,
    dev: ComPtr<ID3D12Device>,
    mock: Arc<MockHost>,
    backing: Arc<XboxTextureGuestBacking>,
}

fn layout() -> XboxTextureLayout {
    compute_xbox_texture_layout(&streamed_desc()).expect("tiled layout")
}

/// A plain placed texture over `guest`.
fn place(guest: &Guest) -> Placed {
    let mock = Arc::new(MockHost::new());
    let dev = device(Arc::clone(&mock) as Arc<dyn HostGpu>, guest);
    let desc = streamed_desc();
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        dev_xbox_create_placed_resource_x(
            dev.as_void_ptr(),
            guest.bytes.as_ptr() as usize,
            std::ptr::from_ref(&desc) as usize,
            D3D12_BARRIER_LAYOUT_COMMON as usize,
            0,
            &IID_ID3D12RESOURCE as *const GUID as usize,
            &mut out as *mut *mut c_void as usize,
            0,
            0,
            0,
            0,
        )
    };
    assert_eq!(hr, S_OK);
    let resource = unsafe { ComPtr::from_raw_owned(out.cast::<ID3D12Resource>()) };
    let backing = Arc::clone(
        resource
            .state
            .inner
            .xbox_texture_backing
            .as_ref()
            .expect("backed"),
    );
    Placed {
        _resource: resource,
        dev,
        mock,
        backing,
    }
}

impl Placed {
    /// A submission of the title. Returns how many the host saw for it.
    fn submit(&self) -> u64 {
        let before = self.mock.submissions();
        self.dev.state.upload_tracker.flush_all_mapped().unwrap();
        self.mock.submissions() - before
    }

    fn waiting(&self) -> Vec<usize> {
        self.backing.pending_subresources()
    }

    fn holds(&self, level: usize, guest: &Guest) -> bool {
        self.backing.host_holds_level(level, &guest.bytes)
    }
}

/// The second half of level 1.
fn half_of_level_1() -> std::ops::Range<usize> {
    let level = &layout().subresources[1];
    level.offset + level.size / 2..level.offset + level.size
}

#[test]
fn a_level_sent_in_part_waits_for_the_rest() {
    let edge = layout().subresources[1].offset + 1000;
    let guest = Guest::new(layout().total_size, edge);
    let placed = place(&guest);
    placed.submit();
    assert_eq!(placed.waiting(), vec![0, 1]);
    assert_eq!(placed.submit(), 0, "what was sent is not sent again");

    guest.committed.store(layout().total_size, Ordering::SeqCst);
    assert!(placed.submit() > 0);
    assert_eq!(placed.waiting(), Vec::<usize>::new());
    assert!(placed.holds(0, &guest) && placed.holds(1, &guest));
}

#[test]
fn the_waiting_levels_are_asked_only_whether_more_is_there() {
    let level_1 = layout().subresources[1].offset;
    let mut guest = Guest::new(layout().total_size, level_1 + 1000);
    let placed = place(&guest);
    placed.submit();
    assert_eq!(placed.waiting(), vec![0, 1]);
    let host = Arc::clone(&placed.dev.state.host);
    guest.bytes[level_1] = 9;
    assert_eq!(
        placed.backing.upload_pending_subresources(&host).unwrap(),
        0
    );
    let prepared = placed.backing.prepare_pending_upload(&host, false, None);
    assert!(prepared.unwrap().is_none());
    assert!(placed.submit() > 0, "a turn finds the change");
    assert_eq!(placed.submit(), 0);
}

#[test]
fn a_tail_sent_again_counts_although_its_first_level_was_never_sent() {
    // It reads a counter of the whole process.
    if ran_alone(concat!(
        module_path!(),
        "::a_tail_sent_again_counts_although_its_first_level_was_never_sent"
    )) {
        return;
    }
    let mut guest = Guest::new(layout().total_size, layout().total_size);
    // The tail is the first 64 KiB, its largest level in the upper half of it.
    guest.bytes[32 << 10..64 << 10].fill(0);
    let placed = place(&guest);
    placed.submit();
    assert_eq!(placed.waiting(), vec![3]);
    let again = crate::resource::snapshot_arriving_levels().sent_again;
    guest.bytes[..64 << 10].fill(7);
    assert!(placed.submit() > 0);
    assert!(crate::resource::snapshot_arriving_levels().sent_again > again);
}

#[test]
fn bytes_written_without_notice_into_a_level_already_sent_follow() {
    let mut guest = Guest::new(layout().total_size, layout().total_size);
    // All committed, and the second half of level 1 not yet written.
    guest.bytes[half_of_level_1()].fill(0);
    let placed = place(&guest);
    placed.submit();
    assert_eq!(placed.waiting(), Vec::<usize>::new());
    assert!(placed.holds(1, &guest));
    assert_eq!(placed.submit(), 0);

    guest.bytes[half_of_level_1()].fill(7);
    assert!(placed.submit() > 0);
    assert!(placed.holds(1, &guest));
    assert_eq!(placed.submit(), 0);
}

#[test]
fn a_level_given_back_keeps_its_content_until_it_is_committed_again() {
    let mut guest = Guest::new(layout().total_size, layout().total_size);
    let placed = place(&guest);
    placed.submit();
    assert!(placed.holds(1, &guest));

    let level_1 = layout().subresources[1].offset;
    guest.committed.store(level_1, Ordering::SeqCst);
    assert_eq!(placed.submit(), 0, "no zeros go over what was sent");

    guest.bytes[half_of_level_1()].fill(7);
    guest.committed.store(layout().total_size, Ordering::SeqCst);
    assert!(placed.submit() > 0);
    assert!(placed.holds(1, &guest));
}

#[test]
fn a_level_partly_given_back_is_left_alone_while_another_is_sent() {
    let mut guest = Guest::new(layout().total_size, layout().total_size);
    let placed = place(&guest);
    placed.submit();

    let level_1 = layout().subresources[1].offset;
    guest.committed.store(level_1 + 1000, Ordering::SeqCst);
    guest.bytes[layout().subresources[2].offset] = 9;
    assert!(placed.submit() > 0);
    assert!(placed.holds(2, &guest));

    guest.committed.store(layout().total_size, Ordering::SeqCst);
    assert_eq!(placed.submit(), 0, "level 1 was never sent in part");
    assert!(placed.holds(1, &guest));
}

#[test]
fn a_send_brings_a_texture_to_the_front_again() {
    let mut guest = Guest::new(layout().total_size, 0);
    let placed = place(&guest);
    let tracker = &placed.dev.state.upload_tracker;
    placed.submit();
    tracker.expire_turns();
    assert_eq!(tracker.turn_queues(), (0, 1));

    // The pages arrive with the second half of level 1 still to be written.
    guest.bytes[half_of_level_1()].fill(0);
    guest.committed.store(layout().total_size, Ordering::SeqCst);
    placed.submit();
    assert_eq!(placed.submit(), 0);
    assert_eq!(tracker.turn_queues(), (1, 0), "the send moved it up");

    guest.bytes[half_of_level_1()].fill(7);
    assert!(placed.submit() > 0);
    assert!(placed.holds(1, &guest));
}

#[test]
fn a_level_given_back_while_it_waits_is_taken_up_again() {
    let level_1 = layout().subresources[1].offset;
    let guest = Guest::new(layout().total_size, level_1 + 1000);
    let placed = place(&guest);
    placed.submit();

    guest.committed.store(level_1, Ordering::SeqCst);
    assert_eq!(placed.submit(), 0);
    assert_eq!(placed.waiting(), vec![0, 1]);

    guest.committed.store(layout().total_size, Ordering::SeqCst);
    assert!(placed.submit() > 0);
    assert_eq!(placed.waiting(), Vec::<usize>::new());
    assert!(placed.holds(1, &guest));
}

#[test]
fn an_inline_texture_follows_both_ways() {
    let level_1 = layout().subresources[1].offset;
    let mut guest = Guest::new(layout().total_size, level_1 + 1000);
    let mock = Arc::new(MockHost::new());
    let dev = device(Arc::clone(&mock) as Arc<dyn HostGpu>, &guest);
    resolve_or_create_xbox_texture(
        &dev.state,
        &streamed_desc(),
        guest.bytes.as_ptr() as u64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("create inline");
    let backing = dev.state.xbox_inline_textures.only_backing();
    let submit = || dev.state.upload_tracker.flush_all_mapped().unwrap();
    submit();
    assert_eq!(backing.pending_subresources(), vec![0, 1]);

    guest.bytes[half_of_level_1()].fill(0);
    guest.committed.store(layout().total_size, Ordering::SeqCst);
    submit();
    assert_eq!(backing.pending_subresources(), Vec::<usize>::new());
    assert!(backing.host_holds_level(1, &guest.bytes));

    guest.bytes[half_of_level_1()].fill(7);
    submit();
    assert!(backing.host_holds_level(1, &guest.bytes));
}

/// Two passes of the idle sweep, too close together to evict anything.
fn sweep_twice(dev: &ComPtr<ID3D12Device>, host: &Arc<dyn HostGpu>) {
    let start = Instant::now();
    for seconds in [0, 5] {
        dev.state.xbox_inline_textures.evict_idle_pass(
            &**host,
            &dev.state.upload_tracker,
            start + Duration::from_secs(seconds),
            IDLE_AGE,
        );
    }
}

#[test]
fn an_inline_texture_no_descriptor_refers_to_is_left_alone_until_it_is_looked_up() {
    let level_1 = layout().subresources[1].offset;
    let guest = Guest::new(layout().total_size, level_1 + 1000);
    let mock = Arc::new(MockHost::new());
    let host = Arc::clone(&mock) as Arc<dyn HostGpu>;
    let dev = device(Arc::clone(&host), &guest);
    let resolve = || {
        resolve_or_create_xbox_texture(
            &dev.state,
            &streamed_desc(),
            guest.bytes.as_ptr() as u64,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        )
        .expect("inline texture")
    };
    resolve();
    let backing = dev.state.xbox_inline_textures.only_backing();
    let submit = || {
        let before = mock.submissions();
        dev.state.upload_tracker.flush_all_mapped().unwrap();
        mock.submissions() - before
    };
    submit();
    assert_eq!(backing.pending_subresources(), vec![0, 1]);
    assert_eq!(dev.state.upload_tracker.turn_queues(), (1, 0));

    sweep_twice(&dev, &host);
    assert!(!backing.is_referred());
    assert_eq!(dev.state.upload_tracker.turn_queues(), (0, 0));
    guest.committed.store(layout().total_size, Ordering::SeqCst);
    assert_eq!(
        submit(),
        0,
        "neither its turn nor the waiting list sends it"
    );
    assert_eq!(backing.pending_subresources(), vec![0, 1]);
    // Passed over, it ages onto the cold list, out of the way of those that are referred to.
    for _ in 0..8 {
        submit();
    }
    assert!(backing.clean_submit_streak() >= crate::resource::LINEAR_COLD_STREAK_THRESHOLD);

    resolve();
    assert!(backing.is_referred());
    assert_eq!(backing.clean_submit_streak(), 0);
    assert!(submit() > 0);
    assert!(backing.host_holds_level(0, &guest.bytes));
    assert!(backing.host_holds_level(1, &guest.bytes));
    assert_eq!(dev.state.upload_tracker.turn_queues(), (1, 0));
}

#[test]
fn a_slot_that_holds_its_view_again_brings_a_texture_back() {
    // It reads a counter of the whole process.
    if ran_alone(concat!(
        module_path!(),
        "::a_slot_that_holds_its_view_again_brings_a_texture_back"
    )) {
        return;
    }
    let guest = Guest::new(layout().total_size, layout().total_size);
    let mock = Arc::new(MockHost::new());
    let host = Arc::clone(&mock) as Arc<dyn HostGpu>;
    let dev = device(Arc::clone(&host), &guest);
    let heap = new_test_heap_entry(&host, 4);
    let _ = dev.state.descriptors.insert(Arc::clone(&heap)).unwrap();
    let (entry, _, _) = resolve_or_create_xbox_texture(
        &dev.state,
        &streamed_desc(),
        guest.bytes.as_ptr() as u64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    )
    .expect("inline texture");
    let view = host
        .create_texture_view(&TextureViewDesc {
            texture: entry.texture_id,
            dimension: TextureViewDimension::D2,
            format: gantry_host_api::resource::Format::R8G8B8A8Unorm,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .unwrap();
    dev.state
        .xbox_inline_textures
        .register_view(entry.texture_id, view);
    let backing = dev.state.xbox_inline_textures.only_backing();
    dev.state.upload_tracker.flush_all_mapped().unwrap();
    let watched = || dev.state.upload_tracker.turn_queues() == (1, 0);
    let write = |descriptor| {
        assert!(write_shader_descriptor(&dev.state, &heap, 0, descriptor));
    };

    sweep_twice(&dev, &host);
    assert!(!backing.is_referred() && !watched());

    // Written back without any lookup, as a copy of the descriptor would be.
    let found = crate::resource::snapshot_arriving_levels().found_referred;
    write(Descriptor::Texture(view));
    sweep_twice(&dev, &host);
    assert!(backing.is_referred() && watched());
    assert!(crate::resource::snapshot_arriving_levels().found_referred > found);

    write(Descriptor::Buffer(BufferView::raw(0, 0)));
    sweep_twice(&dev, &host);
    assert!(!backing.is_referred() && !watched());
}

/// A CPU heap of the title and its first slot.
fn title_heap(
    dev: &ComPtr<ID3D12Device>,
) -> (
    ComPtr<crate::heap::ID3D12DescriptorHeap>,
    D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 4,
        flags: crate::types::D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        node_mask: 0,
    };
    let mut raw: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            dev.as_void_ptr(),
            &desc,
            &crate::com::IID_ID3D12DESCRIPTOR_HEAP,
            &mut raw,
        )
    };
    assert_eq!(hr, S_OK);
    let heap = unsafe { ComPtr::from_raw_owned(raw.cast::<crate::heap::ID3D12DescriptorHeap>()) };
    let first = unsafe { ((*heap.vtbl).get_cpu_handle)(raw) };
    (heap, first)
}

impl Placed {
    /// The title's view of the texture, or a null descriptor, at `slot`.
    fn view(&self, slot: D3D12_CPU_DESCRIPTOR_HANDLE, of_the_texture: bool) {
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 0,
            num_elements_or_mips: 10,
            structure_byte_stride: 0,
        };
        let resource = if of_the_texture {
            self._resource.as_void_ptr()
        } else {
            std::ptr::null_mut()
        };
        unsafe {
            ((*self.dev.vtbl).create_shader_resource_view)(
                self.dev.as_void_ptr(),
                resource,
                &desc,
                slot,
            );
        }
    }

    fn watched(&self) -> bool {
        self.dev.state.upload_tracker.turn_queues() != (0, 0)
    }
}

#[test]
fn a_placed_texture_with_no_descriptor_left_is_left_alone_until_it_has_a_view_again() {
    let mut guest = Guest::new(layout().total_size, layout().total_size);
    let placed = place(&guest);
    let host = Arc::clone(&placed.dev.state.host);
    let (_heap, slot) = title_heap(&placed.dev);
    placed.view(slot, true);
    placed.submit();
    sweep_twice(&placed.dev, &host);
    assert!(placed.backing.is_referred() && placed.watched());

    placed.view(slot, false);
    sweep_twice(&placed.dev, &host);
    assert!(!placed.backing.is_referred() && !placed.watched());
    guest.bytes[half_of_level_1()].fill(7);
    assert_eq!(placed.submit(), 0);

    placed.view(slot, true);
    assert!(placed.backing.is_referred() && placed.watched());
    // Compared and listed by the view, not left to its turn.
    assert!(placed.backing.first_upload_queued());
    assert!(placed.submit() > 0);
    assert!(placed.holds(1, &guest));
}

impl Placed {
    /// Record a copy from the texture into a list of the title.
    fn copy_from_it(&self) {
        let dev = &self.dev;
        let mut allocator: *mut c_void = std::ptr::null_mut();
        let mut list: *mut c_void = std::ptr::null_mut();
        let created = unsafe {
            ((*dev.vtbl).create_command_allocator)(
                dev.as_void_ptr(),
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &crate::com::IID_ID3D12COMMAND_ALLOCATOR,
                &mut allocator,
            )
        };
        assert_eq!(created, S_OK);
        let created = unsafe {
            ((*dev.vtbl).create_command_list)(
                dev.as_void_ptr(),
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                allocator,
                std::ptr::null_mut(),
                &crate::com::IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut list,
            )
        };
        assert_eq!(created, S_OK);
        let allocator = unsafe {
            ComPtr::from_raw_owned(allocator.cast::<crate::allocator::ID3D12CommandAllocator>())
        };
        let list = unsafe {
            ComPtr::from_raw_owned(list.cast::<crate::cmdlist::ID3D12GraphicsCommandList>())
        };
        let texture = self._resource.as_void_ptr();
        unsafe { ((*list.vtbl).copy_resource)(list.as_void_ptr(), texture, texture) };
        drop(list);
        drop(allocator);
    }
}

#[test]
fn a_placed_texture_that_a_list_copies_from_comes_back_and_stays() {
    let guest = Guest::new(layout().total_size, layout().total_size);
    let placed = place(&guest);
    let host = Arc::clone(&placed.dev.state.host);
    let (_heap, slot) = title_heap(&placed.dev);
    placed.view(slot, true);
    placed.submit();
    placed.view(slot, false);
    sweep_twice(&placed.dev, &host);
    assert!(!placed.watched());

    placed.copy_from_it();
    sweep_twice(&placed.dev, &host);
    sweep_twice(&placed.dev, &host);
    assert!(placed.backing.is_referred() && placed.watched());
}

#[test]
fn a_placed_texture_that_never_had_a_view_stays_on_the_list() {
    let guest = Guest::new(layout().total_size, layout().total_size);
    let placed = place(&guest);
    let host = Arc::clone(&placed.dev.state.host);
    placed.submit();
    sweep_twice(&placed.dev, &host);
    sweep_twice(&placed.dev, &host);
    assert!(placed.backing.is_referred() && placed.watched());
}

#[test]
fn a_destroyed_or_mapped_texture_leaves_the_list_at_once() {
    let guest = Guest::new(layout().total_size, layout().total_size);
    let placed = place(&guest);
    let tracker = &placed.dev.state.upload_tracker;
    assert_eq!(tracker.turn_queues(), (1, 0));
    placed.backing.mark_destroyed();
    assert_eq!(tracker.turn_queues(), (0, 0));

    // A mapped one is compared by what the title writes through the mapping.
    let guest = Guest::new(layout().total_size, layout().total_size);
    let placed = place(&guest);
    let tracker = &placed.dev.state.upload_tracker;
    let resource = &placed._resource;
    let mut mapped: *mut c_void = std::ptr::null_mut();
    // SAFETY: `placed` holds the resource live, and `mapped` is a local.
    let result =
        unsafe { ((*resource.vtbl).map)(resource.as_void_ptr(), 0, std::ptr::null(), &mut mapped) };
    assert_eq!(result, S_OK);
    assert_eq!(tracker.turn_queues(), (0, 0));
}

#[test]
fn a_turn_reads_a_mip_tail_once_and_nothing_of_what_was_given_back() {
    let guest = Guest::new(layout().total_size, layout().total_size);
    let placed = place(&guest);
    placed.submit();
    let read = || placed.backing.compare_with_sent().expect("watched");
    assert_eq!(read(), (layout().total_size as u64, false));

    let level_1 = layout().subresources[1].offset;
    guest.committed.store(level_1, Ordering::SeqCst);
    assert_eq!(read(), (level_1 as u64, false));
}
