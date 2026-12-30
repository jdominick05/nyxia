//! Levels of a plain texture whose content arrives in parts.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;

use super::super::resources::resolve_or_create_xbox_texture;
use super::*;
use crate::com::IID_ID3D12RESOURCE;
use crate::exports::{GuestVirtualAllocation, VirtualAllocationQueryCallback};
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
    let resource = unsafe { ID3D12Resource::from_raw(out) }.expect("resource");
    let backing = Arc::clone(
        resource
            .state
            .inner
            .xbox_texture_backing
            .as_ref()
            .expect("backed"),
    );
    Placed { dev, mock, backing }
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
