use super::*;
use crate::queue::ScratchBufferReaper;

/// The guest's memory goes on behind the first window, which ends at 16 MiB.
const BORDER: u64 = 16 * MIB;
const REACH: u64 = 4 * MIB;

#[test]
fn an_address_near_the_end_of_its_window_is_short_without_the_reach() {
    let guest = Guest::new();
    guest.dev.state.uma_importer.set_reach_for_test(0);
    guest.name(0);
    assert_eq!(guest.name(BORDER - MIB).room, MIB);
}

#[test]
fn an_address_near_the_end_of_its_window_gets_a_window_over_it() {
    let guest = Guest::new();
    guest.dev.state.uma_importer.set_reach_for_test(REACH);
    let first = guest.name(0);
    let near = guest.name(BORDER - MIB);
    assert_ne!(near.buffer, first.buffer);
    assert!(near.room >= REACH, "{near:?}");
    assert_eq!(guest.dispatch().size, near.room);
    // The same window serves every address near that end, and a lower one keeps the first.
    let nearer = guest.name(BORDER - REACH + MIB);
    assert_eq!(nearer.buffer, near.buffer);
    assert_eq!(held(&guest), 1);
    assert_eq!(guest.name(0).buffer, first.buffer);
    // Past the border the next first window is made, not another small one.
    let past = guest.name(BORDER + MIB);
    assert_ne!(past.buffer, near.buffer);
    assert!(past.room >= 8 * MIB, "{past:?}");
}

/// What keeps a window's address or buffer stays on the first windows: a further one may go for
/// pages far from what they name.
#[test]
fn a_table_view_and_a_placed_resource_over_a_further_window_get_the_first_window() {
    let guest = Guest::new();
    guest.dev.state.uma_importer.set_reach_for_test(REACH);
    let first = guest.name(0);
    let near = guest.name(BORDER - MIB);
    assert_ne!(near.buffer, first.buffer);
    let at = guest.base + BORDER - MIB;

    // The lookup of a table view, and the one for what the view records.
    let (address, left) = guest
        .dev
        .state
        .uma_importer
        .resolve_or_auto_import_host_address(at, 256)
        .expect("the view");
    assert_eq!((address, left), (first.address + BORDER - MIB, MIB));
    let listed = guest.dev.state.buffer_addrs.resolve_covering(at, 256);
    assert_eq!(listed.map(|found| found.0), Some(first.buffer));

    let resource = guest.place(BORDER - MIB, MIB / 2);
    // SAFETY: `place` returned a live resource.
    let resource = unsafe { crate::resource::ID3D12Resource::from_raw(resource) }.expect("it");
    let crate::resource::ResourceHandle::Buffer(buffer) = resource.state.inner.handle else {
        panic!("a buffer resource");
    };
    assert_eq!(buffer, first.buffer);
}

#[test]
fn a_root_address_with_less_than_the_least_span_behind_it_gets_a_further_window() {
    let guest = Guest::new();
    guest.dev.state.uma_importer.set_reach_for_test(REACH);
    let first = guest.name(0);
    let last = guest.name(BORDER - 16);
    assert_ne!(last.buffer, first.buffer);
    assert!(last.room >= REACH, "{last:?}");
}

/// Bind a root UAV at `at` bytes into the reservation and give its buffer and size, or `None`
/// if it was not bound.
fn name_uav(guest: &Guest, at: u64) -> Option<(BufferId, u64)> {
    let host: Arc<dyn HostGpu> = guest.host.clone();
    let id = host
        .create_root_signature(&RootSignatureDesc::new(&[RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        }]))
        .expect("root signature");
    let rs = new_root_signature(
        host,
        id,
        vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        Vec::new(),
    );
    let cl = guest.cl.as_void_ptr();
    // SAFETY: an Xbox command list's first field is its vtable.
    let xvt = unsafe { &**(cl as *const *const ID3D12XboxGraphicsCommandListVtbl) };
    // SAFETY: the list and the root signature are live, and parameter 0 is a UAV.
    unsafe {
        (xvt.set_compute_root_signature)(cl, rs.as_void_ptr());
        (xvt.set_compute_root_unordered_access_view)(cl, 0, guest.base + at);
    }
    let rec = guest.cl.state.recording.lock().unwrap();
    let &(_, bound, buffer, _) = rec.compute_root.descriptors.get(&0)?;
    Some((buffer?, bound))
}

/// A copy of the guest's bytes would take the GPU's writes and never give them back.
#[test]
fn a_root_uav_with_no_further_window_keeps_its_window() {
    for reach in [0, REACH] {
        let guest = Guest::new();
        let importer = &guest.dev.state.uma_importer;
        importer.set_reach_for_test(reach);
        importer.set_import_cap_for_test(1);
        let first = guest.name(0);
        assert_eq!(name_uav(&guest, BORDER - 16), Some((first.buffer, 16)));
    }
}

/// A view of another kind made a copy over the window's end first: the UAV still writes to
/// the window.
#[test]
fn a_root_uav_is_not_bound_to_the_copy_another_view_made() {
    let guest = Guest::new();
    let importer = &guest.dev.state.uma_importer;
    importer.set_reach_for_test(REACH);
    importer.set_import_cap_for_test(1);
    let first = guest.name(0);
    let copy = guest.name(BORDER - 16);
    assert_ne!(copy.buffer, first.buffer, "the other view reads a copy");
    assert_eq!(name_uav(&guest, BORDER - 16), Some((first.buffer, 16)));
    // The copy covers its whole page, also where the window still has the least span.
    assert_eq!(name_uav(&guest, BORDER - 2048), Some((first.buffer, 2048)));
}

/// The copy of a view that crosses the window's end can have more behind it than the reach
/// asks for, and then looks like a window that reaches that far.
#[test]
fn a_root_uav_is_not_bound_to_a_copy_that_holds_the_reach() {
    let guest = Guest::new();
    let importer = &guest.dev.state.uma_importer;
    importer.set_reach_for_test(REACH);
    let first = guest.name(0);
    let at = guest.base + BORDER - MIB;
    importer
        .resolve_or_auto_import_host_address(at, 2 * REACH)
        .expect("the view");
    let copy = guest.dev.state.buffer_addrs.resolve_covering(at, 2 * REACH);
    let copy = copy.expect("listed").0;
    assert_ne!(copy, first.buffer);
    assert_eq!(importer.live_imports().further(), (0, 0), "a copy");
    let (buffer, bound) = name_uav(&guest, BORDER - MIB).expect("bound");
    assert_ne!(buffer, copy);
    assert_ne!(buffer, first.buffer);
    assert!(bound >= REACH, "{bound}");
    assert_eq!(importer.live_imports().further().0, 1);
}

#[test]
fn a_window_over_another_is_let_go_with_it() {
    let guest = Guest::new();
    let importer = &guest.dev.state.uma_importer;
    importer.set_reach_for_test(REACH);
    guest.name(0);
    guest.name(BORDER - MIB);
    let at = guest.base + BORDER - MIB;
    assert!(guest.dev.state.buffer_addrs.resolve(at).is_some());
    assert_eq!(importer.evict_overlapping_slabs(&[(at, at + 1)]), 2);
    assert!(guest.dev.state.buffer_addrs.resolve(at).is_none());
}

#[test]
fn no_further_window_is_laid_over_them_once_there_are_too_many_imports() {
    let guest = Guest::new();
    let importer = &guest.dev.state.uma_importer;
    importer.set_reach_for_test(REACH);
    importer.set_import_cap_for_test(1);
    let first = guest.name(0);
    let near = guest.name(BORDER - MIB);
    assert_eq!(near.buffer, first.buffer);
    assert_eq!(near.room, MIB);
}

#[test]
fn no_further_window_is_laid_over_pages_that_are_being_unmapped() {
    let guest = Guest::new();
    let importer = &guest.dev.state.uma_importer;
    importer.set_reach_for_test(REACH);
    guest.name(0);
    // Behind the address: the window would reach into these pages.
    let going = guest.base + BORDER + MIB;
    let held_off = importer.hold_off_further(vec![(going, going + 1)]);
    assert_eq!(guest.name(BORDER - MIB).room, MIB);
    assert_eq!(importer.live_imports().further(), (0, 0));
    drop(held_off);
    assert!(guest.name(BORDER - MIB).room >= REACH);
}

fn held(guest: &Guest) -> usize {
    guest.cl.state.recording.lock().unwrap().held_windows.len()
}

/// Make the three first windows of the reservation's lower 48 MiB, and leave room for one
/// further window of twice the reach.
fn room_for_one_further_window(guest: &Guest) {
    let importer = &guest.dev.state.uma_importer;
    importer.set_reach_for_test(REACH);
    for at in [0, BORDER, 2 * BORDER] {
        guest.name(at);
    }
    let first = importer.live_imports().imported_bytes();
    assert_eq!(first, 3 * BORDER);
    importer.set_host_budget_for_test(first + 2 * REACH);
}

/// Close and reset the list through its own entry points, and set the root signature again.
fn reset(guest: &Guest) {
    let cl = guest.cl.as_void_ptr();
    // SAFETY: an Xbox command list's first field is its vtable.
    let xvt = unsafe { &**(cl as *const *const ID3D12XboxGraphicsCommandListVtbl) };
    let none = std::ptr::null_mut();
    // SAFETY: the list and the root signature are live.
    unsafe {
        assert_eq!(crate::cmdlist::cmd_close(cl), S_OK);
        assert_eq!(crate::cmdlist::cmd_reset(cl, none, none), S_OK);
        (xvt.set_compute_root_signature)(cl, guest._rs.as_void_ptr());
    }
}

/// A queue's timeline with nothing completed yet.
fn queue(guest: &Guest) -> (Arc<ScratchBufferReaper>, gantry_host_api::FenceId) {
    let host: Arc<dyn HostGpu> = guest.host.clone();
    let fence = host.create_fence(0).expect("fence");
    (Arc::new(ScratchBufferReaper::new(host, fence)), fence)
}

#[test]
fn a_further_window_that_no_list_holds_is_dropped_for_the_next_one() {
    let guest = Guest::new();
    room_for_one_further_window(&guest);
    let one = guest.name(BORDER - MIB);
    assert!(one.room >= REACH, "{one:?}");

    // The list holds the first one: it stays, and the view stays short.
    assert_eq!(guest.name(2 * BORDER - MIB).room, MIB);
    assert!(guest.host.buffer_desc(one.buffer).is_ok());

    reset(&guest);
    let two = guest.name(2 * BORDER - MIB);
    assert!(two.room >= REACH, "{two:?}");
    assert!(guest.host.buffer_desc(one.buffer).is_err(), "dropped");
    assert_eq!(
        guest.dev.state.uma_importer.live_imports().further(),
        (1, 2 * REACH)
    );
    assert_eq!(guest.pins.load(std::sync::atomic::Ordering::SeqCst), 4);
}

/// A list that was reset may still be running, and may have been submitted more than once.
#[test]
fn a_further_window_waits_for_every_submission_that_named_it() {
    let guest = Guest::new();
    room_for_one_further_window(&guest);
    let (reaper, fence) = queue(&guest);
    let one = guest.name(BORDER - MIB);
    guest.cl.state.note_windows_submitted(&reaper, 1);
    guest.cl.state.note_windows_submitted(&reaper, 2);
    reset(&guest);
    for done in [0, 1] {
        guest.host.inner.signal_fence(fence, done).expect("signal");
        assert_eq!(guest.name(2 * BORDER - MIB).room, MIB);
        assert!(guest.host.buffer_desc(one.buffer).is_ok());
    }
    guest.host.inner.signal_fence(fence, 2).expect("signal");
    assert!(guest.name(2 * BORDER - MIB).room >= REACH);
    assert!(guest.host.buffer_desc(one.buffer).is_err());
}

/// An older list that is open, or closed and never submitted, holds up only what it bound.
#[test]
fn an_older_open_list_does_not_hold_up_a_window_it_never_bound() {
    let guest = Guest::new();
    room_for_one_further_window(&guest);
    let timeline = Arc::clone(&guest.dev.state.device_timeline);
    let older = timeline.pin_recording_epoch();
    let one = guest.name(BORDER - MIB);
    reset(&guest);
    assert!(guest.name(2 * BORDER - MIB).room >= REACH);
    assert!(guest.host.buffer_desc(one.buffer).is_err());
    timeline.release_recording_epoch(older);
}

/// The submission itself tells the windows its ticket.
#[test]
fn execute_command_lists_notes_the_windows_of_the_list() {
    let guest = Guest::new();
    guest.dev.state.uma_importer.set_reach_for_test(REACH);
    guest.name(0);
    guest.name(BORDER - MIB);
    let device = guest.dev.as_void_ptr();
    // SAFETY: a device's first field is its vtable.
    let dvt = unsafe { &**(device as *const *const crate::device::ID3D12DeviceVtbl) };
    let desc = crate::types::D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        ..Default::default()
    };
    let iid = crate::com::IID_ID3D12COMMAND_QUEUE;
    let mut queue = std::ptr::null_mut();
    let cl = guest.cl.as_void_ptr();
    // SAFETY: the device and the list are live, and the queue is the one just made.
    unsafe {
        assert_eq!(
            (dvt.create_command_queue)(device, &desc, &iid, &mut queue),
            S_OK
        );
        assert_eq!(crate::cmdlist::cmd_close(cl), S_OK);
        let qvt = &**(queue as *const *const crate::queue::ID3D12CommandQueueVtbl);
        let lists = [cl];
        (qvt.execute_command_lists)(queue, 1, lists.as_ptr());
    }
    let rec = guest.cl.state.recording.lock().unwrap();
    assert_eq!(rec.held_windows.len(), 1);
    assert!(rec.held_windows[0].was_submitted());
    drop(rec);
    // SAFETY: the queue is live and no longer used.
    unsafe {
        let unknown = &**(queue as *const *const crate::com::IUnknownVtbl);
        (unknown.release)(queue);
    }
}

/// A window that a view needs now is made past the budget, and unheld further ones give way.
#[test]
fn a_first_window_takes_the_room_of_a_further_one_that_no_list_holds() {
    let guest = Guest::new();
    room_for_one_further_window(&guest);
    let one = guest.name(BORDER - MIB);
    reset(&guest);
    assert!(guest.name(3 * BORDER).room >= REACH);
    assert!(guest.host.buffer_desc(one.buffer).is_err(), "gave way");
}

#[test]
fn no_further_window_is_dropped_when_that_would_not_make_room() {
    let guest = Guest::new();
    room_for_one_further_window(&guest);
    let one = guest.name(BORDER - MIB);
    reset(&guest);
    let first = 3 * BORDER;
    guest
        .dev
        .state
        .uma_importer
        .set_host_budget_for_test(first + REACH);
    assert_eq!(guest.name(2 * BORDER - MIB).room, MIB);
    assert!(guest.host.buffer_desc(one.buffer).is_ok(), "kept");
}

/// Of those that may go, the one submitted longest ago goes, however long ago it was made.
#[test]
fn the_further_window_submitted_longest_ago_is_dropped_first() {
    let guest = Guest::new();
    room_for_one_further_window(&guest);
    let importer = &guest.dev.state.uma_importer;
    importer.set_host_budget_for_test(3 * BORDER + 4 * REACH);
    let (reaper, fence) = queue(&guest);
    let mut ticket = 0;
    let mut submit = |at| {
        let bound = guest.name(at);
        ticket += 1;
        guest.cl.state.note_windows_submitted(&reaper, ticket);
        guest
            .host
            .inner
            .signal_fence(fence, ticket)
            .expect("signal");
        reset(&guest);
        bound
    };
    let older = submit(BORDER - MIB);
    let newer = submit(2 * BORDER - MIB);
    // The one made first is submitted again, and is now the newer use.
    assert_eq!(submit(BORDER - MIB).buffer, older.buffer);
    assert!(guest.name(3 * BORDER - MIB).room >= REACH);
    assert!(guest.host.buffer_desc(newer.buffer).is_err(), "dropped");
    assert!(guest.host.buffer_desc(older.buffer).is_ok(), "kept");
}

/// The guest moves pages that two windows hold: its memory call finds both, both are destroyed
/// and no pin is left.
#[test]
fn a_memory_call_of_the_guest_lets_go_of_both_windows_and_their_pins() {
    let guest = Guest::new();
    let importer = &guest.dev.state.uma_importer;
    importer.set_reach_for_test(REACH);
    let at = guest.base + BORDER - MIB;
    guest.name(0);
    assert!(guest.name(BORDER - MIB).room >= REACH);
    assert_eq!(guest.pins.load(std::sync::atomic::Ordering::SeqCst), 2);
    reset(&guest);
    assert_eq!(importer.evict_overlapping_slabs(&[(at, at + 1)]), 2);
    assert_eq!(guest.pins.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert_eq!(importer.live_imports().further(), (0, 0));
    assert!(guest.dev.state.buffer_addrs.resolve(at).is_none());
}

/// One of the two is let go while a list that names both is not yet done: that one and its pin
/// stay until then, and the other goes on serving.
#[test]
fn a_window_let_go_under_a_list_stays_until_the_list_is_done() {
    let guest = Guest::new();
    let importer = &guest.dev.state.uma_importer;
    importer.set_reach_for_test(REACH);
    let first = guest.name(0);
    let near = guest.name(BORDER - MIB);
    assert_ne!(near.buffer, first.buffer);
    // The harness's list is made without the device's timeline, so the list that has recorded
    // and is not submitted is stood in for here.
    let timeline = &guest.dev.state.device_timeline;
    let list = timeline.pin_recording_epoch();
    // Behind the first window's end: only the further one holds it.
    let only_the_second = guest.base + BORDER + MIB;
    assert_eq!(
        importer.evict_overlapping_slabs(&[(only_the_second, only_the_second + 1)]),
        1
    );
    assert!(
        guest.host.buffer_desc(near.buffer).is_ok(),
        "the list names it"
    );
    assert_eq!(guest.pins.load(std::sync::atomic::Ordering::SeqCst), 2);
    assert_eq!(guest.name(0).buffer, first.buffer);
    timeline.release_recording_epoch(list);
}

/// An address far from the reservation, for the destinations of page mappings.
const DEST: u64 = REGION + 64 * MIB;
const PAGE: u64 = ALIGN as u64;

/// What follows in the backing pool is other memory than what is mapped behind the address.
#[test]
fn no_window_carries_a_view_past_the_end_of_its_page_mapping() {
    let guest = Guest::new();
    guest.dev.state.uma_importer.set_reach_for_test(REACH);
    let first = guest.name(0);
    guest.map(DEST, BORDER - PAGE, PAGE);
    let short = guest.name(DEST);
    assert_eq!((short.buffer, short.bound), (first.buffer, PAGE));
    assert_eq!(held(&guest), 0);
    // A mapping that goes on past the window's end gets a window, as far as the mapping goes.
    guest.map(DEST + BORDER, BORDER - PAGE, MIB);
    let longer = guest.name(DEST + BORDER);
    assert_ne!(longer.buffer, first.buffer);
    assert_eq!(longer.bound, MIB);
}

#[test]
fn a_uav_across_the_end_of_a_page_mapping_is_not_given_the_window() {
    let guest = Guest::new();
    guest.dev.state.uma_importer.set_reach_for_test(REACH);
    guest.name(0);
    guest.map(DEST, BORDER - PAGE, PAGE);
    // It is left to the importer's copy, which this guest's memory query cannot fill: neither
    // the window nor a further one is bound.
    assert_eq!(name_uav(&guest, DEST + PAGE - 128), None);
}

#[test]
fn the_shadow_arena_mode_is_given_first_windows_only() {
    let guest = Guest::new();
    guest.dev.state.uma_importer.set_reach_for_test(REACH);
    guest
        .cl
        .state
        .rt_control
        .set_diag_psb_uma_mode(crate::rt_control::DiagPsbUmaMode::ShadowArena);
    let first = guest.name(0);
    assert_eq!(guest.name(BORDER - MIB).buffer, first.buffer);
    assert_eq!(held(&guest), 0);
}

#[test]
fn a_first_window_past_the_number_of_imports_takes_a_further_one_away() {
    let guest = Guest::new();
    room_for_one_further_window(&guest);
    let one = guest.name(BORDER - MIB);
    reset(&guest);
    let importer = &guest.dev.state.uma_importer;
    importer.set_host_budget_for_test(u64::MAX);
    // Three first windows and the further one.
    importer.set_import_cap_for_test(4);
    guest.name(3 * BORDER);
    assert!(guest.host.buffer_desc(one.buffer).is_err(), "gave way");
}

#[test]
fn a_first_window_takes_from_the_further_ones_where_no_budget_is_known() {
    let guest = Guest::new();
    room_for_one_further_window(&guest);
    let one = guest.name(BORDER - MIB);
    reset(&guest);
    let importer = &guest.dev.state.uma_importer;
    importer.set_host_budget_for_test(0);
    importer.set_unknown_cap_for_test(2 * REACH);
    guest.name(3 * BORDER);
    assert!(guest.host.buffer_desc(one.buffer).is_err(), "gave way");
}

/// Nothing gives way for a place that is then refused, and it is not asked for at every bind.
#[test]
fn a_refused_place_drops_no_window_and_is_remembered() {
    let guest = Guest::new();
    room_for_one_further_window(&guest);
    let one = guest.name(BORDER - MIB);
    reset(&guest);
    PINS_FAIL.set(true);
    assert_eq!(guest.name(2 * BORDER - MIB).room, MIB);
    PINS_FAIL.set(false);
    assert!(guest.host.buffer_desc(one.buffer).is_ok(), "kept");
    assert_eq!(guest.name(2 * BORDER - MIB).room, MIB);
    assert!(guest.host.buffer_desc(one.buffer).is_ok(), "kept");
}
