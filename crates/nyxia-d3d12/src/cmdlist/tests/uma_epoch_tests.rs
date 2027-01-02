//! A setter holds its list's recording epoch while it looks an address up, so that what it finds
//! is not destroyed before it is recorded.

use super::*;
use crate::cmdlist::draws::cmd_ia_set_index_buffer;
use crate::cmdlist::xbox_slots::xbox_cmdlist_ext_slot_62 as copy_memory;
use crate::exports::BackingAlias;
use crate::resource::DeviceTimeline;
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};

/// Attach the device's timeline to the list, which the harness makes without, and give back any
/// epoch it holds. What it then holds is what the next call took.
fn fresh(guest: &Guest) {
    let mut rec = guest.cl.state.recording.lock().unwrap();
    rec.device_timeline = Some(Arc::clone(&guest.dev.state.device_timeline));
    rec.release_recording_epoch();
}

fn holds_an_epoch(guest: &Guest) -> bool {
    guest
        .cl
        .state
        .recording
        .lock()
        .unwrap()
        .recording_epoch
        .is_some()
}

/// Run `call` and say, for each import it made, whether an epoch was pinned then.
fn pinned_at_each_import(guest: &Guest, call: impl FnOnce()) -> Vec<bool> {
    let timeline = Arc::clone(&guest.dev.state.device_timeline);
    AT_PIN.with(|probe| {
        *probe.borrow_mut() = Some(Box::new(move || timeline.is_epoch_active_pinned(u64::MAX)));
    });
    call();
    AT_PIN.with(|probe| *probe.borrow_mut() = None);
    SEEN.with(|seen| seen.take())
}

fn set_index_buffer(guest: &Guest, location: u64) {
    let view = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: location,
        size_in_bytes: 256,
        format: crate::types::DXGI_FORMAT_R16_UINT,
    };
    // SAFETY: the list is live and the view outlives the call.
    unsafe { cmd_ia_set_index_buffer(guest.cl.as_void_ptr(), &view) };
}

#[test]
fn a_root_view_is_looked_up_under_the_lists_epoch() {
    let guest = Guest::new();
    fresh(&guest);
    let seen = pinned_at_each_import(&guest, || {
        guest.name(0);
    });
    assert_eq!(seen, [true]);
    assert!(holds_an_epoch(&guest));
}

#[test]
fn an_index_buffer_is_looked_up_under_the_lists_epoch() {
    let guest = Guest::new();
    fresh(&guest);
    let seen = pinned_at_each_import(&guest, || set_index_buffer(&guest, guest.base));
    assert_eq!(seen, [true]);
    assert!(holds_an_epoch(&guest));
}

#[test]
fn an_address_that_resolves_to_nothing_leaves_no_epoch_behind() {
    let guest = Guest::new();
    let outside = guest.base + REGION + MIB;
    fresh(&guest);
    set_index_buffer(&guest, outside);
    assert!(!holds_an_epoch(&guest), "index buffer");

    let cl_ptr = guest.cl.as_void_ptr();
    // SAFETY: an Xbox command list's first field is its vtable.
    let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };
    // SAFETY: the list is live and parameter 0 is an SRV.
    unsafe { (xvt.set_compute_root_shader_resource_view)(cl_ptr, 0, outside) };
    assert!(!holds_an_epoch(&guest), "root view");
    // A parameter the signature does not have records nothing either.
    // SAFETY: as above.
    unsafe { (xvt.set_compute_root_shader_resource_view)(cl_ptr, 7, guest.base) };
    assert!(!holds_an_epoch(&guest), "undeclared parameter");
}

#[test]
fn a_memory_copy_looks_both_ends_up_under_the_lists_epoch() {
    let raw_host = Arc::new(ReplayTestHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let timeline = Arc::new(DeviceTimeline::default());
    let seen: Arc<Mutex<Vec<bool>>> = Arc::default();
    // Asked once for each address that is looked up.
    let (asked, pins) = (Arc::clone(&seen), Arc::clone(&timeline));
    let addrs = Arc::new(BufferAddressRegistry::with_backing_alias_resolver(Some(
        Arc::new(move |_, _| {
            asked
                .lock()
                .unwrap()
                .push(pins.is_epoch_active_pinned(u64::MAX));
            BackingAlias::NotAliased
        }),
    )));
    let list = new_xbox_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::default()),
        Arc::clone(&addrs),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("command list");
    let (from, to, unknown) = (0x5000_0000_u64, 0x5000_1000_u64, 0x6000_0000_u64);
    let usage = BufferUsage {
        copy_source: true,
        copy_dest: true,
        ..BufferUsage::default()
    };
    for address in [from, to] {
        let buffer = host
            .create_buffer(&BufferDesc::new(64, usage).in_memory(MemoryClass::Upload))
            .expect("buffer");
        addrs.insert(address, 64, buffer);
    }
    // Each copy starts from a list without an epoch: what it then holds is what the copy kept.
    let copy = |to: u64, from: u64, size: u64| {
        {
            let mut rec = list.state.recording.lock().unwrap();
            rec.device_timeline = Some(Arc::clone(&timeline));
            rec.release_recording_epoch();
        }
        seen.lock().unwrap().clear();
        // SAFETY: the list is live, and the addresses are only looked up.
        let result = unsafe { copy_memory(list.as_void_ptr(), to, from, size, 0) };
        let held = list
            .state
            .recording
            .lock()
            .unwrap()
            .recording_epoch
            .is_some();
        (result, std::mem::take(&mut *seen.lock().unwrap()), held)
    };

    assert_eq!(copy(to, from, 32), (S_OK, vec![true, true], true));
    assert_eq!(raw_host.captured_buffer_copies.lock().unwrap().len(), 1);

    // What records no copy between two host buffers gives the epoch back.
    let (result, looked_up, held) = copy(from, from, 32);
    assert_eq!((result, held), (S_OK, false), "onto itself");
    assert!(!looked_up.is_empty() && looked_up.iter().all(|pinned| *pinned));
    let (_, looked_up, held) = copy(to, unknown, 32);
    assert!(!held, "an address without a buffer");
    assert!(!looked_up.is_empty() && looked_up.iter().all(|pinned| *pinned));
    assert!(!copy(to, from, 0).2, "no bytes");
    assert!(!timeline.is_epoch_active_pinned(u64::MAX));
}

#[test]
fn has_recording_epoch_tracks_take_reset_and_release_transitions() {
    use crate::cmdlist::epoch_pin::EpochForLookup;
    use std::sync::atomic::Ordering;

    let guest = Guest::new();
    fresh(&guest);
    assert!(
        !guest.cl.state.has_recording_epoch.load(Ordering::Acquire),
        "fresh list has no epoch"
    );

    // First take acquires epoch and sets the lock-free mirror.
    let ep1 = EpochForLookup::take(&guest.cl);
    assert!(guest.cl.state.has_recording_epoch.load(Ordering::Acquire));
    ep1.keep();

    // Repeated take hits the lock-free fast path without taking or losing the epoch.
    let ep2 = EpochForLookup::take(&guest.cl);
    assert!(guest.cl.state.has_recording_epoch.load(Ordering::Acquire));
    assert!(holds_an_epoch(&guest));
    drop(ep2);
    assert!(guest.cl.state.has_recording_epoch.load(Ordering::Acquire));
    assert!(holds_an_epoch(&guest));

    // Direct `Recording::release_recording_epoch()` clears the mirror immediately.
    fresh(&guest);
    assert!(!guest.cl.state.has_recording_epoch.load(Ordering::Acquire));
    assert!(!holds_an_epoch(&guest));

    // Next `take` must re-pin because the mirror is false.
    let ep3 = EpochForLookup::take(&guest.cl);
    assert!(guest.cl.state.has_recording_epoch.load(Ordering::Acquire));
    assert!(holds_an_epoch(&guest));
    ep3.keep();

    // `take_recording_epoch_guard()` moves the epoch out and clears the mirror.
    let guard = guest
        .cl
        .state
        .take_recording_epoch_guard()
        .expect("epoch guard");
    assert!(!guest.cl.state.has_recording_epoch.load(Ordering::Acquire));
    assert!(!holds_an_epoch(&guest));
    drop(guard);

    // Unkept `take` gives back the epoch and clears the mirror on drop.
    let ep4 = EpochForLookup::take(&guest.cl);
    assert!(guest.cl.state.has_recording_epoch.load(Ordering::Acquire));
    drop(ep4);
    assert!(!guest.cl.state.has_recording_epoch.load(Ordering::Acquire));
    assert!(!holds_an_epoch(&guest));
}
