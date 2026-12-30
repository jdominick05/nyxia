//! A setter holds its list's recording epoch while it looks an address up, so that what it finds
//! is not destroyed before it is recorded.

use super::*;
use crate::cmdlist::draws::cmd_ia_set_index_buffer;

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
