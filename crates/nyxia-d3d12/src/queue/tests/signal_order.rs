//! A fence that the queue signals must not read as completed while the CPU writes of the work
//! before the signal are still to be done.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;

use crate::cmdlist::{BufferAddressRegistry, UmaAutoImporter, new_xbox_command_list_with_uma};
use crate::com::{HRESULT, S_OK};
use crate::device::DeviceOrigin;
use crate::exports::{GuestMemoryPin, GuestMemoryPinner};
use crate::heap::DescriptorRegistry;
use crate::resource::UploadTracker;
use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};

struct Pin;
impl GuestMemoryPin for Pin {}

/// Holds the completion worker just before its write until the test lets it go.
struct HeldPinner {
    release: Mutex<Receiver<()>>,
}

impl GuestMemoryPinner for HeldPinner {
    fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        None
    }

    fn pin_writable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        let held = self.release.lock().unwrap_or_else(|p| p.into_inner());
        let _ = held.recv_timeout(Duration::from_secs(60));
        Some(Box::new(Pin))
    }
}

#[test]
#[ignore = "shows the defect: the signal does not wait for the completion worker's writes"]
fn a_signalled_fence_waits_for_the_writes_before_it() {
    type WriteFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);
    type CloseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> HRESULT);

    let target = Box::new(AtomicU64::new(0));
    let address = (&*target as *const AtomicU64) as usize;
    let (release, held): (Sender<()>, Receiver<()>) = channel();
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(HeldPinner {
        release: Mutex::new(held),
    });

    // The mock finishes every submission at once, so only the CPU write is outstanding.
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let buffers = Arc::new(BufferAddressRegistry::default());
    let uma = Arc::new(UmaAutoImporter::new(
        Arc::clone(&host),
        Arc::clone(&buffers),
        None,
        Some(pinner),
        true,
    ));
    let queue = super::super::new_command_queue_for_origin(
        Arc::clone(&host),
        Arc::new(UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Xbox,
    );
    let list = new_xbox_command_list_with_uma(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::clone(&buffers),
        Arc::new(RwLock::new(HashMap::new())),
        Some(uma),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox command list");
    let this = list.as_void_ptr();
    // SAFETY: `this` is a live COM object, so it starts with its vtable pointer.
    let vtbl = unsafe { *(this as *const *const usize) };
    // SAFETY: slot 72 writes a 64-bit value at the end of the pipe, slot 9 closes.
    let (write, close) = unsafe {
        (
            std::mem::transmute::<usize, WriteFn>(*vtbl.add(72)),
            std::mem::transmute::<usize, CloseFn>(*vtbl.add(9)),
        )
    };
    // SAFETY: a live command list, then closed once.
    unsafe {
        assert_eq!(write(this, address, 7, 0), S_OK);
        assert_eq!(close(this), S_OK);
    }

    let fence_id = host.create_fence(0).expect("fence");
    let fence = crate::fence::new_fence(Arc::clone(&host), fence_id, 0, None);
    let lists = [this];
    // SAFETY: live queue, list and fence.
    unsafe {
        super::super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr());
        assert_eq!(
            super::super::queue_signal(queue.as_void_ptr(), fence.as_void_ptr(), 1),
            S_OK
        );
    }

    let completed = host.fence_value(fence_id).expect("fence value");
    let written = target.load(Ordering::Acquire);
    release.send(()).expect("worker waiting");
    assert!(
        completed < 1 || written == 7,
        "the fence reads {completed} while the write before the signal is still {written}"
    );
}
