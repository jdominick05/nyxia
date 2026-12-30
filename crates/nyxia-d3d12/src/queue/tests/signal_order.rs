//! A fence that the queue signals must not read as completed while the CPU writes of the work
//! before the signal are still to be done.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;

use super::super::cpu_writes::{CpuWrites, ReleaseOnExit};
use crate::cmdlist::{
    BufferAddressRegistry, ID3D12GraphicsCommandList, UmaAutoImporter,
    new_xbox_command_list_with_uma,
};
use crate::com::{ComPtr, HRESULT, S_OK};
use crate::device::DeviceOrigin;
use crate::exports::{GuestMemoryPin, GuestMemoryPinner};
use crate::fence::ID3D12Fence;
use crate::heap::DescriptorRegistry;
use crate::queue::ID3D12CommandQueue;
use crate::resource::UploadTracker;
use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};

struct Pin;
impl GuestMemoryPin for Pin {}

/// Holds the completion worker just before each write until the test lets that write go.
struct HeldPinner {
    release: Mutex<Receiver<()>>,
    refuse: bool,
}

impl GuestMemoryPinner for HeldPinner {
    fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        None
    }

    fn pin_writable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        let held = self.release.lock().unwrap_or_else(|p| p.into_inner());
        let _ = held.recv_timeout(Duration::from_secs(60));
        (!self.refuse).then(|| Box::new(Pin) as Box<dyn GuestMemoryPin>)
    }
}

/// A word of guest memory that a command list writes, and the gate before that write.
struct Target {
    word: Box<AtomicU64>,
    release: Sender<()>,
    list: ComPtr<ID3D12GraphicsCommandList>,
}

impl Target {
    fn written(&self) -> u64 {
        self.word.load(Ordering::Acquire)
    }

    fn release(&self) {
        self.release.send(()).expect("worker alive");
    }
}

/// The mock finishes every submission at once, so only CPU writes are ever outstanding.
struct Rig {
    host: Arc<dyn HostGpu>,
}

impl Rig {
    fn new() -> Self {
        Self {
            host: Arc::new(MockHost::new()),
        }
    }

    fn queue(&self) -> ComPtr<ID3D12CommandQueue> {
        super::super::new_command_queue_for_origin(
            Arc::clone(&self.host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Xbox,
        )
    }

    fn target(&self, refuse: bool) -> Target {
        type WriteFn =
            nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);
        type CloseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> HRESULT);

        let word = Box::new(AtomicU64::new(0));
        let (release, held) = channel();
        let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(HeldPinner {
            release: Mutex::new(held),
            refuse,
        });
        let buffers = Arc::new(BufferAddressRegistry::default());
        let uma = Arc::new(UmaAutoImporter::new(
            Arc::clone(&self.host),
            Arc::clone(&buffers),
            None,
            Some(pinner),
            true,
        ));
        let list = new_xbox_command_list_with_uma(
            Arc::clone(&self.host),
            Arc::new(DescriptorRegistry::new()),
            buffers,
            Arc::new(RwLock::new(HashMap::new())),
            Some(uma),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("xbox command list");
        let this = list.as_void_ptr();
        // SAFETY: `this` is a live COM object, so it starts with its vtable pointer; slot 72
        // writes a 64-bit value at the end of the pipe and slot 9 closes.
        unsafe {
            let vtbl = *(this as *const *const usize);
            let write = std::mem::transmute::<usize, WriteFn>(*vtbl.add(72));
            let close = std::mem::transmute::<usize, CloseFn>(*vtbl.add(9));
            let address = (&*word as *const AtomicU64) as usize;
            assert_eq!(write(this, address, 7, 0), S_OK);
            assert_eq!(close(this), S_OK);
        }
        Target {
            word,
            release,
            list,
        }
    }

    fn fence(&self) -> Fence {
        let id = self.host.create_fence(0).expect("fence");
        let (fired, events) = channel();
        let fired = Mutex::new(fired);
        let signaler: crate::fence::FenceEventSignaler = Arc::new(move |event: *mut c_void| {
            let _ = fired
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .send(event as usize);
        });
        Fence {
            com: crate::fence::new_fence(Arc::clone(&self.host), id, 0, Some(signaler)),
            events,
        }
    }
}

struct Fence {
    com: ComPtr<ID3D12Fence>,
    events: Receiver<usize>,
}

impl Fence {
    fn slot(&self, slot: usize) -> usize {
        // SAFETY: a live COM object starts with its vtable pointer.
        unsafe { *(*(self.com.as_void_ptr() as *const *const usize)).add(slot) }
    }

    /// `GetCompletedValue`.
    fn value(&self) -> u64 {
        type Get = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64);
        // SAFETY: slot 8 of a live fence.
        unsafe { std::mem::transmute::<usize, Get>(self.slot(8))(self.com.as_void_ptr()) }
    }

    /// `GetCompletedValuePointer`.
    fn pointer(&self) -> &AtomicU64 {
        type Get = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> *const u64);
        // SAFETY: slot 12 of a live fence; the word lives as long as the fence does.
        unsafe {
            let get = std::mem::transmute::<usize, Get>(self.slot(12));
            &*get(self.com.as_void_ptr()).cast::<AtomicU64>()
        }
    }

    /// `SetEventOnCompletion`.
    fn on_completion(&self, value: u64, event: usize) {
        type Set =
            nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64, *mut c_void) -> HRESULT);
        // SAFETY: slot 9 of a live fence; the event is only handed back to the test's signaler.
        let hr = unsafe {
            std::mem::transmute::<usize, Set>(self.slot(9))(
                self.com.as_void_ptr(),
                value,
                event as *mut c_void,
            )
        };
        assert_eq!(hr, S_OK);
    }

    fn next_event(&self) -> Option<usize> {
        self.events.recv_timeout(Duration::from_secs(10)).ok()
    }

    fn no_event(&self) -> bool {
        self.events
            .recv_timeout(Duration::from_millis(100))
            .is_err()
    }
}

fn submit(queue: &ComPtr<ID3D12CommandQueue>, target: &Target) {
    let lists = [target.list.as_void_ptr()];
    // SAFETY: live queue and closed list.
    unsafe { super::super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
}

fn signal(queue: &ComPtr<ID3D12CommandQueue>, fence: &Fence, value: u64) {
    // SAFETY: live queue and fence.
    let hr =
        unsafe { super::super::queue_signal(queue.as_void_ptr(), fence.com.as_void_ptr(), value) };
    assert_eq!(hr, S_OK);
}

fn wait(queue: &ComPtr<ID3D12CommandQueue>, fence: &Fence, value: u64) {
    // SAFETY: live queue and fence.
    let hr =
        unsafe { super::super::queue_wait(queue.as_void_ptr(), fence.com.as_void_ptr(), value) };
    assert_eq!(hr, S_OK);
}

fn soon(what: &str, done: impl Fn() -> bool) {
    let until = Instant::now() + Duration::from_secs(10);
    while !done() {
        assert!(Instant::now() < until, "{what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_signalled_fence_waits_for_the_writes_before_it() {
    let rig = Rig::new();
    let (queue, fence) = (rig.queue(), rig.fence());
    let (first, second) = (rig.target(false), rig.target(false));
    let mirror = fence.pointer();

    submit(&queue, &first);
    signal(&queue, &fence, 1);
    submit(&queue, &second);
    signal(&queue, &fence, 2);
    fence.on_completion(1, 11);
    fence.on_completion(2, 22);
    assert_eq!((fence.value(), mirror.load(Ordering::Acquire)), (0, 0));
    assert!(fence.no_event(), "no event while the first write is held");

    first.release();
    assert_eq!(fence.next_event(), Some(11));
    soon("the pointer follows the first write", || {
        mirror.load(Ordering::Acquire) == 1
    });
    assert_eq!(
        (first.written(), second.written(), fence.value()),
        (7, 0, 1)
    );
    assert!(fence.no_event(), "the second write is still held");

    second.release();
    assert_eq!(fence.next_event(), Some(22));
    soon("the pointer follows the second write", || {
        mirror.load(Ordering::Acquire) == 2
    });
    assert_eq!((second.written(), fence.value()), (7, 2));
}

#[test]
fn a_signal_holds_back_only_what_follows_outstanding_writes() {
    let rig = Rig::new();
    let (queue, fence) = (rig.queue(), rig.fence());
    signal(&queue, &fence, 3);
    assert_eq!(fence.value(), 3, "nothing was submitted before the signal");

    let target = rig.target(false);
    submit(&queue, &target);
    signal(&queue, &fence, 10);
    fence.on_completion(3, 3);
    fence.on_completion(5, 5);
    assert_eq!(fence.next_event(), Some(3));
    assert!(
        fence.no_event(),
        "5 is only reached by the held signal of 10"
    );
    assert_eq!(fence.value(), 3);

    target.release();
    assert_eq!(fence.next_event(), Some(5));
    assert_eq!((target.written(), fence.value()), (7, 10));
}

#[test]
fn a_queue_that_waited_signals_and_writes_after_the_other_queues_writes() {
    let rig = Rig::new();
    let (first, second) = (rig.queue(), rig.queue());
    let (from_first, from_second) = (rig.fence(), rig.fence());
    let (a, b) = (rig.target(false), rig.target(false));

    submit(&first, &a);
    signal(&first, &from_first, 1);
    wait(&second, &from_first, 1);
    signal(&second, &from_second, 1);
    assert_eq!(from_second.value(), 0);

    b.release();
    submit(&second, &b);
    signal(&second, &from_second, 2);
    from_second.on_completion(2, 2);
    assert!(from_second.no_event(), "the first queue's write is held");
    assert_eq!(b.written(), 0, "and the second queue's comes after it");

    a.release();
    assert_eq!(from_second.next_event(), Some(2));
    assert_eq!((a.written(), b.written()), (7, 7));
    assert_eq!((from_first.value(), from_second.value()), (1, 2));
}

#[test]
fn a_blocking_wait_returns_after_the_write() {
    let rig = Rig::new();
    let (queue, fence) = (rig.queue(), rig.fence());
    let target = rig.target(false);
    submit(&queue, &target);
    signal(&queue, &fence, 1);

    let address = fence.com.as_void_ptr() as usize;
    let slot = fence.slot(9);
    let waiter = std::thread::spawn(move || {
        type Set =
            nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64, *mut c_void) -> HRESULT);
        // SAFETY: the test keeps the fence alive until this thread is joined.
        unsafe {
            std::mem::transmute::<usize, Set>(slot)(address as *mut c_void, 1, std::ptr::null_mut())
        }
    });
    std::thread::sleep(Duration::from_millis(100));
    assert!(!waiter.is_finished(), "returned before the write");
    target.release();
    assert_eq!(waiter.join().expect("waiter"), S_OK);
    assert_eq!(target.written(), 7);
}

#[test]
fn a_write_that_fails_does_not_hold_the_fence_for_ever() {
    let rig = Rig::new();
    let (queue, fence) = (rig.queue(), rig.fence());
    let target = rig.target(true);
    submit(&queue, &target);
    signal(&queue, &fence, 1);
    assert_eq!(fence.value(), 0);
    target.release();
    soon("the skipped write ends the hold", || fence.value() == 1);
    assert_eq!(target.written(), 0);
}

#[test]
fn a_worker_that_stops_releases_what_it_holds() {
    let rig = Rig::new();
    let fence = rig.fence();
    let writes = Arc::new(CpuWrites::default());
    let worker = ReleaseOnExit(Arc::clone(&writes));
    writes.queue(1);
    let ahead = writes.outstanding().expect("one write outstanding");
    fence.com.state.hold_until(1, vec![ahead]);
    rig.host.signal_fence(fence.com.state.id, 1).expect("gpu");
    fence.on_completion(1, 1);
    assert_eq!(fence.value(), 0);
    drop(worker);
    assert_eq!(fence.next_event(), Some(1));
    assert_eq!(fence.value(), 1);
}

/// Releasing a queue must not hang on writes of another queue that do not finish.
#[test]
fn releasing_a_queue_that_waits_for_another_ends_its_hold() {
    let rig = Rig::new();
    let (first, second) = (rig.queue(), rig.queue());
    let (from_first, from_second) = (rig.fence(), rig.fence());
    let (a, b) = (rig.target(false), rig.target(false));
    submit(&first, &a);
    signal(&first, &from_first, 1);
    wait(&second, &from_first, 1);
    submit(&second, &b);
    signal(&second, &from_second, 1);
    assert_eq!(from_second.value(), 0);

    let since = Instant::now();
    drop(second);
    assert!(since.elapsed() < Duration::from_secs(20));
    assert_eq!(b.written(), 0, "given up, not written out of order");
    a.release();
    soon("both fences end up reached", || {
        from_first.value() == 1 && from_second.value() == 1
    });
}
