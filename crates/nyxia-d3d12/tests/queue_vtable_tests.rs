//! Clean-room synthetic tests for M8K: canonical 19-slot public `ID3D12CommandQueue` vtable,
//! relocated existing handlers, safe public stubs, and the bounded Xbox discovery tail.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::process::Command;
use std::sync::{Arc, Mutex, MutexGuard};

/// Serializes all tests in this binary that create `ID3D12CommandQueue` instances.
///
/// Live queues are tracked in a process-wide address-keyed registry (`ACTIVE_QUEUES`). Several
/// tests drop a queue and immediately assert that the stale raw pointer is refused; if a sibling
/// parallel test allocates a new queue at the freed heap address in between, the stale-pointer
/// assertion flakes. Every queue-creating test in this file must hold this lock for its full
/// duration.
static QUEUE_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_queue_test() -> MutexGuard<'static, ()> {
    QUEUE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;

use nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList;
use nyxia_d3d12::com::{
    ComPtr, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER, GUID, HRESULT,
    IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12DEVICE_CHILD,
    IID_ID3D12DEVICE11, IID_ID3D12FENCE, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12OBJECT,
    IID_ID3D12PAGEABLE, IID_IUNKNOWN, S_OK,
};
use nyxia_d3d12::device::{DeviceOrigin, create_device};
use nyxia_d3d12::dxgi::FrameSink;
use nyxia_d3d12::exports::{
    D3D12RuntimeContext, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};
use nyxia_d3d12::queue::{
    ID3D12CommandQueue, ID3D12CommandQueueVtbl, ID3D12CommandQueueXboxDiscoveryVtbl,
    PUBLIC_QUEUE_SLOT_COUNT, QUEUE_TIMESTAMP_FREQUENCY_HZ,
    XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_DISCOVERY_INDEX, XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_SLOT,
    XBOX_QUEUE_EXT_BASE_SLOT, XBOX_QUEUE_EXT_SLOT_COUNT,
    XBOX_QUEUE_GET_CLOCK_CALIBRATION_DISCOVERY_INDEX, XBOX_QUEUE_GET_CLOCK_CALIBRATION_SLOT,
    XBOX_QUEUE_GET_DESC_DISCOVERY_INDEX, XBOX_QUEUE_GET_DESC_SLOT,
    XBOX_QUEUE_GET_TIMESTAMP_FREQUENCY_SLOT, XBOX_QUEUE_PRESENT_X_DISCOVERY_INDEX,
    XBOX_QUEUE_PRESENT_X_SLOT, XBOX_QUEUE_RESUME_X_DISCOVERY_INDEX, XBOX_QUEUE_RESUME_X_SLOT,
    XBOX_QUEUE_SIGNAL_SLOT, XBOX_QUEUE_SUSPEND_X_DISCOVERY_INDEX, XBOX_QUEUE_SUSPEND_X_SLOT,
    XBOX_QUEUE_WAIT_SLOT, discovery_vtbl, discovery_vtbl_xbox, is_active_queue, new_command_queue,
    new_command_queue_for_origin,
};
use nyxia_d3d12::resource::UploadTracker;
use nyxia_d3d12::trace::{guid_to_bytes, snapshot_gpu_execution_milestones};
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_FENCE_FLAG_NONE,
};

const _: () = {
    assert!(PUBLIC_QUEUE_SLOT_COUNT == 19);
    assert!(XBOX_QUEUE_EXT_BASE_SLOT == 19);
    assert!(XBOX_QUEUE_EXT_SLOT_COUNT == 32);
    assert!(XBOX_QUEUE_PRESENT_X_SLOT == 32);
    assert!(XBOX_QUEUE_PRESENT_X_DISCOVERY_INDEX == 13);
    assert!(size_of::<ID3D12CommandQueueVtbl>() == 408);
    assert!(align_of::<ID3D12CommandQueueVtbl>() == 8);
    assert!(size_of::<ID3D12CommandQueueXboxDiscoveryVtbl>() == 256);
    assert!(align_of::<ID3D12CommandQueueXboxDiscoveryVtbl>() == 8);
    assert!(offset_of!(ID3D12CommandQueueVtbl, xbox_discovery) == 152);
    assert!(
        offset_of!(ID3D12CommandQueueVtbl, xbox_discovery)
            + XBOX_QUEUE_PRESENT_X_DISCOVERY_INDEX * 8
            == 0x100
    );
    assert!(offset_of!(ID3D12CommandQueueVtbl, unknown) == 0);
    assert!(offset_of!(ID3D12CommandQueueVtbl, get_private_data) == 24);
    assert!(offset_of!(ID3D12CommandQueueVtbl, set_private_data) == 32);
    assert!(offset_of!(ID3D12CommandQueueVtbl, set_private_data_interface) == 40);
    assert!(offset_of!(ID3D12CommandQueueVtbl, set_name) == 48);
    assert!(offset_of!(ID3D12CommandQueueVtbl, get_device) == 56);
    assert!(offset_of!(ID3D12CommandQueueVtbl, update_tile_mappings) == 64);
    assert!(offset_of!(ID3D12CommandQueueVtbl, copy_tile_mappings) == 72);
    assert!(offset_of!(ID3D12CommandQueueVtbl, execute_command_lists) == 80);
    assert!(offset_of!(ID3D12CommandQueueVtbl, set_marker) == 88);
    assert!(offset_of!(ID3D12CommandQueueVtbl, begin_event) == 96);
    assert!(offset_of!(ID3D12CommandQueueVtbl, end_event) == 104);
    assert!(offset_of!(ID3D12CommandQueueVtbl, signal) == 112);
    assert!(offset_of!(ID3D12CommandQueueVtbl, wait) == 120);
    assert!(offset_of!(ID3D12CommandQueueVtbl, get_timestamp_frequency) == 128);
    assert!(offset_of!(ID3D12CommandQueueVtbl, get_clock_calibration) == 136);
    assert!(offset_of!(ID3D12CommandQueueVtbl, get_desc) == 144);
};

macro_rules! assert_slot_offset {
    ($slot:expr, $field:ident) => {
        assert_eq!(
            offset_of!(ID3D12CommandQueueVtbl, $field),
            $slot * 8,
            concat!(
                stringify!($field),
                " field must be at public slot ",
                stringify!($slot)
            )
        );
    };
}

macro_rules! slot_fn {
    ($vtbl:expr, $slot:expr, $ty:ty) => {
        // SAFETY: Every vtable slot is a non-zero `extern "win64"` function pointer.
        unsafe { std::mem::transmute::<usize, $ty>(*$vtbl.add($slot)) }
    };
}

fn non_default_desc() -> D3D12_COMMAND_QUEUE_DESC {
    D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
        priority: 7,
        flags: 0x40,
        node_mask: 0x5,
    }
}

fn create_test_queue() -> ComPtr<ID3D12CommandQueue> {
    new_command_queue(
        Arc::new(MockHost::new()),
        Arc::new(UploadTracker::default()),
        non_default_desc(),
    )
}

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    // SAFETY: Caller passes a live COM object pointer whose first word is a vtable pointer.
    let vtbl = unsafe { *(ptr as *const *const usize) };
    type ReleaseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32);
    let release = unsafe { std::mem::transmute::<usize, ReleaseFn>(*vtbl.add(2)) };
    unsafe { release(ptr) }
}

#[test]
fn queue_vtable_layout_offsets_and_non_null_handlers() {
    let _queue_lock = lock_queue_test();
    assert_eq!(PUBLIC_QUEUE_SLOT_COUNT, 19);
    assert_eq!(XBOX_QUEUE_EXT_BASE_SLOT, 19);
    assert_eq!(XBOX_QUEUE_EXT_SLOT_COUNT, 32);
    assert_eq!(size_of::<ID3D12CommandQueueVtbl>(), 408);
    assert_eq!(align_of::<ID3D12CommandQueueVtbl>(), 8);
    assert_eq!(size_of::<ID3D12CommandQueueXboxDiscoveryVtbl>(), 256);
    assert_eq!(align_of::<ID3D12CommandQueueXboxDiscoveryVtbl>(), 8);
    assert_eq!(offset_of!(ID3D12CommandQueueVtbl, xbox_discovery), 152);

    assert_slot_offset!(0, unknown);
    assert_slot_offset!(3, get_private_data);
    assert_slot_offset!(4, set_private_data);
    assert_slot_offset!(5, set_private_data_interface);
    assert_slot_offset!(6, set_name);
    assert_slot_offset!(7, get_device);
    assert_slot_offset!(8, update_tile_mappings);
    assert_slot_offset!(9, copy_tile_mappings);
    assert_slot_offset!(10, execute_command_lists);
    assert_slot_offset!(11, set_marker);
    assert_slot_offset!(12, begin_event);
    assert_slot_offset!(13, end_event);
    assert_slot_offset!(14, signal);
    assert_slot_offset!(15, wait);
    assert_slot_offset!(16, get_timestamp_frequency);
    assert_slot_offset!(17, get_clock_calibration);
    assert_slot_offset!(18, get_desc);

    let queue = create_test_queue();
    let qp = queue.as_void_ptr();
    let q_vt = unsafe { &*queue.vtbl };
    let raw = unsafe { *(qp as *const *const usize) };

    for slot in 0..(PUBLIC_QUEUE_SLOT_COUNT as usize + XBOX_QUEUE_EXT_SLOT_COUNT) {
        assert_ne!(
            unsafe { *raw.add(slot) },
            0,
            "vtable slot {slot} must be non-null"
        );
    }

    assert_eq!(
        unsafe { *raw.add(0) },
        q_vt.unknown.query_interface as usize
    );
    assert_eq!(unsafe { *raw.add(1) }, q_vt.unknown.add_ref as usize);
    assert_eq!(unsafe { *raw.add(2) }, q_vt.unknown.release as usize);
    assert_eq!(unsafe { *raw.add(3) }, q_vt.get_private_data as usize);
    assert_eq!(unsafe { *raw.add(4) }, q_vt.set_private_data as usize);
    assert_eq!(
        unsafe { *raw.add(5) },
        q_vt.set_private_data_interface as usize
    );
    assert_eq!(unsafe { *raw.add(6) }, q_vt.set_name as usize);
    assert_eq!(unsafe { *raw.add(7) }, q_vt.get_device as usize);
    assert_eq!(unsafe { *raw.add(8) }, q_vt.update_tile_mappings as usize);
    assert_eq!(unsafe { *raw.add(9) }, q_vt.copy_tile_mappings as usize);
    assert_eq!(unsafe { *raw.add(10) }, q_vt.execute_command_lists as usize);
    assert_eq!(unsafe { *raw.add(11) }, q_vt.set_marker as usize);
    assert_eq!(unsafe { *raw.add(12) }, q_vt.begin_event as usize);
    assert_eq!(unsafe { *raw.add(13) }, q_vt.end_event as usize);
    assert_eq!(unsafe { *raw.add(14) }, q_vt.signal as usize);
    assert_eq!(unsafe { *raw.add(15) }, q_vt.wait as usize);
    assert_eq!(unsafe { *raw.add(16) }, q_vt.get_timestamp_frequency.addr());
    assert_eq!(unsafe { *raw.add(17) }, q_vt.get_clock_calibration.addr());
    assert_eq!(unsafe { *raw.add(18) }, q_vt.get_desc.addr());

    // Linker ICF may legitimately merge identical stub bodies in optimized builds, so
    // address distinctness is not guaranteed; assert non-null raw slots and exact mapping
    // to the expected struct fields instead.
    let built_discovery = discovery_vtbl();
    for index in 0..XBOX_QUEUE_EXT_SLOT_COUNT {
        let slot = XBOX_QUEUE_EXT_BASE_SLOT as usize + index;
        let ptr = unsafe { *raw.add(slot) };
        assert_ne!(ptr, 0, "discovery slot {slot} is null");
        assert_eq!(ptr, q_vt.xbox_discovery.slot_addr(index));
        assert_eq!(ptr, built_discovery.slot_addr(index));
    }
}

#[test]
fn queue_query_interface_refcount_and_lifecycle() {
    let _queue_lock = lock_queue_test();
    let queue = create_test_queue();
    let qp = queue.as_void_ptr();
    let raw = unsafe { *(qp as *const *const usize) };
    let header_before = unsafe { *(qp as *const usize) };
    assert_eq!(header_before, queue.vtbl as usize);
    assert_eq!(queue.ref_count(), 1);

    type QueryInterfaceFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    );
    type ReleaseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32);
    type GetDescFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void) -> *mut D3D12_COMMAND_QUEUE_DESC
    );
    type SetMarkerFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32));
    type TailFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);

    let qi = slot_fn!(raw, 0usize, QueryInterfaceFn);
    let release = slot_fn!(raw, 2usize, ReleaseFn);

    for iid in [
        IID_IUNKNOWN,
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12COMMAND_QUEUE,
    ] {
        let mut out: *mut c_void = 0x1234usize as *mut c_void;
        assert_eq!(
            unsafe { qi(qp, &iid, &mut out) },
            S_OK,
            "QI failed for {iid:?}"
        );
        assert_eq!(out, qp);
        assert_eq!(queue.ref_count(), 2);
        assert_eq!(unsafe { release(out) }, 1);
        assert_eq!(queue.ref_count(), 1);
    }

    let unknown_guid = GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8]);
    let all_ff_guid = GUID::new(0xffff_ffff, 0xffff, 0xffff, [0xff; 8]);
    for bogus in [unknown_guid, all_ff_guid] {
        let mut out: *mut c_void = 0x1234usize as *mut c_void;
        assert_eq!(unsafe { qi(qp, &bogus, &mut out) }, E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(queue.ref_count(), 1);
    }
    assert_eq!(
        unsafe { qi(qp, &IID_ID3D12COMMAND_QUEUE, std::ptr::null_mut()) },
        E_POINTER
    );
    assert_eq!(queue.ref_count(), 1);

    let get_desc = slot_fn!(raw, 18usize, GetDescFn);
    let set_marker = slot_fn!(raw, 11usize, SetMarkerFn);
    let discovery_slot = slot_fn!(raw, XBOX_QUEUE_EXT_BASE_SLOT as usize, TailFn);
    let mut out_desc = D3D12_COMMAND_QUEUE_DESC::default();
    let ret = unsafe { get_desc(qp, std::ptr::from_mut(&mut out_desc).cast()) };
    assert_eq!(ret, std::ptr::from_mut(&mut out_desc));
    assert_eq!(out_desc, non_default_desc());
    unsafe { set_marker(qp, 0, std::ptr::null(), 0) };
    assert_eq!(unsafe { discovery_slot(qp, 0, 0, 0) }, E_NOTIMPL);

    assert_eq!(unsafe { *(qp as *const usize) }, header_before);
    assert_eq!(queue.ref_count(), 1);
    drop(queue);
}

#[test]
fn queue_get_desc_round_trip() {
    let _queue_lock = lock_queue_test();
    let desc = non_default_desc();
    let desc2 = D3D12_COMMAND_QUEUE_DESC {
        ty: 2,
        priority: 100,
        flags: 1,
        node_mask: 0x3,
    };
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let tracker = Arc::new(UploadTracker::default());
    let queue = new_command_queue(Arc::clone(&host), Arc::clone(&tracker), desc);
    let queue2 = new_command_queue(host, tracker, desc2);
    let qp = queue.as_void_ptr();
    let qp2 = queue2.as_void_ptr();
    let q_vt = unsafe { &*queue.vtbl };
    let raw = unsafe { *(qp as *const *const usize) };
    let header_before = unsafe { *(qp as *const usize) };
    let header2_before = unsafe { *(qp2 as *const usize) };

    type GetDescFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void) -> *mut D3D12_COMMAND_QUEUE_DESC
    );
    let raw_get_desc = slot_fn!(raw, 18usize, GetDescFn);

    // MSVC C++ member convention: (this, out).
    let sentinel = D3D12_COMMAND_QUEUE_DESC {
        ty: 0x5A5A_5A5A,
        priority: -1,
        flags: 0xA5A5_A5A5,
        node_mask: 0xDEAD_BEEF,
    };
    let mut out_msvc = sentinel;
    let ret = unsafe { (q_vt.get_desc.get_desc)(qp, std::ptr::from_mut(&mut out_msvc).cast()) };
    assert_eq!(ret, std::ptr::from_mut(&mut out_msvc));
    assert_eq!(out_msvc, desc);
    assert_eq!(unsafe { *(qp as *const usize) }, header_before);
    assert_eq!(queue.ref_count(), 1);

    // C/Rust sret-first convention: (out, this).
    let mut out_sret = sentinel;
    let ret = unsafe { raw_get_desc(std::ptr::from_mut(&mut out_sret).cast(), qp) };
    assert_eq!(ret, std::ptr::from_mut(&mut out_sret));
    assert_eq!(out_sret, desc);
    assert_eq!(unsafe { *(qp as *const usize) }, header_before);
    assert_eq!(queue.ref_count(), 1);

    // Invalid / ambiguous calls refuse without writing or mutating live objects.
    let mut untouched = sentinel;
    assert!(
        unsafe {
            (q_vt.get_desc.get_desc)(
                std::ptr::null_mut(),
                std::ptr::from_mut(&mut untouched).cast(),
            )
        }
        .is_null()
    );
    assert_eq!(untouched, sentinel);
    assert!(
        unsafe {
            raw_get_desc(
                std::ptr::from_mut(&mut untouched).cast(),
                std::ptr::null_mut(),
            )
        }
        .is_null()
    );
    assert_eq!(untouched, sentinel);
    assert!(unsafe { (q_vt.get_desc.get_desc)(qp, std::ptr::null_mut()) }.is_null());
    assert!(unsafe { raw_get_desc(std::ptr::null_mut(), qp) }.is_null());

    // Misaligned output buffer is rejected without writing.
    let mut buf = [0xA5u8; std::mem::size_of::<D3D12_COMMAND_QUEUE_DESC>() + 8];
    let misaligned = unsafe { buf.as_mut_ptr().add(1) };
    assert!(unsafe { (q_vt.get_desc.get_desc)(qp, misaligned.cast()) }.is_null());
    assert!(unsafe { raw_get_desc(misaligned.cast(), qp) }.is_null());
    assert!(buf.iter().all(|&b| b == 0xA5));

    // Self-alias and two live queues are rejected without corrupting either object.
    assert!(unsafe { (q_vt.get_desc.get_desc)(qp, qp) }.is_null());
    assert!(unsafe { (q_vt.get_desc.get_desc)(qp, qp2) }.is_null());
    assert!(unsafe { (q_vt.get_desc.get_desc)(qp2, qp) }.is_null());
    assert_eq!(unsafe { *(qp as *const usize) }, header_before);
    assert_eq!(unsafe { *(qp2 as *const usize) }, header2_before);
    assert_eq!(queue.ref_count(), 1);
    assert_eq!(queue2.ref_count(), 1);

    // Dropped queue is unregistered and refused.
    drop(queue2);
    let mut stale_out = sentinel;
    assert!(
        unsafe { (q_vt.get_desc.get_desc)(qp2, std::ptr::from_mut(&mut stale_out).cast()) }
            .is_null()
    );
    assert!(
        unsafe { (q_vt.get_desc.get_desc)(std::ptr::from_mut(&mut stale_out).cast(), qp2) }
            .is_null()
    );
    assert_eq!(stale_out, sentinel);

    assert_eq!(unsafe { *(qp as *const usize) }, header_before);
    assert_eq!(unsafe { *(qp as *const usize) }, queue.vtbl as usize);
    assert_eq!(queue.ref_count(), 1);
}

#[test]
fn queue_existing_handlers_preserve_mock_behavior() {
    let _queue_lock = lock_queue_test();
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(Arc::clone(&host));
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let qdesc = D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr) },
        S_OK
    );
    assert!(!queue_ptr.is_null());

    let mut fence_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_fence)(
                dp,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr,
            )
        },
        S_OK
    );
    assert!(!fence_ptr.is_null());

    let q_raw = unsafe { *(queue_ptr as *const *const usize) };
    let q_obj = unsafe { &*(queue_ptr as *const ID3D12CommandQueue) };
    let q_vt = unsafe { &*q_obj.vtbl };

    type ExecuteFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void));
    type SignalWaitFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT);
    let execute = slot_fn!(q_raw, 10usize, ExecuteFn);
    let signal = slot_fn!(q_raw, 14usize, SignalWaitFn);
    let wait = slot_fn!(q_raw, 15usize, SignalWaitFn);

    unsafe {
        execute(std::ptr::null_mut(), 0, std::ptr::null());
        execute(queue_ptr, 0, std::ptr::null());
        execute(queue_ptr, 1, std::ptr::null());
        let null_list = [std::ptr::null_mut() as *mut c_void];
        execute(queue_ptr, 1, null_list.as_ptr());
    }

    assert_eq!(
        unsafe { signal(std::ptr::null_mut(), fence_ptr, 1) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { wait(std::ptr::null_mut(), fence_ptr, 1) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { signal(queue_ptr, std::ptr::null_mut(), 1) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { wait(queue_ptr, std::ptr::null_mut(), 1) },
        E_INVALIDARG
    );

    let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            )
        },
        S_OK
    );
    assert!(!alloc_ptr.is_null());

    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    assert!(!cl_ptr.is_null());
    let cl_vt = unsafe { &*(*(cl_ptr as *const ID3D12GraphicsCommandList)).vtbl };
    assert_eq!(unsafe { (cl_vt.close)(cl_ptr) }, S_OK);

    let lists = [cl_ptr];
    unsafe { execute(queue_ptr, 1, lists.as_ptr()) };
    assert_eq!(unsafe { signal(queue_ptr, fence_ptr, 1) }, S_OK);
    assert_eq!(unsafe { wait(queue_ptr, fence_ptr, 1) }, S_OK);

    unsafe {
        (q_vt.execute_command_lists)(queue_ptr, 0, std::ptr::null());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 2), S_OK);
        assert_eq!((q_vt.wait)(queue_ptr, fence_ptr, 2), S_OK);
    }

    assert_eq!(unsafe { com_release(cl_ptr) }, 0);
    assert_eq!(unsafe { com_release(alloc_ptr) }, 0);
    assert_eq!(unsafe { com_release(fence_ptr) }, 0);
    assert_eq!(unsafe { com_release(queue_ptr) }, 0);
}

#[test]
fn queue_object_stubs_do_not_dereference_or_write() {
    let _queue_lock = lock_queue_test();
    let queue = create_test_queue();
    let qp = queue.as_void_ptr();
    let raw = unsafe { *(qp as *const *const usize) };

    type GetPrivateDataFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    );
    type SetPrivateDataFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    );
    type SetPrivateDataInterfaceFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    );
    type SetNameFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT);

    let get_private_data = slot_fn!(raw, 3usize, GetPrivateDataFn);
    let set_private_data = slot_fn!(raw, 4usize, SetPrivateDataFn);
    let set_private_data_interface = slot_fn!(raw, 5usize, SetPrivateDataInterfaceFn);
    let set_name = slot_fn!(raw, 6usize, SetNameFn);

    let guid = IID_ID3D12OBJECT;
    let mut data_size = 0x1234_5678u32;
    let mut data_buf = [0xA5u8; 16];
    let data_before = data_buf;
    let name_buf = [0x0041u16; 8];
    let name_before = name_buf;

    assert_eq!(
        unsafe {
            get_private_data(
                std::ptr::null_mut(),
                &guid,
                &mut data_size,
                data_buf.as_mut_ptr().cast(),
            )
        },
        E_NOTIMPL
    );
    assert_eq!(data_size, 0x1234_5678);
    assert_eq!(data_buf, data_before);

    assert_eq!(
        unsafe { get_private_data(qp, std::ptr::null(), &mut data_size, std::ptr::null_mut()) },
        E_NOTIMPL
    );
    assert_eq!(data_size, 0x1234_5678);

    assert_eq!(
        unsafe {
            set_private_data(
                std::ptr::null_mut(),
                &guid,
                u32::MAX,
                data_buf.as_ptr().cast(),
            )
        },
        S_OK
    );
    assert_eq!(
        unsafe {
            set_private_data(
                qp,
                0xDEAD_BEEFusize as *const GUID,
                16,
                data_buf.as_ptr().cast(),
            )
        },
        S_OK
    );
    assert_eq!(
        unsafe {
            set_private_data_interface(std::ptr::null_mut(), &guid, data_buf.as_ptr().cast())
        },
        S_OK
    );
    assert_eq!(
        unsafe {
            set_private_data_interface(qp, 0xDEAD_BEEFusize as *const GUID, std::ptr::null())
        },
        S_OK
    );
    assert_eq!(
        unsafe { set_name(std::ptr::null_mut(), name_buf.as_ptr()) },
        S_OK
    );
    assert_eq!(
        unsafe { set_name(qp, 0xDEAD_BEEFusize as *const u16) },
        S_OK
    );
    assert_eq!(data_buf, data_before);
    assert_eq!(name_buf, name_before);
    assert_eq!(data_size, 0x1234_5678);
}

#[test]
fn queue_get_device_stub_validates_out_pointer() {
    let _queue_lock = lock_queue_test();
    let queue = create_test_queue();
    let qp = queue.as_void_ptr();
    let raw = unsafe { *(qp as *const *const usize) };

    type GetDeviceFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    );
    let get_device = slot_fn!(raw, 7usize, GetDeviceFn);

    assert_eq!(
        unsafe { get_device(qp, 0xDEAD_BEEFusize as *const GUID, std::ptr::null_mut(),) },
        E_NOTIMPL
    );

    let mut out: *mut c_void = 0x1234usize as *mut c_void;
    assert_eq!(
        unsafe {
            get_device(
                std::ptr::null_mut(),
                0xDEAD_BEEFusize as *const GUID,
                &mut out,
            )
        },
        E_NOTIMPL
    );
    assert!(out.is_null());

    let mut out2: *mut c_void = 0x5678usize as *mut c_void;
    assert_eq!(
        unsafe { get_device(qp, &IID_ID3D12OBJECT, &mut out2) },
        E_NOTIMPL
    );
    assert!(out2.is_null());

    let mut storage = [0xA5A5_A5A5_A5A5_A5A5u64; 8];
    let storage_before = storage;
    let misaligned = unsafe { storage.as_mut_ptr().cast::<u8>().add(1) } as *mut *mut c_void;
    assert_eq!(
        unsafe { get_device(qp, &IID_ID3D12OBJECT, misaligned) },
        E_INVALIDARG
    );
    assert_eq!(storage, storage_before);

    let sentinel_misaligned = 0xDEAD_BEEFusize as *mut *mut c_void;
    assert_eq!(
        unsafe { get_device(qp, &IID_ID3D12OBJECT, sentinel_misaligned) },
        E_INVALIDARG
    );
}

#[test]
fn queue_void_noops_ignore_arguments() {
    let _queue_lock = lock_queue_test();
    let queue = create_test_queue();
    let qp = queue.as_void_ptr();
    let raw = unsafe { *(qp as *const *const usize) };

    type UpdateTileMappingsFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            *const c_void,
            *const c_void,
            *mut c_void,
            u32,
            *const c_void,
            *const c_void,
            *const c_void,
            u32,
        )
    );
    type CopyTileMappingsFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *mut c_void,
            *const c_void,
            *const c_void,
            u32,
        )
    );
    type MarkerEventFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32));
    type EndEventFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void));

    let update = slot_fn!(raw, 8usize, UpdateTileMappingsFn);
    let copy = slot_fn!(raw, 9usize, CopyTileMappingsFn);
    let set_marker = slot_fn!(raw, 11usize, MarkerEventFn);
    let begin_event = slot_fn!(raw, 12usize, MarkerEventFn);
    let end_event = slot_fn!(raw, 13usize, EndEventFn);

    let mut guard = [0xA5u8; 32];
    let guard_before = guard;
    let guard_ptr = guard.as_mut_ptr().cast::<c_void>();
    let sentinel = 0xDEAD_BEEFusize as *mut c_void;
    let sentinel_const = sentinel as *const c_void;

    unsafe {
        update(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            0,
        );
        copy(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            0,
        );
        set_marker(std::ptr::null_mut(), 0, std::ptr::null(), 0);
        begin_event(std::ptr::null_mut(), 0, std::ptr::null(), 0);
        end_event(std::ptr::null_mut());
    }

    unsafe {
        update(
            qp,
            sentinel,
            u32::MAX,
            guard_ptr,
            guard_ptr,
            sentinel,
            u32::MAX,
            guard_ptr,
            guard_ptr,
            guard_ptr,
            u32::MAX,
        );
        update(
            sentinel,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            0,
        );
        copy(
            qp,
            sentinel,
            guard_ptr,
            sentinel,
            guard_ptr,
            guard_ptr,
            u32::MAX,
        );
        copy(
            sentinel,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            u32::MAX,
        );
        set_marker(qp, u32::MAX, sentinel_const, u32::MAX);
        begin_event(qp, u32::MAX, guard_ptr, u32::MAX);
        end_event(qp);
        end_event(sentinel);
    }

    assert_eq!(guard, guard_before);
}

#[test]
fn queue_timestamp_frequency_and_clock_calibration() {
    let _queue_lock = lock_queue_test();
    let queue = create_test_queue();
    let qp = queue.as_void_ptr();
    let raw = unsafe { *(qp as *const *const usize) };

    type GetTimestampFrequencyFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u64) -> HRESULT);
    type GetClockCalibrationFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> HRESULT);
    let get_frequency = slot_fn!(raw, 16usize, GetTimestampFrequencyFn);
    let get_calibration = slot_fn!(raw, 17usize, GetClockCalibrationFn);

    assert_eq!(QUEUE_TIMESTAMP_FREQUENCY_HZ, 1_000_000_000);

    assert_eq!(
        unsafe { get_frequency(qp, std::ptr::null_mut()) },
        E_INVALIDARG
    );
    let mut storage = [0xA5A5_A5A5_A5A5_A5A5u64; 4];
    let storage_before = storage;
    let misaligned = unsafe { storage.as_mut_ptr().cast::<u8>().add(1) } as *mut u64;
    assert_eq!(unsafe { get_frequency(qp, misaligned) }, E_INVALIDARG);
    assert_eq!(storage, storage_before);

    #[repr(C, align(8))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct GuardedU64 {
        before: u64,
        value: u64,
        after: u64,
    }

    let mut first = GuardedU64 {
        before: 0x1111_2222_3333_4444,
        value: 0xAAAA_BBBB_CCCC_DDDD,
        after: 0x5555_6666_7777_8888,
    };
    assert_eq!(
        unsafe { get_frequency(std::ptr::null_mut(), &mut first.value) },
        S_OK
    );
    assert_eq!(first.value, QUEUE_TIMESTAMP_FREQUENCY_HZ);
    assert_eq!(first.before, 0x1111_2222_3333_4444);
    assert_eq!(first.after, 0x5555_6666_7777_8888);

    let mut via_queue = GuardedU64 {
        before: 1,
        value: 2,
        after: 3,
    };
    assert_eq!(unsafe { get_frequency(qp, &mut via_queue.value) }, S_OK);
    assert_eq!(via_queue.value, QUEUE_TIMESTAMP_FREQUENCY_HZ);
    assert_eq!(via_queue.before, 1);
    assert_eq!(via_queue.after, 3);

    let mut gpu = GuardedU64 {
        before: 0xA1,
        value: 0xB1,
        after: 0xC1,
    };
    let mut cpu = GuardedU64 {
        before: 0xA2,
        value: 0xB2,
        after: 0xC2,
    };
    let gpu_before = gpu;
    let cpu_before = cpu;
    assert_eq!(
        unsafe { get_calibration(qp, std::ptr::null_mut(), &mut cpu.value) },
        E_INVALIDARG
    );
    assert_eq!(gpu, gpu_before);
    assert_eq!(cpu, cpu_before);
    assert_eq!(
        unsafe { get_calibration(qp, &mut gpu.value, std::ptr::null_mut()) },
        E_INVALIDARG
    );
    assert_eq!(gpu, gpu_before);
    assert_eq!(cpu, cpu_before);

    let mut cal_storage = [0xA5A5_A5A5_A5A5_A5A5u64; 4];
    let cal_storage_before = cal_storage;
    let cal_misaligned = unsafe { cal_storage.as_mut_ptr().cast::<u8>().add(1) } as *mut u64;
    assert_eq!(
        unsafe { get_calibration(qp, cal_misaligned, &mut cpu.value) },
        E_INVALIDARG
    );
    assert_eq!(cpu, cpu_before);
    let mut gpu_mis = gpu;
    assert_eq!(
        unsafe { get_calibration(qp, &mut gpu_mis.value, cal_misaligned) },
        E_INVALIDARG
    );
    assert_eq!(gpu_mis, gpu);
    assert_eq!(cal_storage, cal_storage_before);

    let mut cal1_gpu = GuardedU64 {
        before: 0x11,
        value: 0x22,
        after: 0x33,
    };
    let mut cal1_cpu = GuardedU64 {
        before: 0x44,
        value: 0x55,
        after: 0x66,
    };
    assert_eq!(
        unsafe { get_calibration(qp, &mut cal1_gpu.value, &mut cal1_cpu.value) },
        S_OK
    );
    assert_eq!(cal1_gpu.value, cal1_cpu.value);
    assert_eq!(cal1_gpu.before, 0x11);
    assert_eq!(cal1_gpu.after, 0x33);
    assert_eq!(cal1_cpu.before, 0x44);
    assert_eq!(cal1_cpu.after, 0x66);

    let mut cal2_gpu = GuardedU64 {
        before: 7,
        value: 8,
        after: 9,
    };
    let mut cal2_cpu = GuardedU64 {
        before: 10,
        value: 11,
        after: 12,
    };
    assert_eq!(
        unsafe { get_calibration(qp, &mut cal2_gpu.value, &mut cal2_cpu.value) },
        S_OK
    );
    assert_eq!(cal2_gpu.value, cal2_cpu.value);
    assert_eq!(cal2_gpu.before, 7);
    assert_eq!(cal2_gpu.after, 9);
    assert_eq!(cal2_cpu.before, 10);
    assert_eq!(cal2_cpu.after, 12);
    assert!(cal2_gpu.value >= cal1_gpu.value);
    assert!(cal2_cpu.value >= cal1_cpu.value);

    let mut null_this_gpu = GuardedU64 {
        before: 1,
        value: 2,
        after: 3,
    };
    let mut null_this_cpu = GuardedU64 {
        before: 4,
        value: 5,
        after: 6,
    };
    assert_eq!(
        unsafe {
            get_calibration(
                std::ptr::null_mut(),
                &mut null_this_gpu.value,
                &mut null_this_cpu.value,
            )
        },
        S_OK
    );
    assert_eq!(null_this_gpu.value, null_this_cpu.value);
}

#[test]
fn queue_discovery_tail_is_safe_e_notimpl() {
    let _queue_lock = lock_queue_test();
    let queue = create_test_queue();
    let qp = queue.as_void_ptr();
    let raw = unsafe { *(qp as *const *const usize) };

    let q_obj = unsafe { &*(qp as *const ID3D12CommandQueue) };
    let q_vt = unsafe { &*q_obj.vtbl };

    type TailFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);
    let mut guard = [0xA5u8; 32];
    let guard_before = guard;
    let guard_ptr = guard.as_mut_ptr();
    let guard_arg = guard_ptr as usize;
    let sentinel_this = 0xDEAD_BEEFusize as *mut c_void;

    for index in 0..XBOX_QUEUE_EXT_SLOT_COUNT {
        let slot = XBOX_QUEUE_EXT_BASE_SLOT as usize + index;
        let ptr = unsafe { *raw.add(slot) };
        assert_ne!(ptr, 0, "discovery slot {slot} is null");
        assert_eq!(ptr, q_vt.xbox_discovery.slot_addr(index));
        let tail = slot_fn!(raw, slot, TailFn);

        if index == XBOX_QUEUE_PRESENT_X_DISCOVERY_INDEX {
            // Slot 32 is bound to PresentX and rejects invalid `this` / parameters without
            // dereferencing `guard`.
            assert_eq!(unsafe { tail(std::ptr::null_mut(), 0, 0, 0) }, E_INVALIDARG);
            assert_eq!(
                unsafe {
                    tail(
                        sentinel_this,
                        usize::MAX,
                        usize::MAX - 1,
                        0x7FFF_FFFF_FFFF_FFFF,
                    )
                },
                E_INVALIDARG
            );
            assert_eq!(unsafe { tail(qp, 1, 0, 0) }, E_INVALIDARG);
            assert_eq!(
                unsafe { tail(guard_ptr.cast::<c_void>(), guard_arg, guard_arg, guard_arg) },
                E_INVALIDARG
            );
            continue;
        }

        assert_eq!(unsafe { tail(std::ptr::null_mut(), 0, 0, 0) }, E_NOTIMPL);
        assert_eq!(
            unsafe {
                tail(
                    sentinel_this,
                    usize::MAX,
                    usize::MAX - 1,
                    0x7FFF_FFFF_FFFF_FFFF,
                )
            },
            E_NOTIMPL
        );
        assert_eq!(unsafe { tail(qp, 1, 2, 3) }, E_NOTIMPL);
        assert_eq!(
            unsafe { tail(guard_ptr.cast::<c_void>(), guard_arg, guard_arg, guard_arg) },
            E_NOTIMPL
        );
    }
    assert_eq!(guard, guard_before);
}

#[test]
fn queue_trace_child_mode() {
    if std::env::var_os("NYXIA_QUEUE_TRACE_CHILD_MODE").is_none() {
        return;
    }
    let _queue_lock = lock_queue_test();

    let queue = create_test_queue();
    let qp = queue.as_void_ptr();
    let raw = unsafe { *(qp as *const *const usize) };
    type TailFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);

    // Invoke every discovery slot once with deterministic arguments; repeat slot 19 to
    // verify first-hit suppression. Slot 32 is bound to PresentX (a1=96 is out of range,
    // so p_plane_params is never dereferenced), while the other 31 slots trace E_NOTIMPL.
    for index in 0..XBOX_QUEUE_EXT_SLOT_COUNT {
        let slot = XBOX_QUEUE_EXT_BASE_SLOT as usize + index;
        let tail = slot_fn!(raw, slot, TailFn);
        let a1 = slot * 3;
        let a2 = slot * 5;
        let a3 = slot * 7;
        if index == XBOX_QUEUE_PRESENT_X_DISCOVERY_INDEX {
            assert_eq!(unsafe { tail(qp, a1, a2, a3) }, E_INVALIDARG);
            continue;
        }
        assert_eq!(unsafe { tail(qp, a1, a2, a3) }, E_NOTIMPL);
        if index == 0 {
            assert_eq!(unsafe { tail(qp, 0xDEAD, 0xBEEF, 0xCAFE) }, E_NOTIMPL);
        }
    }
    println!("QUEUE_TRACE_CHILD_RAN");
}

#[test]
fn queue_discovery_trace_child_process_first_hit_and_disabled() {
    let exe = std::env::current_exe().expect("current test executable");
    let child_test = "queue_trace_child_mode";

    let enabled = Command::new(&exe)
        .args(["--exact", child_test, "--nocapture", "--test-threads=1"])
        .env("NYXIA_QUEUE_TRACE_CHILD_MODE", "1")
        .env("NYXIA_TRACE_D3D12", "1")
        .output()
        .expect("spawn trace-enabled child");
    let enabled_text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&enabled.stdout),
        String::from_utf8_lossy(&enabled.stderr)
    );
    assert!(
        enabled.status.success(),
        "trace-enabled child failed:\n{enabled_text}"
    );
    assert!(enabled_text.contains("QUEUE_TRACE_CHILD_RAN"));
    assert_eq!(
        enabled_text.matches("ID3D12CommandQueue.ext_slot[").count(),
        XBOX_QUEUE_EXT_SLOT_COUNT - 1
    );
    for slot in (XBOX_QUEUE_EXT_BASE_SLOT as usize)
        ..(XBOX_QUEUE_EXT_BASE_SLOT as usize + XBOX_QUEUE_EXT_SLOT_COUNT)
    {
        let marker = format!("ID3D12CommandQueue.ext_slot[{slot}]");
        if slot == XBOX_QUEUE_PRESENT_X_SLOT as usize {
            assert_eq!(
                enabled_text.matches(&marker).count(),
                0,
                "slot 32 is PresentX and must not emit generic ext_slot trace"
            );
            let px_marker = "ID3D12CommandQueue::PresentX";
            assert_eq!(
                enabled_text.matches(px_marker).count(),
                1,
                "expected one PresentX trace line"
            );
            let px_line = enabled_text
                .lines()
                .find(|line| line.contains(px_marker))
                .expect("PresentX trace line present");
            assert!(
                px_line.contains("plane_count=96, token=0, resource_count=0"),
                "PresentX trace line missing expected fields: {px_line}"
            );
            assert!(
                px_line.contains("-> hr=0x80070057 (E_INVALIDARG)"),
                "PresentX trace line missing HRESULT: {px_line}"
            );
            assert!(
                !px_line.contains("this=0x"),
                "PresentX trace line must not log raw pointer addresses: {px_line}"
            );
            continue;
        }
        assert_eq!(
            enabled_text.matches(&marker).count(),
            1,
            "expected exactly one first-hit trace line for slot {slot}"
        );
        let line = enabled_text
            .lines()
            .find(|line| line.contains(&marker))
            .expect("slot trace line present");
        let expected_args = format!("a1={:#x}, a2={:#x}, a3={:#x}", slot * 3, slot * 5, slot * 7);
        assert!(
            line.contains(&format!("{marker} (this=0x")),
            "slot {slot} trace line missing pointer prefix: {line}"
        );
        assert!(
            line.contains(&expected_args),
            "slot {slot} trace line missing arguments: {line}"
        );
        assert!(
            line.contains("-> hr=0x80004001 (E_NOTIMPL)"),
            "slot {slot} trace line missing HRESULT: {line}"
        );
    }
    assert!(
        !enabled_text.contains("a1=0xdead"),
        "repeated discovery hit must not emit a second trace line"
    );

    let disabled = Command::new(&exe)
        .args(["--exact", child_test, "--nocapture", "--test-threads=1"])
        .env("NYXIA_QUEUE_TRACE_CHILD_MODE", "1")
        .env_remove("NYXIA_TRACE_D3D12")
        .output()
        .expect("spawn trace-disabled child");
    let disabled_text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&disabled.stdout),
        String::from_utf8_lossy(&disabled.stderr)
    );
    assert!(
        disabled.status.success(),
        "trace-disabled child failed:\n{disabled_text}"
    );
    assert!(disabled_text.contains("QUEUE_TRACE_CHILD_RAN"));
    assert!(!disabled_text.contains("ID3D12CommandQueue.ext_slot["));
    assert!(!disabled_text.contains("ID3D12CommandQueue::PresentX"));
}

fn create_xbox_test_queue(desc: D3D12_COMMAND_QUEUE_DESC) -> ComPtr<ID3D12CommandQueue> {
    new_command_queue_for_origin(
        Arc::new(MockHost::new()),
        Arc::new(UploadTracker::default()),
        desc,
        DeviceOrigin::Xbox,
    )
}

#[test]
fn xbox_queue_vtable_layout_and_discovery_bindings() {
    let _queue_lock = lock_queue_test();
    assert_eq!(XBOX_QUEUE_SIGNAL_SLOT, 16);
    assert_eq!(XBOX_QUEUE_WAIT_SLOT, 17);
    assert_eq!(XBOX_QUEUE_GET_TIMESTAMP_FREQUENCY_SLOT, 18);
    assert_eq!(XBOX_QUEUE_GET_CLOCK_CALIBRATION_SLOT, 19);
    assert_eq!(XBOX_QUEUE_GET_CLOCK_CALIBRATION_DISCOVERY_INDEX, 0);
    assert_eq!(XBOX_QUEUE_GET_DESC_SLOT, 20);
    assert_eq!(XBOX_QUEUE_GET_DESC_DISCOVERY_INDEX, 1);
    assert_eq!(XBOX_QUEUE_SUSPEND_X_SLOT, 23);
    assert_eq!(XBOX_QUEUE_SUSPEND_X_DISCOVERY_INDEX, 4);
    assert_eq!(XBOX_QUEUE_RESUME_X_SLOT, 24);
    assert_eq!(XBOX_QUEUE_RESUME_X_DISCOVERY_INDEX, 5);
    assert_eq!(XBOX_QUEUE_PRESENT_X_SLOT, 32);
    assert_eq!(XBOX_QUEUE_PRESENT_X_DISCOVERY_INDEX, 13);
    assert_eq!(XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_SLOT, 35);
    assert_eq!(XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_DISCOVERY_INDEX, 16);

    let queue = create_xbox_test_queue(non_default_desc());
    assert_eq!(queue.state.device_origin, DeviceOrigin::Xbox);
    let qp = queue.as_void_ptr();
    let q_vt = unsafe { &*queue.vtbl };
    let raw = unsafe { *(qp as *const *const usize) };
    let built_xbox = discovery_vtbl_xbox();
    let win_queue = create_test_queue();
    let win_raw = unsafe { *(win_queue.as_void_ptr() as *const *const usize) };

    for slot in 0..(PUBLIC_QUEUE_SLOT_COUNT as usize + XBOX_QUEUE_EXT_SLOT_COUNT) {
        assert_ne!(
            unsafe { *raw.add(slot) },
            0,
            "xbox slot {slot} must be non-null"
        );
    }

    // Slots 0..=15 match Windows-origin.
    for slot in 0..16usize {
        assert_eq!(unsafe { *raw.add(slot) }, unsafe { *win_raw.add(slot) });
    }

    // Shifted Xbox slots match the Windows handlers at their new offsets.
    assert_eq!(unsafe { *raw.add(16) }, unsafe { *win_raw.add(14) });
    assert_eq!(unsafe { *raw.add(17) }, unsafe { *win_raw.add(15) });
    assert_eq!(unsafe { *raw.add(18) }, unsafe { *win_raw.add(16) });
    assert_eq!(unsafe { *raw.add(19) }, unsafe { *win_raw.add(17) });
    assert_eq!(unsafe { *raw.add(20) }, unsafe { *win_raw.add(18) });
    assert_eq!(unsafe { *raw.add(32) }, unsafe { *win_raw.add(32) });

    // Xbox slots 16, 17, and 35 are distinct from Windows slots 16, 17, and 35.
    assert_ne!(unsafe { *raw.add(16) }, unsafe { *win_raw.add(16) });
    assert_ne!(unsafe { *raw.add(17) }, unsafe { *win_raw.add(17) });
    assert_ne!(unsafe { *raw.add(35) }, unsafe { *win_raw.add(35) });

    // Discovery tail matches `discovery_vtbl_xbox()`.
    for index in 0..XBOX_QUEUE_EXT_SLOT_COUNT {
        let slot = XBOX_QUEUE_EXT_BASE_SLOT as usize + index;
        assert_eq!(
            unsafe { *raw.add(slot) },
            q_vt.xbox_discovery.slot_addr(index)
        );
        assert_eq!(unsafe { *raw.add(slot) }, built_xbox.slot_addr(index));
    }
}

#[test]
fn xbox_queue_slot18_writes_only_eight_bytes_preserving_adjacent_sentinel() {
    let _queue_lock = lock_queue_test();
    let queue = create_xbox_test_queue(non_default_desc());
    let qp = queue.as_void_ptr();
    let raw = unsafe { *(qp as *const *const usize) };
    let header_before = unsafe { *(qp as *const usize) };

    type GetTimestampFrequencyFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u64) -> HRESULT);
    let get_freq = slot_fn!(raw, 18usize, GetTimestampFrequencyFn);

    let mut out = [0u64, 0xDEAD_BEEF_CAFE_BABE];
    assert_eq!(unsafe { get_freq(qp, out.as_mut_ptr()) }, S_OK);
    assert_eq!(out[0], QUEUE_TIMESTAMP_FREQUENCY_HZ);
    assert_eq!(
        out[1], 0xDEAD_BEEF_CAFE_BABE,
        "slot 18 must write only 8 bytes on Xbox-origin queue"
    );
    assert_eq!(unsafe { *(qp as *const usize) }, header_before);
    assert_eq!(queue.ref_count(), 1);

    // Null and misaligned output pointers are rejected with E_INVALIDARG.
    assert_eq!(unsafe { get_freq(qp, std::ptr::null_mut()) }, E_INVALIDARG);
    let mut storage = [0xA5A5_A5A5_A5A5_A5A5u64; 4];
    let storage_before = storage;
    let misaligned = unsafe { storage.as_mut_ptr().cast::<u8>().add(1) } as *mut u64;
    assert_eq!(unsafe { get_freq(qp, misaligned) }, E_INVALIDARG);
    assert_eq!(storage, storage_before);
}

#[test]
fn xbox_queue_slot19_clock_calibration_writes_both_timestamps() {
    let _queue_lock = lock_queue_test();
    let queue = create_xbox_test_queue(non_default_desc());
    let qp = queue.as_void_ptr();
    let raw = unsafe { *(qp as *const *const usize) };

    type GetClockCalibrationFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> HRESULT);
    let get_cal = slot_fn!(raw, 19usize, GetClockCalibrationFn);

    let mut gpu1 = 0x1111_1111_1111_1111u64;
    let mut cpu1 = 0x2222_2222_2222_2222u64;
    assert_eq!(unsafe { get_cal(qp, &mut gpu1, &mut cpu1) }, S_OK);
    assert_eq!(gpu1, cpu1);
    assert_ne!(gpu1, 0x1111_1111_1111_1111u64);

    let mut gpu2 = 0u64;
    let mut cpu2 = 0u64;
    assert_eq!(unsafe { get_cal(qp, &mut gpu2, &mut cpu2) }, S_OK);
    assert_eq!(gpu2, cpu2);
    assert!(gpu2 >= gpu1);

    assert_eq!(
        unsafe { get_cal(qp, std::ptr::null_mut(), &mut cpu2) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { get_cal(qp, &mut gpu2, std::ptr::null_mut()) },
        E_INVALIDARG
    );
}

#[test]
fn xbox_queue_slot20_get_desc_dual_convention_sret_and_refusals() {
    let _queue_lock = lock_queue_test();
    let desc = non_default_desc();
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let tracker = Arc::new(UploadTracker::default());
    let queue = new_command_queue_for_origin(
        Arc::clone(&host),
        Arc::clone(&tracker),
        desc,
        DeviceOrigin::Xbox,
    );
    let queue2 = new_command_queue_for_origin(
        host,
        tracker,
        D3D12_COMMAND_QUEUE_DESC {
            ty: 2,
            priority: 100,
            flags: 1,
            node_mask: 0x3,
        },
        DeviceOrigin::Xbox,
    );
    let qp = queue.as_void_ptr();
    let qp2 = queue2.as_void_ptr();
    let raw = unsafe { *(qp as *const *const usize) };
    let header_before = unsafe { *(qp as *const usize) };
    let header2_before = unsafe { *(qp2 as *const usize) };

    type GetDescFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void) -> *mut D3D12_COMMAND_QUEUE_DESC
    );
    let get_desc = slot_fn!(raw, 20usize, GetDescFn);

    let sentinel = D3D12_COMMAND_QUEUE_DESC {
        ty: 0x5A5A_5A5A,
        priority: -1,
        flags: 0xA5A5_A5A5,
        node_mask: 0xDEAD_BEEF,
    };

    // MSVC convention: (this, out).
    let mut out_msvc = sentinel;
    let ret = unsafe { get_desc(qp, std::ptr::from_mut(&mut out_msvc).cast()) };
    assert_eq!(ret, std::ptr::from_mut(&mut out_msvc));
    assert_eq!(out_msvc, desc);
    assert_eq!(unsafe { *(qp as *const usize) }, header_before);
    assert_eq!(queue.ref_count(), 1);

    // sret-first convention: (out, this).
    let mut out_sret = sentinel;
    let ret = unsafe { get_desc(std::ptr::from_mut(&mut out_sret).cast(), qp) };
    assert_eq!(ret, std::ptr::from_mut(&mut out_sret));
    assert_eq!(out_sret, desc);
    assert_eq!(unsafe { *(qp as *const usize) }, header_before);
    assert_eq!(queue.ref_count(), 1);

    // Refusals: null, misaligned, self-alias, two live queues, dropped queue.
    let mut untouched = sentinel;
    assert!(
        unsafe {
            get_desc(
                std::ptr::null_mut(),
                std::ptr::from_mut(&mut untouched).cast(),
            )
        }
        .is_null()
    );
    assert_eq!(untouched, sentinel);
    assert!(unsafe { get_desc(qp, std::ptr::null_mut()) }.is_null());
    let mut buf = [0xA5u8; size_of::<D3D12_COMMAND_QUEUE_DESC>() + 8];
    let misaligned = unsafe { buf.as_mut_ptr().add(1) };
    assert!(unsafe { get_desc(qp, misaligned.cast()) }.is_null());
    assert!(buf.iter().all(|&b| b == 0xA5));
    assert!(unsafe { get_desc(qp, qp) }.is_null());
    assert!(unsafe { get_desc(qp, qp2) }.is_null());
    assert_eq!(unsafe { *(qp as *const usize) }, header_before);
    assert_eq!(unsafe { *(qp2 as *const usize) }, header2_before);
    drop(queue2);
    assert!(unsafe { get_desc(qp2, std::ptr::from_mut(&mut untouched).cast()) }.is_null());
    assert_eq!(untouched, sentinel);
}

#[test]
fn xbox_queue_unbound_tail_returns_notimpl_safely() {
    let _queue_lock = lock_queue_test();
    let queue = create_xbox_test_queue(non_default_desc());
    let qp = queue.as_void_ptr();
    let raw = unsafe { *(qp as *const *const usize) };
    type TailFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);

    let mut guard = [0xA5u8; 32];
    let guard_before = guard;
    let guard_arg = guard.as_mut_ptr() as usize;
    let bogus_this = 0xDEAD_BEEFusize as *mut c_void;

    for slot in [
        21usize, 22, 25, 26, 27, 28, 29, 30, 33, 34, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
        47, 48, 49, 50,
    ] {
        let f = slot_fn!(raw, slot, TailFn);
        assert_eq!(
            unsafe { f(std::ptr::null_mut(), 0, 0, 0) },
            E_NOTIMPL,
            "xbox slot {slot} must return E_NOTIMPL on null this"
        );
        assert_eq!(
            unsafe { f(bogus_this, guard_arg, guard_arg, guard_arg) },
            E_NOTIMPL,
            "xbox slot {slot} must not dereference bogus this or args"
        );
        assert_eq!(
            unsafe { f(qp, guard_arg, 0xDEAD_BEEF, usize::MAX) },
            E_NOTIMPL,
            "xbox slot {slot} must return E_NOTIMPL on live queue"
        );
    }
    assert_eq!(guard, guard_before);
}

#[test]
fn xbox_queue_suspend_x_and_resume_x_validate_active_queue() {
    let _queue_lock = lock_queue_test();
    let queue = create_xbox_test_queue(non_default_desc());
    let qp = queue.as_void_ptr();
    let raw = unsafe { *(qp as *const *const usize) };
    type TailFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);

    let suspend_x = slot_fn!(raw, 23usize, TailFn);
    let resume_x = slot_fn!(raw, 24usize, TailFn);
    let bogus = 0xDEAD_BEEFusize as *mut c_void;

    assert!(is_active_queue(qp));
    assert_eq!(unsafe { suspend_x(qp, 0, 0, 0) }, S_OK);
    assert_eq!(unsafe { suspend_x(qp, 0x1234, 0, 0) }, S_OK);
    assert_eq!(unsafe { resume_x(qp, 0, 0, 0) }, S_OK);

    assert_eq!(
        unsafe { suspend_x(std::ptr::null_mut(), 0, 0, 0) },
        E_INVALIDARG
    );
    assert_eq!(unsafe { suspend_x(bogus, 0, 0, 0) }, E_INVALIDARG);
    assert_eq!(
        unsafe { resume_x(std::ptr::null_mut(), 0, 0, 0) },
        E_INVALIDARG
    );
    assert_eq!(unsafe { resume_x(bogus, 0, 0, 0) }, E_INVALIDARG);

    drop(queue);
    assert!(!is_active_queue(qp));
    assert_eq!(unsafe { suspend_x(qp, 0, 0, 0) }, E_INVALIDARG);
    assert_eq!(unsafe { resume_x(qp, 0, 0, 0) }, E_INVALIDARG);
}

#[test]
fn xbox_queue_signal_and_wait_slots_16_17() {
    let _queue_lock = lock_queue_test();
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(Arc::clone(&host));
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let queue = new_command_queue_for_origin(
        host,
        Arc::new(UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
        DeviceOrigin::Xbox,
    );
    let qp = queue.as_void_ptr();
    let q_raw = unsafe { *(qp as *const *const usize) };

    let mut fence_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_fence)(
                dp,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr,
            )
        },
        S_OK
    );
    assert!(!fence_ptr.is_null());

    type SignalWaitFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT);
    type GetCompletedValueFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64);
    let signal = slot_fn!(q_raw, XBOX_QUEUE_SIGNAL_SLOT as usize, SignalWaitFn);
    let wait = slot_fn!(q_raw, XBOX_QUEUE_WAIT_SLOT as usize, SignalWaitFn);
    let fence_raw = unsafe { *(fence_ptr as *const *const usize) };
    let get_completed = slot_fn!(fence_raw, 8usize, GetCompletedValueFn);

    // Reject null queue or null fence with E_INVALIDARG.
    assert_eq!(
        unsafe { signal(std::ptr::null_mut(), fence_ptr, 1) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { wait(std::ptr::null_mut(), fence_ptr, 1) },
        E_INVALIDARG
    );
    assert_eq!(unsafe { signal(qp, std::ptr::null_mut(), 1) }, E_INVALIDARG);
    assert_eq!(unsafe { wait(qp, std::ptr::null_mut(), 1) }, E_INVALIDARG);
    assert_eq!(unsafe { get_completed(fence_ptr) }, 0);

    // Live fence advances via slot 16 Signal and waits succeed via slot 17 Wait.
    assert_eq!(unsafe { signal(qp, fence_ptr, 5) }, S_OK);
    assert_eq!(unsafe { get_completed(fence_ptr) }, 5);
    assert_eq!(unsafe { wait(qp, fence_ptr, 5) }, S_OK);

    assert_eq!(unsafe { signal(qp, fence_ptr, 42) }, S_OK);
    assert_eq!(unsafe { get_completed(fence_ptr) }, 42);
    assert_eq!(unsafe { wait(qp, fence_ptr, 42) }, S_OK);

    assert_eq!(unsafe { com_release(fence_ptr) }, 0);
}

#[test]
fn xbox_queue_execute_command_lists_x_slot_35() {
    let _queue_lock = lock_queue_test();
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(Arc::clone(&host));
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let queue = new_command_queue_for_origin(
        host,
        Arc::new(UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
        DeviceOrigin::Xbox,
    );
    let qp = queue.as_void_ptr();
    let q_raw = unsafe { *(qp as *const *const usize) };

    type ExecuteCommandListsXFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void, u64, u32) -> HRESULT
    );
    type SignalWaitFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT);
    type GetCompletedValueFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64);
    let exec_x = slot_fn!(
        q_raw,
        XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_SLOT as usize,
        ExecuteCommandListsXFn
    );
    let signal = slot_fn!(q_raw, XBOX_QUEUE_SIGNAL_SLOT as usize, SignalWaitFn);
    let wait = slot_fn!(q_raw, XBOX_QUEUE_WAIT_SLOT as usize, SignalWaitFn);

    let bogus = 0xDEAD_BEEFusize as *mut c_void;
    assert_eq!(
        unsafe { exec_x(std::ptr::null_mut(), 0, std::ptr::null(), 1, 0) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { exec_x(bogus, 0, std::ptr::null(), 2, 0) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { exec_x(qp, 1, std::ptr::null(), 3, 0x1) },
        E_INVALIDARG
    );

    // Zero command lists with null array is a valid no-op returning S_OK.
    assert_eq!(unsafe { exec_x(qp, 0, std::ptr::null(), 4, 0) }, S_OK);

    let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            )
        },
        S_OK
    );
    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let cl_vt = unsafe { &*(*(cl_ptr as *const ID3D12GraphicsCommandList)).vtbl };
    assert_eq!(unsafe { (cl_vt.close)(cl_ptr) }, S_OK);

    let mut fence_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_fence)(
                dp,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr,
            )
        },
        S_OK
    );
    let fence_raw = unsafe { *(fence_ptr as *const *const usize) };
    let get_completed = slot_fn!(fence_raw, 8usize, GetCompletedValueFn);

    let before = snapshot_gpu_execution_milestones();
    let lists = [cl_ptr];
    assert_eq!(unsafe { exec_x(qp, 1, lists.as_ptr(), 77, 0x3) }, S_OK);
    let after = snapshot_gpu_execution_milestones();
    assert!(
        after.command_list_submissions > before.command_list_submissions,
        "ExecuteCommandListsX must record a command list submission"
    );
    assert!(
        after.completed_gpu_submissions > before.completed_gpu_submissions,
        "ExecuteCommandListsX must record a completed GPU submission on MockHost"
    );

    assert_eq!(unsafe { signal(qp, fence_ptr, 11) }, S_OK);
    assert_eq!(unsafe { get_completed(fence_ptr) }, 11);
    assert_eq!(unsafe { wait(qp, fence_ptr, 11) }, S_OK);

    assert_eq!(unsafe { com_release(fence_ptr) }, 0);
    assert_eq!(unsafe { com_release(cl_ptr) }, 0);
    assert_eq!(unsafe { com_release(alloc_ptr) }, 0);

    // Dropping unregisters the queue; slot 35 rejects the stale pointer safely.
    drop(queue);
    assert!(!is_active_queue(qp));
    assert_eq!(
        unsafe { exec_x(qp, 0, std::ptr::null(), 8, 0) },
        E_INVALIDARG
    );
}

#[test]
fn xbox_queue_execute_command_lists_x_trace_child_mode() {
    if std::env::var_os("NYXIA_XBOX_EXEC_X_TRACE_CHILD_MODE").is_none() {
        return;
    }
    let _queue_lock = lock_queue_test();

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(Arc::clone(&host));
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let queue = new_command_queue_for_origin(
        host,
        Arc::new(UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
        DeviceOrigin::Xbox,
    );
    let qp = queue.as_void_ptr();
    let q_raw = unsafe { *(qp as *const *const usize) };

    type ExecuteCommandListsXFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void, u64, u32) -> HRESULT
    );
    let exec_x = slot_fn!(
        q_raw,
        XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_SLOT as usize,
        ExecuteCommandListsXFn
    );

    let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            )
        },
        S_OK
    );
    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let cl_vt = unsafe { &*(*(cl_ptr as *const ID3D12GraphicsCommandList)).vtbl };
    assert_eq!(unsafe { (cl_vt.close)(cl_ptr) }, S_OK);

    let before_zero = snapshot_gpu_execution_milestones();
    assert_eq!(unsafe { exec_x(qp, 0, std::ptr::null(), 10, 0x1) }, S_OK);
    let after_zero = snapshot_gpu_execution_milestones();
    assert_eq!(
        after_zero.command_list_submissions,
        before_zero.command_list_submissions
    );
    assert_eq!(
        after_zero.completed_gpu_submissions,
        before_zero.completed_gpu_submissions
    );

    assert_eq!(
        unsafe { exec_x(qp, 1, std::ptr::null(), 20, 0x2) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { exec_x(std::ptr::null_mut(), 0, std::ptr::null(), 30, 0x3) },
        E_INVALIDARG
    );

    let lists = [cl_ptr];
    let before_one = snapshot_gpu_execution_milestones();
    assert_eq!(unsafe { exec_x(qp, 1, lists.as_ptr(), 40, 0x4) }, S_OK);
    let after_one = snapshot_gpu_execution_milestones();
    assert_eq!(
        after_one.command_list_submissions - before_one.command_list_submissions,
        1
    );
    assert_eq!(
        after_one.completed_gpu_submissions - before_one.completed_gpu_submissions,
        1
    );

    assert_eq!(unsafe { com_release(cl_ptr) }, 0);
    assert_eq!(unsafe { com_release(alloc_ptr) }, 0);
    println!("XBOX_EXEC_X_TRACE_CHILD_RAN");
}

#[test]
fn xbox_queue_execute_command_lists_x_trace_child_process() {
    let exe = std::env::current_exe().expect("current test executable");
    let child_test = "xbox_queue_execute_command_lists_x_trace_child_mode";

    let enabled = Command::new(&exe)
        .args(["--exact", child_test, "--nocapture", "--test-threads=1"])
        .env("NYXIA_XBOX_EXEC_X_TRACE_CHILD_MODE", "1")
        .env("NYXIA_TRACE_D3D12", "1")
        .output()
        .expect("spawn trace-enabled child");
    let enabled_text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&enabled.stdout),
        String::from_utf8_lossy(&enabled.stderr)
    );
    assert!(
        enabled.status.success(),
        "trace-enabled child failed:\n{enabled_text}"
    );
    assert!(enabled_text.contains("XBOX_EXEC_X_TRACE_CHILD_RAN"));
    for expected in [
        "ID3D12CommandQueue::ExecuteCommandListsX(slot=35, count=0, token=10, flags=0x1) -> hr=0x00000000 (S_OK)",
        "ID3D12CommandQueue::ExecuteCommandListsX(slot=35, count=1, token=20, flags=0x2) -> hr=0x80070057 (E_INVALIDARG)",
        "ID3D12CommandQueue::ExecuteCommandListsX(slot=35, count=0, token=30, flags=0x3) -> hr=0x80070057 (E_INVALIDARG)",
        "ID3D12CommandQueue::ExecuteCommandListsX(slot=35, count=1, token=40, flags=0x4) -> hr=0x00000000 (S_OK)",
    ] {
        assert!(
            enabled_text.contains(expected),
            "missing expected trace line '{expected}' in:\n{enabled_text}"
        );
    }
    for line in enabled_text
        .lines()
        .filter(|l| l.contains("ExecuteCommandListsX"))
    {
        assert!(
            !line.contains("this=0x"),
            "ExecuteCommandListsX trace line must not log raw pointer addresses: {line}"
        );
    }

    let disabled = Command::new(&exe)
        .args(["--exact", child_test, "--nocapture", "--test-threads=1"])
        .env("NYXIA_XBOX_EXEC_X_TRACE_CHILD_MODE", "1")
        .env_remove("NYXIA_TRACE_D3D12")
        .output()
        .expect("spawn trace-disabled child");
    let disabled_text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&disabled.stdout),
        String::from_utf8_lossy(&disabled.stderr)
    );
    assert!(
        disabled.status.success(),
        "trace-disabled child failed:\n{disabled_text}"
    );
    assert!(disabled_text.contains("XBOX_EXEC_X_TRACE_CHILD_RAN"));
    assert!(!disabled_text.contains("ExecuteCommandListsX"));
}

#[test]
fn windows_queue_slots_16_17_35_remain_unchanged() {
    let _queue_lock = lock_queue_test();
    let queue = create_test_queue();
    assert_eq!(queue.state.device_origin, DeviceOrigin::Windows);
    let qp = queue.as_void_ptr();
    let raw = unsafe { *(qp as *const *const usize) };

    type GetTimestampFrequencyFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u64) -> HRESULT);
    type GetClockCalibrationFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> HRESULT);
    type TailFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);

    let get_freq = slot_fn!(raw, 16usize, GetTimestampFrequencyFn);
    let get_cal = slot_fn!(raw, 17usize, GetClockCalibrationFn);
    let slot35 = slot_fn!(raw, 35usize, TailFn);

    let mut out = [0u64, 0xDEAD_BEEF_CAFE_BABE];
    assert_eq!(unsafe { get_freq(qp, out.as_mut_ptr()) }, S_OK);
    assert_eq!(out[0], QUEUE_TIMESTAMP_FREQUENCY_HZ);
    assert_eq!(out[1], 0xDEAD_BEEF_CAFE_BABE);

    let mut gpu = 0u64;
    let mut cpu = 0u64;
    assert_eq!(unsafe { get_cal(qp, &mut gpu, &mut cpu) }, S_OK);
    assert_eq!(gpu, cpu);

    assert_eq!(unsafe { slot35(std::ptr::null_mut(), 0, 0, 0) }, E_NOTIMPL);
    assert_eq!(
        unsafe { slot35(0xDEAD_BEEFusize as *mut c_void, 1, 2, 3) },
        E_NOTIMPL
    );
    assert_eq!(unsafe { slot35(qp, 1, 0, 0) }, E_NOTIMPL);
}

#[test]
fn device_create_command_queue_selects_vtable_by_origin() {
    let _queue_lock = lock_queue_test();
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();
    let desc = non_default_desc();
    type GetTimestampFrequencyFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u64) -> HRESULT);
    type CreateQueueFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_COMMAND_QUEUE_DESC,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    );
    type CreateQueueXFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    );

    // Windows-origin device: CreateCommandQueue (slot 8) returns Windows-origin queue
    // (slot 16 = GetTimestampFrequency writing 8 bytes).
    {
        let mut dp: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                win64_d3d12_create_device(
                    std::ptr::null_mut(),
                    0xB000,
                    &IID_ID3D12DEVICE11,
                    &mut dp,
                )
            },
            S_OK
        );
        let dev_raw = unsafe { *(dp as *const *const usize) };
        let create_q = slot_fn!(dev_raw, 8usize, CreateQueueFn);
        let mut qp: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { create_q(dp, &desc, &IID_ID3D12COMMAND_QUEUE, &mut qp) },
            S_OK
        );
        let q_obj = unsafe { &*(qp as *const ID3D12CommandQueue) };
        assert_eq!(q_obj.state.device_origin, DeviceOrigin::Windows);
        let raw = unsafe { *(qp as *const *const usize) };
        let get_freq_slot16 = slot_fn!(raw, 16usize, GetTimestampFrequencyFn);
        let mut out = [0u64, 0xDEAD_BEEF_CAFE_BABE];
        assert_eq!(unsafe { get_freq_slot16(qp, out.as_mut_ptr()) }, S_OK);
        assert_eq!(out[0], QUEUE_TIMESTAMP_FREQUENCY_HZ);
        assert_eq!(out[1], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(unsafe { com_release(qp) }, 0);
        assert_eq!(unsafe { com_release(dp) }, 0);
    }

    // Xbox-origin device: CreateCommandQueue (slot 8) and CreateCommandQueueX (slot 48) both
    // return Xbox-origin queues (slot 18 = GetTimestampFrequency writing only 8 bytes).
    {
        let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
        let mut dp: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                win64_d3d12_xbox_create_device(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &riid,
                    &mut dp,
                )
            },
            S_OK
        );
        let dev_raw = unsafe { *(dp as *const *const usize) };
        let create_q = slot_fn!(dev_raw, 8usize, CreateQueueFn);

        let mut q8: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { create_q(dp, &desc, &IID_ID3D12COMMAND_QUEUE, &mut q8) },
            S_OK
        );
        let q8_obj = unsafe { &*(q8 as *const ID3D12CommandQueue) };
        assert_eq!(q8_obj.state.device_origin, DeviceOrigin::Xbox);
        let raw8 = unsafe { *(q8 as *const *const usize) };
        let get_freq_slot18 = slot_fn!(raw8, 18usize, GetTimestampFrequencyFn);
        let mut out8 = [0u64, 0xDEAD_BEEF_CAFE_BABE];
        assert_eq!(unsafe { get_freq_slot18(q8, out8.as_mut_ptr()) }, S_OK);
        assert_eq!(out8[0], QUEUE_TIMESTAMP_FREQUENCY_HZ);
        assert_eq!(out8[1], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(unsafe { com_release(q8) }, 0);

        let create_q_x = slot_fn!(dev_raw, 48usize, CreateQueueXFn);
        let mut q48: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                create_q_x(
                    dp,
                    std::ptr::from_ref(&desc).cast(),
                    &IID_ID3D12COMMAND_QUEUE,
                    &mut q48,
                )
            },
            S_OK
        );
        let q48_obj = unsafe { &*(q48 as *const ID3D12CommandQueue) };
        assert_eq!(q48_obj.state.device_origin, DeviceOrigin::Xbox);
        let raw48 = unsafe { *(q48 as *const *const usize) };
        let get_freq_slot18_x = slot_fn!(raw48, 18usize, GetTimestampFrequencyFn);
        let mut out48 = [0u64, 0xDEAD_BEEF_CAFE_BABE];
        assert_eq!(unsafe { get_freq_slot18_x(q48, out48.as_mut_ptr()) }, S_OK);
        assert_eq!(out48[0], QUEUE_TIMESTAMP_FREQUENCY_HZ);
        assert_eq!(out48[1], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(unsafe { com_release(q48) }, 0);
        assert_eq!(unsafe { com_release(dp) }, 0);
    }
}
