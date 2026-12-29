//! Fences and command lists after a requested exit has closed the session: they have no frame
//! sink of their own and read the process-wide runtime context, so this runs in its own binary.

use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;
use nyxia_d3d12::SessionHostGpu;
use nyxia_d3d12::cmdlist::{BufferAddressRegistry, ID3D12GraphicsCommandList, new_command_list};
use nyxia_d3d12::com::{E_FAIL, S_OK};
use nyxia_d3d12::dxgi::FrameSink;
use nyxia_d3d12::exports::D3D12RuntimeContext;
use nyxia_d3d12::fence::new_fence;
use nyxia_d3d12::heap::DescriptorRegistry;
use nyxia_d3d12::types::D3D12_COMMAND_LIST_TYPE_DIRECT;
use std::ffi::c_void;

/// Record one command (a UAV barrier on nothing), so that the list takes its host list.
fn open_host_list(list: *mut c_void) {
    let barrier = nyxia_d3d12::types::D3D12_RESOURCE_BARRIER::uav(std::ptr::null_mut());
    // SAFETY: A live command list and one valid barrier.
    unsafe {
        let vtbl = (*list.cast::<ID3D12GraphicsCommandList>()).vtbl;
        ((*vtbl).resource_barrier)(list, 1, &barrier);
    }
}

#[test]
fn closed_session_calls_fail_only_without_an_exit_request() {
    let session = Arc::new(SessionHostGpu::new(Arc::new(MockHost::new())));
    let host: Arc<dyn HostGpu> = session.clone();
    let sink = Arc::new(FrameSink::new());
    let _context = D3D12RuntimeContext::new(Arc::clone(&host), Arc::clone(&sink), None).enter();
    let id = host.create_fence(0).expect("create fence");
    let fence = new_fence(Arc::clone(&host), id, 0, None);
    // SAFETY: `fence` is a live fence object for every call below.
    let signal = |value| unsafe { ((*fence.vtbl).signal)(fence.as_void_ptr(), value) };
    // SAFETY: As above.
    let completed = || unsafe { ((*fence.vtbl).get_completed_value)(fence.as_void_ptr()) };
    let list = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create command list");
    // SAFETY: `list` is a live command list for every call below.
    let close = || unsafe { ((*list.vtbl).close)(list.as_void_ptr()) };
    // SAFETY: As above; this list ignores the allocator.
    let reset = || unsafe {
        ((*list.vtbl).reset)(
            list.as_void_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    host.signal_fence(id, 3).expect("the GPU reaches 3");
    assert_eq!(completed(), 3);

    sink.request_stop();
    session.shutdown_quiesce(false);
    assert_eq!(signal(3), E_FAIL);
    // A list asks the host for its list at the first command, and reports the refusal at Close.
    open_host_list(list.as_void_ptr());
    assert_eq!(close(), E_FAIL);

    sink.request_exit();
    assert_eq!(signal(3), S_OK);
    // The last value the guest saw, not the CPU shadow of zero.
    assert_eq!(completed(), 3);
    for _frame in 0..2 {
        assert_eq!(reset(), S_OK);
        open_host_list(list.as_void_ptr());
        assert_eq!(close(), S_OK);
    }
}

#[test]
fn present_age_is_none_until_the_new_sessions_first_present() {
    nyxia_d3d12::frame_cost::begin_session();
    nyxia_d3d12::trace::record_presented_frame();
    assert!(nyxia_d3d12::trace::ms_since_last_present().is_some());

    nyxia_d3d12::frame_cost::begin_session();
    assert_eq!(nyxia_d3d12::trace::ms_since_last_present(), None);
    nyxia_d3d12::trace::record_presented_frame();
    assert!(nyxia_d3d12::trace::ms_since_last_present().is_some());
}
