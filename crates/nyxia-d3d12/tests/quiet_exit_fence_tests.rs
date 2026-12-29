//! Fences after a requested exit has closed the session: `ID3D12Fence` has no frame sink of its
//! own and reads the process-wide runtime context, so these tests run in their own binary.

use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;
use nyxia_d3d12::SessionHostGpu;
use nyxia_d3d12::com::{E_FAIL, S_OK};
use nyxia_d3d12::dxgi::FrameSink;
use nyxia_d3d12::exports::D3D12RuntimeContext;
use nyxia_d3d12::fence::new_fence;

#[test]
fn closed_session_fence_calls_fail_only_without_an_exit_request() {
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
    host.signal_fence(id, 3).expect("the GPU reaches 3");
    assert_eq!(completed(), 3);

    sink.request_stop();
    session.shutdown_quiesce(false);
    assert_eq!(signal(3), E_FAIL);

    sink.request_exit();
    assert_eq!(signal(3), S_OK);
    // The last value the guest saw, not the CPU shadow of zero.
    assert_eq!(completed(), 3);
}
