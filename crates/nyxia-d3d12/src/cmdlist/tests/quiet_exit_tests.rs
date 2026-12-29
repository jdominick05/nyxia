//! `Reset` of a list whose retire wait a closed session refuses during a quiet exit.

use std::process::Command;
use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;

use crate::SessionHostGpu;
use crate::cmdlist::{BufferAddressRegistry, new_command_list};
use crate::com::{E_FAIL, S_OK};
use crate::dxgi::FrameSink;
use crate::exports::D3D12RuntimeContext;
use crate::heap::DescriptorRegistry;
use crate::types::D3D12_COMMAND_LIST_TYPE_COMPUTE;

const CHILD_ENV: &str = "NYXIA_QUIET_EXIT_RESET_CHILD";

/// Runs in a child process: it binds the process-wide runtime context, which other tests read.
#[test]
fn refused_retire_wait_child() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    let session = Arc::new(SessionHostGpu::new(Arc::new(MockHost::new())));
    let host: Arc<dyn HostGpu> = session.clone();
    let sink = Arc::new(FrameSink::new());
    let _context = D3D12RuntimeContext::new(Arc::clone(&host), Arc::clone(&sink), None).enter();
    let list = new_command_list(
        host,
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        std::ptr::null_mut(),
    )
    .expect("create command list");
    // SAFETY: `list` is a live command list for both calls; it ignores the allocator.
    let reset = || unsafe {
        ((*list.vtbl).reset)(
            list.as_void_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    // SAFETY: As above.
    assert_eq!(unsafe { ((*list.vtbl).close)(list.as_void_ptr()) }, S_OK);
    list.state
        .inject_rt_timestamp_submitted_without_tickets_for_test(0);
    session.shutdown_quiesce(false);

    sink.request_stop();
    assert_eq!(reset(), E_FAIL, "a plain stop keeps the list and fails");
    assert_eq!(list.state.recorded_rt_timestamps_len_for_test(), 1);

    sink.request_exit();
    assert_eq!(reset(), S_OK);
    assert_eq!(list.state.recorded_rt_timestamps_len_for_test(), 0);
    assert_eq!(reset(), S_OK);
    println!("QUIET_EXIT_RESET_CHILD_RAN");
}

#[test]
fn a_refused_retire_wait_still_resets_the_list_during_a_quiet_exit() {
    let output = Command::new(std::env::current_exe().expect("current test executable"))
        .args([
            "--exact",
            "cmdlist::tests::quiet_exit_tests::refused_retire_wait_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, "1")
        .output()
        .expect("spawn child test");
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && text.contains("QUIET_EXIT_RESET_CHILD_RAN"),
        "child failed:\n{text}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
