//! When title lists hold host lists.

use std::sync::Arc;

use gantry_host_api::command::{CommandListKind, ScissorRect, Viewport};
use gantry_host_api::mock::MockHost;
use gantry_host_api::{CommandListId, HostGpu};

use crate::cmdlist::{BufferAddressRegistry, ID3D12GraphicsCommandList, ReplayOp};
use crate::com::{ComPtr, S_OK};
use crate::types::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_BUNDLE, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_QUEUE_DESC,
};

fn new_list(
    host: &Arc<dyn HostGpu>,
    list_type: D3D12_COMMAND_LIST_TYPE,
) -> ComPtr<ID3D12GraphicsCommandList> {
    crate::cmdlist::new_command_list(
        Arc::clone(host),
        Arc::new(crate::heap::DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        list_type,
        std::ptr::null_mut(),
    )
    .expect("create list")
}

/// Host lists the recording holds.
fn held(list: &ID3D12GraphicsCommandList) -> usize {
    list.state.recording.lock().unwrap().host_list_ids().len()
}

fn close(list: &ComPtr<ID3D12GraphicsCommandList>) {
    // SAFETY: A live command list and its own vtable.
    let result = unsafe { ((*list.vtbl).close)(list.as_void_ptr()) };
    assert_eq!(result, S_OK);
}

fn open(list: &ID3D12GraphicsCommandList) -> CommandListId {
    let mut rec = list.state.recording.lock().unwrap();
    rec.active_segment_id_pinned(&*list.state.host)
        .expect("host list")
}

fn viewport() -> Viewport {
    Viewport {
        x: 0.0,
        y: 0.0,
        width: 8.0,
        height: 8.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }
}

#[test]
fn a_list_that_records_nothing_takes_no_host_list() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let list = new_list(&host, D3D12_COMMAND_LIST_TYPE_DIRECT);
    assert_eq!(held(&list), 0);
    {
        let mut rec = list.state.recording.lock().unwrap();
        assert!(rec.active_segment().is_none());
        assert_eq!(
            rec.segment_for_state(&*host, CommandListKind::Compute),
            None
        );
    }
    close(&list);
    assert_eq!(held(&list), 0);
    assert_eq!(list.state.collect_closed_segments(), Some(Vec::new()));
}

#[test]
fn the_first_command_takes_a_host_list_that_gets_the_state_set_before_it() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let list = new_list(&host, D3D12_COMMAND_LIST_TYPE_DIRECT);
    list.state.recording.lock().unwrap().viewports = vec![viewport()];
    let id = open(&list);
    assert_eq!(held(&list), 1);
    assert_eq!(open(&list), id);
    let rec = list.state.recording.lock().unwrap();
    assert!(
        rec.segments[0]
            .replay_ops
            .iter()
            .any(|op| matches!(op, ReplayOp::SetViewports(_)))
    );
}

#[test]
fn a_submitted_list_gives_its_host_list_back_and_runs_again() {
    let mock = Arc::new(MockHost::new());
    let host: Arc<dyn HostGpu> = mock.clone();
    let queue = crate::queue::new_command_queue(
        Arc::clone(&host),
        Arc::new(crate::resource::UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC::default(),
    );
    let list = new_list(&host, D3D12_COMMAND_LIST_TYPE_DIRECT);
    list.state.recording.lock().unwrap().viewports = vec![viewport()];
    let id = open(&list);
    close(&list);
    let lists = [list.as_void_ptr()];
    for run in 1..=2 {
        let before = mock.submissions();
        // SAFETY: A live queue, its own vtable and one live closed list.
        unsafe { ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr()) };
        assert!(mock.submissions() > before, "run {run}");
        assert_eq!(held(&list), 0, "run {run}");
    }
    // The id is dead on the host too.
    assert!(host.begin_command_list(id).is_err());
}

#[test]
fn a_bundle_gives_its_host_list_back_when_it_closes() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let list = new_list(&host, D3D12_COMMAND_LIST_TYPE_BUNDLE);
    let id = open(&list);
    close(&list);
    assert_eq!(held(&list), 0);
    assert!(host.begin_command_list(id).is_err());
}

#[test]
fn refused_state_on_a_list_without_a_host_list_is_counted() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let list = new_list(&host, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let empty = [ScissorRect {
        x: 0,
        y: 0,
        width: 0,
        height: 0,
    }];
    let flat = Viewport {
        height: 0.0,
        ..viewport()
    };
    assert!(super::refused_scissors(&empty));
    assert!(super::refused_viewports(&[flat]));
    assert!(!super::refused_viewports(&[viewport()]));
    // Other tests share the counter, so only its growth is checked.
    let before = super::title_host_lists().unchecked_refusals;
    list.state
        .recording
        .lock()
        .unwrap()
        .note_unchecked_state(true);
    assert!(super::title_host_lists().unchecked_refusals > before);
    assert_eq!(held(&list), 0);
}
