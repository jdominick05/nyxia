//! The staging reaper submits without its state lock, and still in the order of its tickets.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use gantry_host_api::command::CommandListKind;
use gantry_host_api::{BufferId, CommandListId, FenceId, HostGpu};

use super::{RecordingHost, RecordingState};
use crate::resource::XboxTextureStagingReaper;

struct Upload {
    cmd: CommandListId,
    staging: BufferId,
    capacity: u64,
}

struct Scene {
    state: Arc<Mutex<RecordingState>>,
    host: Arc<dyn HostGpu>,
    reaper: XboxTextureStagingReaper,
    fence: FenceId,
}

fn scene() -> Scene {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let reaper = XboxTextureStagingReaper::new_shared(Some(Arc::downgrade(&host)));
    let fence = reaper
        .ensure_fence_and_reap(&host)
        .expect("fence")
        .expect("open");
    Scene {
        state,
        host,
        reaper,
        fence,
    }
}

impl Scene {
    fn upload(&self) -> Upload {
        let (staging, capacity) = self
            .reaper
            .acquire_staging_buffer(self.host.as_ref(), 256)
            .expect("staging");
        let cmd = self
            .host
            .create_command_list(CommandListKind::Graphics)
            .expect("list");
        self.host.begin_command_list(cmd).expect("begin");
        self.host.end_command_list(cmd).expect("end");
        Upload {
            cmd,
            staging,
            capacity,
        }
    }

    fn submit(&self, upload: &Upload) -> Option<u64> {
        self.reaper
            .submit_staging(
                self.host.as_ref(),
                self.fence,
                upload.cmd,
                upload.staging,
                upload.capacity,
            )
            .expect("submit")
    }

    fn arrived(&self) -> Vec<u64> {
        let st = self.state.lock().unwrap();
        st.submit_log
            .iter()
            .filter_map(|(_, value)| *value)
            .collect()
    }

    fn wait_for_arrivals(&self, count: usize) {
        let start = Instant::now();
        while self.arrived().len() < count {
            assert!(start.elapsed() < Duration::from_secs(5), "timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

#[test]
fn staging_buffers_are_taken_and_reaped_while_a_submission_is_in_the_queue() {
    let scene = scene();
    let (first, second) = (scene.upload(), scene.upload());
    let hold = Arc::new(Mutex::new(()));
    scene.state.lock().unwrap().submit_hold = Some(Arc::clone(&hold));
    let drained = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let held = hold.lock().unwrap();
        scope.spawn(|| assert_eq!(scene.submit(&first), Some(1)));
        scene.wait_for_arrivals(1);

        let (done, finished) = mpsc::channel();
        let scene_ref = &scene;
        scope.spawn(move || {
            scene_ref.reaper.reap_completed();
            assert_eq!(scene_ref.reaper.pending_staging_count(), 0);
            let _ = scene_ref.upload();
            done.send(()).unwrap();
        });
        let waited = finished.recv_timeout(Duration::from_secs(5));

        // A later ticket does not reach the queue before this one, and a drain waits for both.
        scope.spawn(|| assert_eq!(scene.submit(&second), Some(2)));
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(scene.arrived(), [1]);
        scope.spawn(|| {
            assert!(scene.reaper.reap_and_wait_all(scene.host.as_ref()));
            drained.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(Duration::from_millis(50));
        assert!(!drained.load(Ordering::SeqCst));
        drop(held);
        waited.expect("taking and reaping waited for the submission");
    });
    assert_eq!(scene.arrived(), [1, 2]);
}

#[test]
fn destroying_the_reaper_waits_for_the_submission_in_the_queue() {
    let scene = scene();
    let upload = scene.upload();
    let hold = Arc::new(Mutex::new(()));
    scene.state.lock().unwrap().submit_hold = Some(Arc::clone(&hold));
    let drained = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let held = hold.lock().unwrap();
        scope.spawn(|| assert_eq!(scene.submit(&upload), Some(1)));
        scene.wait_for_arrivals(1);
        scope.spawn(|| {
            assert!(scene.reaper.drain_and_destroy(scene.host.as_ref()));
            drained.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(Duration::from_millis(50));
        assert!(!drained.load(Ordering::SeqCst));
        assert!(scene.state.lock().unwrap().destroyed_fences.is_empty());
        drop(held);
    });
    let st = scene.state.lock().unwrap();
    assert_eq!(st.destroyed_fences, [scene.fence]);
    assert!(st.destroyed_buffers.contains(&upload.staging));
}
