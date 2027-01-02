use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Duration;

use nyxia_hle::kernel::abi::{
    win64_sleep, win64_wait_for_multiple_objects, win64_wait_for_single_object,
};
use nyxia_hle::kernel::{GuestWaitObserver, KernelContext, WAIT_TIMEOUT, set_guest_wait_observer};
use nyxia_os::{HostClock, default_memory};
use nyxia_vfs::LooseDirVfs;

static ENTER_COUNT: AtomicU64 = AtomicU64::new(0);
static EXIT_COUNT: AtomicU64 = AtomicU64::new(0);
static LAST_TOKEN: AtomicUsize = AtomicUsize::new(0);
static LAST_HANDLE_LEN: AtomicUsize = AtomicUsize::new(usize::MAX);
static OBSERVER_LOCK: Mutex<()> = Mutex::new(());

fn install_test_observer() {
    set_guest_wait_observer(GuestWaitObserver {
        on_enter: |handles| {
            let token = ENTER_COUNT.fetch_add(1, Ordering::SeqCst) as usize + 1;
            LAST_HANDLE_LEN.store(handles.len(), Ordering::SeqCst);
            Some(token)
        },
        on_exit: |token| {
            EXIT_COUNT.fetch_add(1, Ordering::SeqCst);
            LAST_TOKEN.store(token, Ordering::SeqCst);
        },
    });
}

#[derive(Default)]
struct RecordingClock {
    sleeps: Mutex<Vec<Duration>>,
    observed_strong: Mutex<Vec<usize>>,
    ctx: OnceLock<Weak<KernelContext>>,
}

impl HostClock for RecordingClock {
    fn now_ticks(&self) -> u64 {
        1
    }

    fn frequency_hz(&self) -> u64 {
        1_000_000
    }

    fn sleep(&self, duration: Duration) {
        if let Some(weak) = self.ctx.get() {
            self.observed_strong
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(weak.strong_count());
        }
        self.sleeps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(duration);
    }
}

fn make_ctx(clock: Arc<RecordingClock>) -> (Arc<KernelContext>, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "nyxia-hle-wait-observer-{}-{}",
        std::process::id(),
        ENTER_COUNT.load(Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), clock);
    (ctx, dir)
}

#[test]
fn guest_wait_observer_skips_zero_duration_and_observes_blocking_waits() {
    let _guard = OBSERVER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    install_test_observer();

    let clock = Arc::new(RecordingClock::default());
    let (ctx, dir) = make_ctx(Arc::clone(&clock));
    let _ = clock.ctx.set(Arc::downgrade(&ctx));
    let _ctx_guard = KernelContext::enter(&ctx);
    let expected_strong = Arc::strong_count(&ctx);
    let event = ctx.create_event(true, false);

    ENTER_COUNT.store(0, Ordering::SeqCst);
    EXIT_COUNT.store(0, Ordering::SeqCst);
    LAST_TOKEN.store(0, Ordering::SeqCst);
    LAST_HANDLE_LEN.store(usize::MAX, Ordering::SeqCst);

    // Zero-duration Sleep(0) must skip the observer but still forward Duration::ZERO to HostClock.
    win64_sleep(0);
    assert_eq!(ENTER_COUNT.load(Ordering::SeqCst), 0);
    assert_eq!(EXIT_COUNT.load(Ordering::SeqCst), 0);
    assert_eq!(
        *clock.sleeps.lock().unwrap(),
        vec![Duration::ZERO],
        "Sleep(0) must still invoke HostClock::sleep(Duration::ZERO)"
    );

    // Zero-timeout waits must skip the observer.
    assert_eq!(win64_wait_for_single_object(event, 0), WAIT_TIMEOUT);
    let handles = [event, event];
    assert_eq!(
        unsafe { win64_wait_for_multiple_objects(handles.len() as u32, handles.as_ptr(), 0, 0) },
        WAIT_TIMEOUT
    );
    let val = 7u32;
    let cmp = 7u32;
    assert!(!unsafe {
        ctx.wait_on_address(
            (&val as *const u32).cast::<u8>(),
            (&cmp as *const u32).cast::<u8>(),
            4,
            0,
        )
    });
    assert_eq!(ENTER_COUNT.load(Ordering::SeqCst), 0);
    assert_eq!(EXIT_COUNT.load(Ordering::SeqCst), 0);

    // Blocking Sleep(1) must invoke enter and exit with the matching token and empty handles.
    win64_sleep(1);
    assert_eq!(ENTER_COUNT.load(Ordering::SeqCst), 1);
    assert_eq!(EXIT_COUNT.load(Ordering::SeqCst), 1);
    assert_eq!(LAST_TOKEN.load(Ordering::SeqCst), 1);
    assert_eq!(LAST_HANDLE_LEN.load(Ordering::SeqCst), 0);
    assert_eq!(
        *clock.sleeps.lock().unwrap(),
        vec![Duration::ZERO, Duration::from_millis(1)]
    );

    // Blocking WaitForSingleObject(..., 1) must invoke enter and exit with one handle.
    assert_eq!(win64_wait_for_single_object(event, 1), WAIT_TIMEOUT);
    assert_eq!(ENTER_COUNT.load(Ordering::SeqCst), 2);
    assert_eq!(EXIT_COUNT.load(Ordering::SeqCst), 2);
    assert_eq!(LAST_TOKEN.load(Ordering::SeqCst), 2);
    assert_eq!(LAST_HANDLE_LEN.load(Ordering::SeqCst), 1);

    // Blocking WaitForMultipleObjects(..., 1) must invoke enter and exit with both handles.
    assert_eq!(
        unsafe { win64_wait_for_multiple_objects(handles.len() as u32, handles.as_ptr(), 0, 1) },
        WAIT_TIMEOUT
    );
    assert_eq!(ENTER_COUNT.load(Ordering::SeqCst), 3);
    assert_eq!(EXIT_COUNT.load(Ordering::SeqCst), 3);
    assert_eq!(LAST_TOKEN.load(Ordering::SeqCst), 3);
    assert_eq!(LAST_HANDLE_LEN.load(Ordering::SeqCst), 2);

    // Inside HostClock::sleep, KernelContext's strong count must not have been bumped by Arc::clone.
    assert_eq!(
        *clock.observed_strong.lock().unwrap(),
        vec![expected_strong, expected_strong],
        "win64_sleep must borrow KernelContext without cloning its Arc"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
