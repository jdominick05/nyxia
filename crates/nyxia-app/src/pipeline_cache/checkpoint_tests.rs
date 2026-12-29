use std::fs;
use std::sync::atomic::{AtomicU64, AtomicUsize};

use super::*;
use crate::pipeline_cache::{PipelineCacheSaver, load_pipeline_cache_bytes};

/// A host and an OS that the test drives.
#[derive(Default)]
struct Host {
    misses: AtomicU64,
    duration_ns: AtomicU64,
    fetches: AtomicUsize,
    clean: AtomicBool,
    demand_busy: AtomicBool,
    device_lost: AtomicBool,
    avail_ram: AtomicU64,
    write_fails: AtomicBool,
}

impl Host {
    fn compile(&self, seconds: u64) {
        self.misses.fetch_add(1, Ordering::SeqCst);
        self.duration_ns
            .fetch_add(seconds * 1_000_000_000, Ordering::SeqCst);
        self.clean.store(false, Ordering::SeqCst);
    }
}

struct Fixture {
    host: Arc<Host>,
    checkpointer: Checkpointer,
    path: std::path::PathBuf,
    log: Arc<Mutex<Vec<String>>>,
    start: Instant,
}

impl Fixture {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "nyxia-pipeline-checkpoint-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("vk_cache.bin");
        fs::write(&path, b"old cache").unwrap();
        let host = Arc::new(Host::default());
        host.avail_ram.store(64 << 30, Ordering::SeqCst);
        host.clean.store(true, Ordering::SeqCst);
        let (a, b, c, d, e, f) = (
            Arc::clone(&host),
            Arc::clone(&host),
            Arc::clone(&host),
            Arc::clone(&host),
            Arc::clone(&host),
            Arc::clone(&host),
        );
        let sources = CheckpointSources {
            sample: Box::new(move || CompileSample {
                misses: a.misses.load(Ordering::SeqCst),
                duration_ns: a.duration_ns.load(Ordering::SeqCst),
            }),
            dirty: Box::new(move || !b.clean.load(Ordering::SeqCst)),
            fetch: Box::new(move || {
                c.fetches.fetch_add(1, Ordering::SeqCst);
                c.clean.store(true, Ordering::SeqCst);
                Ok(b"new cache with more in it".to_vec())
            }),
            demand_busy: Box::new(move || d.demand_busy.load(Ordering::SeqCst)),
            device_lost: Box::new(move || e.device_lost.load(Ordering::SeqCst)),
            headroom: Box::new(move || Some((f.avail_ram.load(Ordering::SeqCst), None))),
        };
        let (target, writer) = (path.clone(), Arc::clone(&host));
        let persist = Box::new(move |bytes: &[u8]| {
            !writer.write_fails.load(Ordering::SeqCst)
                && crate::pipeline_cache::save_pipeline_cache_atomic(&target, bytes).is_ok()
        });
        let log = Arc::new(Mutex::new(Vec::new()));
        let lines = Arc::clone(&log);
        let start = Instant::now();
        let checkpointer = Checkpointer::new(
            sources,
            persist,
            1 << 20,
            move |line| lines.lock().unwrap().push(line.to_string()),
            start,
        );
        Self {
            host,
            checkpointer,
            path,
            log,
            start,
        }
    }

    fn poll_at(&mut self, seconds: u64) -> Poll {
        self.checkpointer
            .poll(self.start + Duration::from_secs(seconds))
    }

    fn file(&self) -> Vec<u8> {
        load_pipeline_cache_bytes(&self.path).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(self.path.parent().unwrap());
    }
}

#[test]
fn a_save_needs_both_new_compile_time_and_the_interval() {
    let mut f = Fixture::new("due");
    // Cache hits alone are not new compile time.
    f.host
        .duration_ns
        .fetch_add(60_000_000_000, Ordering::SeqCst);
    assert_eq!(f.poll_at(200), Poll::NotDue);

    f.host.compile(9);
    assert_eq!(f.poll_at(202), Poll::NotDue);
    f.host.compile(2);
    assert_eq!(f.poll_at(204), Poll::Saved);
    assert_eq!(f.file(), b"new cache with more in it");

    f.host.compile(30);
    assert_eq!(f.poll_at(204 + 119), Poll::NotDue);
    assert_eq!(f.poll_at(204 + 120), Poll::Saved);
    let stats = *f.checkpointer.stats().lock().unwrap();
    assert_eq!(stats.saves, 2);
    assert_eq!(stats.protected_compile_ms, 41_000);
    assert!(
        f.log
            .lock()
            .unwrap()
            .iter()
            .any(|line| { line.starts_with("[nyxia-app] pipeline_cache checkpoint bytes=25 ") })
    );
}

#[test]
fn a_due_save_that_does_not_happen_says_why_once() {
    let mut f = Fixture::new("why");
    f.host.compile(3);
    assert_eq!(f.poll_at(60), Poll::NotDue);
    assert!(f.log.lock().unwrap().is_empty());
    assert_eq!(f.poll_at(120), Poll::NotDue);
    assert_eq!(f.poll_at(122), Poll::NotDue);
    assert_eq!(
        f.log.lock().unwrap().as_slice(),
        [
            "[nyxia-app] pipeline_cache checkpoint waiting=too_little_new_compile_time \
          new_compile_ms=3000"
        ]
    );
}

#[test]
fn a_guest_wait_and_short_memory_put_the_save_off() {
    let mut f = Fixture::new("put-off");
    f.host.compile(20);
    f.host.demand_busy.store(true, Ordering::SeqCst);
    assert_eq!(f.poll_at(200), Poll::GuestWaits);
    f.host.demand_busy.store(false, Ordering::SeqCst);

    f.host.avail_ram.store(HEADROOM_BYTES, Ordering::SeqCst);
    assert_eq!(f.poll_at(202), Poll::LowMemory);
    assert_eq!(f.poll_at(204), Poll::LowMemory);
    assert_eq!(f.host.fetches.load(Ordering::SeqCst), 0);
    let put_off = |line: &&String| line.contains("put off");
    assert_eq!(
        f.log.lock().unwrap().iter().filter(put_off).count(),
        1,
        "said once"
    );
    assert_eq!(f.checkpointer.stats().lock().unwrap().put_off_low_memory, 1);
    assert_eq!(f.file(), b"old cache");

    // The next poll with enough memory saves; a put-off save does not wait for the interval.
    // Enough is 1.5 GiB beside the copy of the cache.
    f.host
        .avail_ram
        .store((3 << 29) + (1 << 20), Ordering::SeqCst);
    assert_eq!(f.poll_at(206), Poll::Saved);
}

#[test]
fn a_lost_device_is_never_saved() {
    let mut f = Fixture::new("device-lost");
    f.host.compile(20);
    f.host.device_lost.store(true, Ordering::SeqCst);
    assert_eq!(f.poll_at(200), Poll::DeviceLost);
    assert_eq!(f.host.fetches.load(Ordering::SeqCst), 0);
    assert_eq!(f.file(), b"old cache");
}

#[test]
fn a_write_that_fails_keeps_the_old_file_and_stays_unwritten() {
    let mut f = Fixture::new("write-fails");
    let unwritten = f.checkpointer.unwritten();
    f.host.compile(20);
    f.host.write_fails.store(true, Ordering::SeqCst);
    assert_eq!(f.poll_at(200), Poll::NotWritten);
    assert_eq!(f.file(), b"old cache");
    assert!(unwritten.load(Ordering::SeqCst));
    assert_eq!(f.poll_at(202), Poll::NotDue, "not again at once");

    // The host says clean since the fetch; the next save still writes.
    f.host.write_fails.store(false, Ordering::SeqCst);
    assert_eq!(f.poll_at(320), Poll::Saved);
    assert!(!unwritten.load(Ordering::SeqCst));
}

#[test]
fn a_killed_write_leaves_the_old_file_and_its_temporary_is_removed_later() {
    let f = Fixture::new("killed");
    let dir = f.path.parent().unwrap();
    // What a kill between create and rename leaves behind.
    let half = dir.join(".vk_cache.bin.tmp-1");
    let other = dir.join(".other.bin.tmp-1");
    fs::write(&half, b"new ca").unwrap();
    fs::write(&other, b"not ours").unwrap();
    assert_eq!(f.file(), b"old cache");

    remove_stale_temps(&f.path, SystemTime::now());
    assert!(half.exists(), "a write may still be running");
    remove_stale_temps(&f.path, SystemTime::now() + STALE_TEMP_AGE * 2);
    assert!(!half.exists());
    assert!(other.exists());
    assert_eq!(f.file(), b"old cache");
}

#[test]
fn the_thread_stops_when_it_is_dropped() {
    let f = Fixture::new("thread");
    let path = f.path.clone();
    let host = Arc::clone(&f.host);
    let checkpointer = Checkpointer::new(
        CheckpointSources {
            sample: Box::new(CompileSample::default),
            dirty: Box::new(|| false),
            fetch: Box::new(|| Ok(Vec::new())),
            demand_busy: Box::new(|| false),
            device_lost: Box::new(|| false),
            headroom: Box::new(|| None),
        },
        Box::new(|_: &[u8]| false),
        0,
        |_| {},
        Instant::now(),
    );
    drop(CheckpointThread::spawn(checkpointer));
    assert_eq!(load_pipeline_cache_bytes(&path).unwrap(), b"old cache");
    assert_eq!(host.fetches.load(Ordering::SeqCst), 0);
}

#[test]
fn the_save_at_the_end_is_unchanged_without_checkpoints() {
    let f = Fixture::new("end");
    let mut saver = PipelineCacheSaver::with_fetcher(
        f.path.clone(),
        || Ok(b"saved at the end".to_vec()),
        |_| {},
    );
    assert!(saver.checkpoint_stats().is_none());
    saver.save_once();
    assert_eq!(f.file(), b"saved at the end");
}
