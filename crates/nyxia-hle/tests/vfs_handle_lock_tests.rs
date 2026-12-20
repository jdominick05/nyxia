use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use nyxia_hle::error::HleError;
use nyxia_hle::kernel::{FILE_BEGIN, FILE_CURRENT, FILE_END, GENERIC_READ, OPEN_EXISTING};
use nyxia_hle::{ExportRegistry, KernelContext};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::{
    LooseDirVfs, TitleVfs, VerifyReport, VfsDirEntry, VfsFileHandle, VfsMetadata, VfsResult,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-vfs-lock-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Wrapper over [`LooseDirVfs`] that runs an optional hook on every `read_at`.
struct HookedVfs {
    inner: LooseDirVfs,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    on_read: Box<dyn Fn(&VfsFileHandle, u64, usize) + Send + Sync>,
}

impl HookedVfs {
    fn new(
        dir: &Path,
        on_read: impl Fn(&VfsFileHandle, u64, usize) + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            inner: LooseDirVfs::open(dir).unwrap(),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
            on_read: Box::new(on_read),
        })
    }

    fn max_in_flight(&self) -> usize {
        self.max_in_flight.load(Ordering::Acquire)
    }
}

impl TitleVfs for HookedVfs {
    fn open(&self, path: &str) -> VfsResult<VfsFileHandle> {
        self.inner.open(path)
    }

    fn read_at(&self, handle: &VfsFileHandle, offset: u64, buf: &mut [u8]) -> VfsResult<usize> {
        let cur = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
        let mut prev = self.max_in_flight.load(Ordering::Acquire);
        while cur > prev {
            match self.max_in_flight.compare_exchange_weak(
                prev,
                cur,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => prev = actual,
            }
        }
        struct Dec<'a>(&'a AtomicUsize);
        impl Drop for Dec<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let _dec = Dec(&self.in_flight);
        (self.on_read)(handle, offset, buf.len());
        self.inner.read_at(handle, offset, buf)
    }

    fn stat(&self, path: &str) -> VfsResult<VfsMetadata> {
        self.inner.stat(path)
    }

    fn read_dir(&self, path: &str) -> VfsResult<Vec<VfsDirEntry>> {
        self.inner.read_dir(path)
    }

    fn verify(&self) -> VfsResult<VerifyReport> {
        self.inner.verify()
    }
}

/// Timeout-bounded barrier so concurrency tests fail fast instead of deadlocking.
struct TimedLatch {
    target: usize,
    state: Mutex<(usize, bool)>,
    cv: Condvar,
}

impl TimedLatch {
    fn new(target: usize) -> Arc<Self> {
        Arc::new(Self {
            target,
            state: Mutex::new((0, false)),
            cv: Condvar::new(),
        })
    }

    /// Increment arrival count and wait until `target` threads arrive or `timeout` elapses.
    /// Returns `true` if all threads arrived concurrently.
    fn arrive_and_wait(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.0 += 1;
        if guard.0 >= self.target {
            guard.1 = true;
            self.cv.notify_all();
            return true;
        }
        while !guard.1 {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (next, _) = self
                .cv
                .wait_timeout(guard, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            guard = next;
        }
        true
    }
}

/// Manual gate allowing a test thread to pause one reader inside `vfs.read_at`.
struct ReadGate {
    entered: Mutex<bool>,
    entered_cv: Condvar,
    released: Mutex<bool>,
    released_cv: Condvar,
}

impl ReadGate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            entered: Mutex::new(false),
            entered_cv: Condvar::new(),
            released: Mutex::new(false),
            released_cv: Condvar::new(),
        })
    }

    fn enter_and_wait(&self, timeout: Duration) {
        {
            let mut entered = self.entered.lock().unwrap_or_else(|e| e.into_inner());
            *entered = true;
            self.entered_cv.notify_all();
        }
        let deadline = Instant::now() + timeout;
        let mut released = self.released.lock().unwrap_or_else(|e| e.into_inner());
        while !*released {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (next, _) = self
                .released_cv
                .wait_timeout(released, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            released = next;
        }
    }

    fn wait_entered(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut entered = self.entered.lock().unwrap_or_else(|e| e.into_inner());
        while !*entered {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (next, _) = self
                .entered_cv
                .wait_timeout(entered, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            entered = next;
        }
        true
    }

    fn release(&self) {
        let mut released = self.released.lock().unwrap_or_else(|e| e.into_inner());
        *released = true;
        self.released_cv.notify_all();
    }
}

fn make_pattern(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i % 251) as u8))
        .collect()
}

#[test]
fn concurrent_reads_on_distinct_handles_run_in_parallel_without_table_lock() {
    const THREADS: usize = 4;
    const FILE_LEN: usize = 4096;

    let tmp = TempDir::new("distinct-parallel");
    let mut expected = Vec::new();
    for i in 0..THREADS {
        let data = make_pattern((i as u8) * 37 + 1, FILE_LEN);
        fs::write(tmp.path().join(format!("asset_{i}.bin")), &data).unwrap();
        expected.push(data);
    }

    let latch = TimedLatch::new(THREADS);
    let all_arrived = Arc::new(AtomicBool::new(true));
    let latch_hook = Arc::clone(&latch);
    let arrived_hook = Arc::clone(&all_arrived);
    let vfs = HookedVfs::new(tmp.path(), move |_h, _off, _len| {
        if !latch_hook.arrive_and_wait(Duration::from_secs(2)) {
            arrived_hook.store(false, Ordering::Release);
        }
    });

    let ctx = KernelContext::new(
        Arc::clone(&vfs) as Arc<dyn TitleVfs>,
        default_memory().into(),
        default_clock().into(),
    );

    let handles: Vec<u64> = (0..THREADS)
        .map(|i| ctx.create_file(&format!("T:\\asset_{i}.bin"), GENERIC_READ, OPEN_EXISTING))
        .collect();

    let mut workers = Vec::new();
    for (i, &h) in handles.iter().enumerate() {
        let ctx = Arc::clone(&ctx);
        let exp = expected[i].clone();
        workers.push(thread::spawn(move || {
            let mut buf = vec![0u8; FILE_LEN];
            let n = ctx.read_file(h, &mut buf).unwrap();
            assert_eq!(n as usize, FILE_LEN);
            assert_eq!(buf, exp);
        }));
    }

    for w in workers {
        w.join().unwrap();
    }

    assert!(
        all_arrived.load(Ordering::Acquire),
        "distinct-handle reads serialized on global HandleTable lock"
    );
    assert_eq!(vfs.max_in_flight(), THREADS);
    assert!(!ctx.handles().try_thread_summary().table_contended);

    for h in handles {
        ctx.close_handle(h).unwrap();
    }
}

#[test]
fn concurrent_overlapped_reads_on_same_handle_do_not_serialize_or_corrupt_cursor() {
    const THREADS: usize = 4;
    const CHUNK: usize = 256;
    const FILE_LEN: usize = 4096;

    let tmp = TempDir::new("ov-same-handle");
    let data = make_pattern(13, FILE_LEN);
    fs::write(tmp.path().join("shared.bin"), &data).unwrap();

    let latch = TimedLatch::new(THREADS);
    let gate_enabled = Arc::new(AtomicBool::new(false));
    let all_arrived = Arc::new(AtomicBool::new(true));
    let latch_hook = Arc::clone(&latch);
    let gate_hook = Arc::clone(&gate_enabled);
    let arrived_hook = Arc::clone(&all_arrived);
    let vfs = HookedVfs::new(tmp.path(), move |_h, _off, _len| {
        if gate_hook.load(Ordering::Acquire) && !latch_hook.arrive_and_wait(Duration::from_secs(2))
        {
            arrived_hook.store(false, Ordering::Release);
        }
    });

    let ctx = KernelContext::new(
        Arc::clone(&vfs) as Arc<dyn TitleVfs>,
        default_memory().into(),
        default_clock().into(),
    );
    let h = ctx.create_file("T:\\shared.bin", GENERIC_READ, OPEN_EXISTING);

    // Advance sequential cursor to offset 128.
    let mut head = [0u8; 128];
    assert_eq!(ctx.read_file(h, &mut head).unwrap(), 128);
    assert_eq!(&head[..], &data[..128]);

    // Launch concurrent positioned reads on the SAME handle.
    gate_enabled.store(true, Ordering::Release);
    let mut workers = Vec::new();
    for i in 0..THREADS {
        let ctx = Arc::clone(&ctx);
        let offset = 1024 + (i * CHUNK) as u64;
        let expected = data[offset as usize..offset as usize + CHUNK].to_vec();
        workers.push(thread::spawn(move || {
            let mut buf = vec![0u8; CHUNK];
            let (n, eof) = ctx.read_file_at(h, offset, &mut buf).unwrap();
            assert!(!eof);
            assert_eq!(n as usize, CHUNK);
            assert_eq!(buf, expected);
        }));
    }
    for w in workers {
        w.join().unwrap();
    }
    gate_enabled.store(false, Ordering::Release);

    assert!(
        all_arrived.load(Ordering::Acquire),
        "positioned reads on the same handle serialized instead of running concurrently"
    );
    assert_eq!(vfs.max_in_flight(), THREADS);

    // Sequential cursor must still be exactly at 128.
    let mut next = [0u8; 128];
    assert_eq!(ctx.read_file(h, &mut next).unwrap(), 128);
    assert_eq!(&next[..], &data[128..256]);
    ctx.close_handle(h).unwrap();
}

#[test]
fn sequential_reads_and_seeks_preserve_exact_cursor_ordering() {
    const CHUNK: usize = 64;
    const NUM_CHUNKS: usize = 64;
    const FILE_LEN: usize = CHUNK * NUM_CHUNKS;

    let tmp = TempDir::new("seq-ordering");
    let data = make_pattern(71, FILE_LEN);
    fs::write(tmp.path().join("ordered.bin"), &data).unwrap();

    let vfs = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let h = ctx.create_file("T:\\ordered.bin", GENERIC_READ, OPEN_EXISTING);

    // Verify SetFilePointerEx basics before concurrent test.
    assert_eq!(ctx.set_file_pointer_ex(h, 128, FILE_BEGIN).unwrap(), 128);
    assert_eq!(ctx.set_file_pointer_ex(h, -32, FILE_CURRENT).unwrap(), 96);
    assert_eq!(
        ctx.set_file_pointer_ex(h, -64, FILE_END).unwrap(),
        FILE_LEN as u64 - 64
    );
    assert_eq!(ctx.set_file_pointer_ex(h, 0, FILE_BEGIN).unwrap(), 0);

    // 4 threads read CHUNK bytes at a time until EOF; together they must read
    // every single chunk exactly once with zero overlap and zero gaps.
    let collected = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
    let mut workers = Vec::new();
    for _ in 0..4 {
        let ctx = Arc::clone(&ctx);
        let collected = Arc::clone(&collected);
        workers.push(thread::spawn(move || {
            loop {
                let mut buf = vec![0u8; CHUNK];
                let n = ctx.read_file(h, &mut buf).unwrap() as usize;
                if n == 0 {
                    break;
                }
                buf.truncate(n);
                collected
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(buf);
            }
        }));
    }
    for w in workers {
        w.join().unwrap();
    }

    let chunks = collected.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(chunks.len(), NUM_CHUNKS);
    let mut seen = vec![false; NUM_CHUNKS];
    for chunk in chunks.iter() {
        assert_eq!(chunk.len(), CHUNK);
        let idx = (0..NUM_CHUNKS)
            .find(|&i| &data[i * CHUNK..(i + 1) * CHUNK] == chunk.as_slice())
            .expect("chunk must match an aligned slice of the file");
        assert!(!seen[idx], "chunk {idx} was read more than once");
        seen[idx] = true;
    }
    assert!(seen.into_iter().all(|b| b));

    // Seek interleaved with concurrent reads: every returned chunk must be an
    // exact contiguous slice from the file (no torn/partial cursor updates).
    let expected_full = Arc::new(data);
    let mut seek_workers = Vec::new();
    for t in 0..4u64 {
        let ctx = Arc::clone(&ctx);
        let expected_full = Arc::clone(&expected_full);
        seek_workers.push(thread::spawn(move || {
            for iter in 0..50u64 {
                let off = ((t * 13 + iter * 7) % (NUM_CHUNKS as u64)) * CHUNK as u64;
                if iter % 2 == 0 {
                    let pos = ctx.set_file_pointer_ex(h, off as i64, FILE_BEGIN).unwrap();
                    assert_eq!(pos, off);
                }
                let mut buf = vec![0u8; CHUNK];
                let n = ctx.read_file(h, &mut buf).unwrap() as usize;
                if n > 0 {
                    assert_eq!(n, CHUNK);
                    let matches = (0..=FILE_LEN - CHUNK)
                        .any(|start| &expected_full[start..start + CHUNK] == buf.as_slice());
                    assert!(matches, "read bytes did not match any contiguous slice");
                }
            }
        }));
    }
    for w in seek_workers {
        w.join().unwrap();
    }

    ctx.close_handle(h).unwrap();
}

#[test]
fn duplicate_handle_shares_cursor_and_survives_closing_original() {
    let tmp = TempDir::new("dup-cursor");
    let data = make_pattern(29, 256);
    fs::write(tmp.path().join("dup.bin"), &data).unwrap();

    let vfs = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _guard = KernelContext::enter(&ctx);

    let mut reg = ExportRegistry::new();
    nyxia_hle::register_win32_extra_exports(&mut reg);
    let dup_addr = reg
        .resolve(
            "kernel32.dll",
            &nyxia_hle::pe::ImportSymbol::Name {
                hint: 0,
                name: "DuplicateHandle".to_string(),
            },
        )
        .unwrap();
    let duplicate_handle: nyxia_hle::nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u64, u64, u64, *mut u64, u32, i32, u32) -> i32
    ) = unsafe { std::mem::transmute(dup_addr) };

    let h1 = ctx.create_file("T:\\dup.bin", GENERIC_READ, OPEN_EXISTING);
    let mut h2 = 0u64;
    assert_eq!(unsafe { duplicate_handle(0, h1, 0, &mut h2, 0, 0, 0) }, 1);
    assert_ne!(h2, 0);
    assert_ne!(h2, h1);

    let mut b1 = [0u8; 32];
    assert_eq!(ctx.read_file(h1, &mut b1).unwrap(), 32);
    assert_eq!(&b1[..], &data[0..32]);

    // Duplicate sees cursor advanced by h1.
    let mut b2 = [0u8; 32];
    assert_eq!(ctx.read_file(h2, &mut b2).unwrap(), 32);
    assert_eq!(&b2[..], &data[32..64]);

    // Closing h1 leaves h2 valid with cursor at 64.
    ctx.close_handle(h1).unwrap();
    assert!(matches!(
        ctx.read_file(h1, &mut b1),
        Err(HleError::InvalidHandle(_))
    ));

    let mut b3 = [0u8; 32];
    assert_eq!(ctx.read_file(h2, &mut b3).unwrap(), 32);
    assert_eq!(&b3[..], &data[64..96]);

    ctx.close_handle(h2).unwrap();
}

#[test]
fn close_handle_during_active_read_invalidates_table_entry_while_read_completes() {
    for overlapped in [false, true] {
        let tmp = TempDir::new(if overlapped { "close-ov" } else { "close-seq" });
        let data = make_pattern(91, 1024);
        fs::write(tmp.path().join("closing.bin"), &data).unwrap();
        fs::write(tmp.path().join("other.bin"), b"OK").unwrap();

        let gate = ReadGate::new();
        let gate_hook = Arc::clone(&gate);
        let gate_active = Arc::new(AtomicBool::new(true));
        let active_hook = Arc::clone(&gate_active);
        let vfs = HookedVfs::new(tmp.path(), move |_h, _off, _len| {
            if active_hook.load(Ordering::Acquire) {
                gate_hook.enter_and_wait(Duration::from_secs(5));
            }
        });

        let ctx = KernelContext::new(
            Arc::clone(&vfs) as Arc<dyn TitleVfs>,
            default_memory().into(),
            default_clock().into(),
        );
        let h = ctx.create_file("T:\\closing.bin", GENERIC_READ, OPEN_EXISTING);

        let reader_ctx = Arc::clone(&ctx);
        let expected = data.clone();
        let reader = thread::spawn(move || {
            let mut buf = vec![0u8; 1024];
            if overlapped {
                let (n, eof) = reader_ctx.read_file_at(h, 0, &mut buf).unwrap();
                assert!(!eof);
                assert_eq!(n, 1024);
            } else {
                let n = reader_ctx.read_file(h, &mut buf).unwrap();
                assert_eq!(n, 1024);
            }
            assert_eq!(buf, expected);
        });

        assert!(gate.wait_entered(Duration::from_secs(2)));

        // Global HandleTable lock must NOT be held during the active read.
        assert!(!ctx.handles().try_thread_summary().table_contended);

        // Unrelated table operations and metadata queries succeed immediately.
        assert_eq!(ctx.get_file_size_ex(h).unwrap(), 1024);
        let other = ctx.create_file("T:\\other.bin", GENERIC_READ, OPEN_EXISTING);
        assert_ne!(other, u64::MAX);
        ctx.close_handle(other).unwrap();

        // CloseHandle succeeds immediately while the read is still blocked inside VFS.
        ctx.close_handle(h).unwrap();

        // Subsequent lookups must immediately observe INVALID_HANDLE.
        let mut probe = [0u8; 16];
        assert!(matches!(
            ctx.read_file(h, &mut probe),
            Err(HleError::InvalidHandle(_))
        ));
        assert!(matches!(
            ctx.read_file_at(h, 0, &mut probe),
            Err(HleError::InvalidHandle(_))
        ));
        assert!(matches!(
            ctx.set_file_pointer_ex(h, 0, FILE_BEGIN),
            Err(HleError::InvalidHandle(_))
        ));
        assert!(matches!(
            ctx.get_file_size_ex(h),
            Err(HleError::InvalidHandle(_))
        ));
        assert!(matches!(
            ctx.close_handle(h),
            Err(HleError::InvalidHandle(_))
        ));

        // Release the in-flight read and ensure it completes cleanly.
        gate_active.store(false, Ordering::Release);
        gate.release();
        reader.join().unwrap();
    }
}

/// Reproducible multi-threaded VFS streaming benchmark (run with `--ignored --nocapture`).
#[test]
#[ignore]
fn bench_multithreaded_vfs_reads() {
    const THREADS: usize = 4;
    const READS_PER_THREAD: usize = 24;
    const READ_LEN: usize = 16 * 1024;
    const FILE_LEN: usize = READS_PER_THREAD * READ_LEN;
    const SIMULATED_IO_DELAY: Duration = Duration::from_millis(5);

    let tmp = TempDir::new("bench");
    for i in 0..THREADS {
        let data = make_pattern((i as u8) * 19 + 3, FILE_LEN);
        fs::write(tmp.path().join(format!("stream_{i}.bin")), &data).unwrap();
    }

    let vfs = HookedVfs::new(tmp.path(), move |_h, _off, _len| {
        thread::sleep(SIMULATED_IO_DELAY);
    });
    let ctx = KernelContext::new(
        Arc::clone(&vfs) as Arc<dyn TitleVfs>,
        default_memory().into(),
        default_clock().into(),
    );
    let handles: Vec<u64> = (0..THREADS)
        .map(|i| ctx.create_file(&format!("T:\\stream_{i}.bin"), GENERIC_READ, OPEN_EXISTING))
        .collect();

    let stop = Arc::new(AtomicBool::new(false));
    let contended = Arc::new(AtomicU64::new(0));
    let polls = Arc::new(AtomicU64::new(0));
    let stop_poller = Arc::clone(&stop);
    let contended_poller = Arc::clone(&contended);
    let polls_poller = Arc::clone(&polls);
    let ctx_poller = Arc::clone(&ctx);
    let poller = thread::spawn(move || {
        while !stop_poller.load(Ordering::Acquire) {
            polls_poller.fetch_add(1, Ordering::Relaxed);
            if ctx_poller.handles().try_thread_summary().table_contended {
                contended_poller.fetch_add(1, Ordering::Relaxed);
            }
            thread::sleep(Duration::from_millis(1));
        }
    });

    let start = Instant::now();
    let mut workers = Vec::new();
    for &h in &handles {
        let ctx = Arc::clone(&ctx);
        workers.push(thread::spawn(move || {
            let mut buf = vec![0u8; READ_LEN];
            let mut total = 0usize;
            for _ in 0..READS_PER_THREAD {
                total += ctx.read_file(h, &mut buf).unwrap() as usize;
            }
            assert_eq!(total, FILE_LEN);
        }));
    }
    for w in workers {
        w.join().unwrap();
    }
    let elapsed = start.elapsed();
    stop.store(true, Ordering::Release);
    poller.join().unwrap();

    for h in handles {
        ctx.close_handle(h).unwrap();
    }

    let total_bytes = (THREADS * FILE_LEN) as f64;
    let mib_s = (total_bytes / (1024.0 * 1024.0)) / elapsed.as_secs_f64();
    let poll_count = polls.load(Ordering::Relaxed);
    let contended_count = contended.load(Ordering::Relaxed);
    let contended_pct = if poll_count > 0 {
        (contended_count as f64 / poll_count as f64) * 100.0
    } else {
        0.0
    };
    println!(
        "BENCH_IO_LATENCY threads={THREADS} reads_per_thread={READS_PER_THREAD} read_len={READ_LEN} \
         delay_ms={} wall_ms={:.2} throughput_mib_s={mib_s:.2} max_in_flight={} \
         table_contended={contended_count}/{poll_count} ({contended_pct:.1}%)",
        SIMULATED_IO_DELAY.as_millis(),
        elapsed.as_secs_f64() * 1000.0,
        vfs.max_in_flight(),
    );

    // Phase 2: unthrottled CPU-bound multi-handle streaming (no sleep).
    // Deterministic per-read checksum loop models `.szvd` decompression CPU cost.
    const CPU_ITERS: u64 = 150_000;
    const CPU_READS: usize = 48;
    const CPU_FILE_LEN: usize = CPU_READS * READ_LEN;
    let tmp_cpu = TempDir::new("bench-cpu");
    for i in 0..THREADS {
        let data = make_pattern((i as u8) * 23 + 7, CPU_FILE_LEN);
        fs::write(tmp_cpu.path().join(format!("cpu_{i}.bin")), &data).unwrap();
    }
    let sink = Arc::new(AtomicU64::new(0));
    let sink_hook = Arc::clone(&sink);
    let vfs_cpu = HookedVfs::new(tmp_cpu.path(), move |_h, off, len| {
        let mut x = off ^ (len as u64) ^ 0x9E37_79B9_7F4A_7C15;
        for _ in 0..CPU_ITERS {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
        }
        sink_hook.fetch_xor(x, Ordering::Relaxed);
    });
    let ctx_cpu = KernelContext::new(
        Arc::clone(&vfs_cpu) as Arc<dyn TitleVfs>,
        default_memory().into(),
        default_clock().into(),
    );
    let cpu_handles: Vec<u64> = (0..THREADS)
        .map(|i| ctx_cpu.create_file(&format!("T:\\cpu_{i}.bin"), GENERIC_READ, OPEN_EXISTING))
        .collect();

    let stop_cpu = Arc::new(AtomicBool::new(false));
    let contended_cpu = Arc::new(AtomicU64::new(0));
    let polls_cpu = Arc::new(AtomicU64::new(0));
    let sp = Arc::clone(&stop_cpu);
    let cp = Arc::clone(&contended_cpu);
    let pp = Arc::clone(&polls_cpu);
    let ctx_p = Arc::clone(&ctx_cpu);
    let poller_cpu = thread::spawn(move || {
        while !sp.load(Ordering::Acquire) {
            pp.fetch_add(1, Ordering::Relaxed);
            if ctx_p.handles().try_thread_summary().table_contended {
                cp.fetch_add(1, Ordering::Relaxed);
            }
            thread::yield_now();
        }
    });

    let start_cpu = Instant::now();
    let mut cpu_workers = Vec::new();
    for &h in &cpu_handles {
        let ctx = Arc::clone(&ctx_cpu);
        cpu_workers.push(thread::spawn(move || {
            let mut buf = vec![0u8; READ_LEN];
            let mut total = 0usize;
            for _ in 0..CPU_READS {
                total += ctx.read_file(h, &mut buf).unwrap() as usize;
            }
            assert_eq!(total, CPU_FILE_LEN);
        }));
    }
    for w in cpu_workers {
        w.join().unwrap();
    }
    let elapsed_cpu = start_cpu.elapsed();
    stop_cpu.store(true, Ordering::Release);
    poller_cpu.join().unwrap();
    for h in cpu_handles {
        ctx_cpu.close_handle(h).unwrap();
    }

    let total_cpu_bytes = (THREADS * CPU_FILE_LEN) as f64;
    let mib_s_cpu = (total_cpu_bytes / (1024.0 * 1024.0)) / elapsed_cpu.as_secs_f64();
    let polls_c = polls_cpu.load(Ordering::Relaxed);
    let contended_c = contended_cpu.load(Ordering::Relaxed);
    let pct_c = if polls_c > 0 {
        (contended_c as f64 / polls_c as f64) * 100.0
    } else {
        0.0
    };
    println!(
        "BENCH_CPU_BOUND threads={THREADS} reads_per_thread={CPU_READS} read_len={READ_LEN} \
         cpu_iters={CPU_ITERS} wall_ms={:.2} throughput_mib_s={mib_s_cpu:.2} max_in_flight={} \
         table_contended={contended_c}/{polls_c} ({pct_c:.1}%) sink={}",
        elapsed_cpu.as_secs_f64() * 1000.0,
        vfs_cpu.max_in_flight(),
        sink.load(Ordering::Relaxed),
    );
}
