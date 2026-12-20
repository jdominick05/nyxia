//! Reproducible multi-threaded benchmark comparing uncached (`max_bytes = 0`)
//! vs cached `.szvd` chunk reads on a real compressed archive.
//!
//! Run with:
//! `cargo run --release --offline --locked -p nyxia-vfs --example chunk_cache_bench`

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use nyxia_vfs::{DEFAULT_CHUNK_CACHE_BYTES, SzvdOptions, SzvdReader, SzvdWriter, TitleVfs};

const FILE_BYTES: usize = 32 * 1024 * 1024; // 32 MiB (256 x 128 KiB chunks)
const CHUNK_KIB: u32 = 128;
const CHUNK_BYTES: usize = (CHUNK_KIB as usize) * 1024;
const THREADS: usize = 8;
const READS_PER_THREAD: usize = 2048;
const READ_LEN: usize = 16 * 1024; // 16 KiB sub-chunk reads

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("nyxia-szvd-bench-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn synthetic_payload(len: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9u32;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if i % 64 < 40 {
            out.push(((i / 64) ^ (i / CHUNK_BYTES)) as u8);
        } else {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            out.push(state as u8);
        }
    }
    out
}

fn read_offset(tid: usize, step: usize, total_chunks: usize) -> u64 {
    // 8 threads issue overlapping sub-chunk reads: 4 passes sweep a shared 64-chunk
    // working set (8 MiB) plus occasional reads into the wider archive.
    let mut x = ((tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((step as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;

    let chunk = if step < 64 {
        // Initial synchronized burst across the same few chunks (single-flight hotspot).
        step % 4
    } else if (x & 0x0F) < 14 {
        // Hot working set (64 chunks = 8 MiB) accessed repeatedly across threads.
        (x >> 8) as usize % 64
    } else {
        // Cold/warm tail across the entire 32 MiB archive.
        (x >> 8) as usize % total_chunks
    };
    let sub_slots = CHUNK_BYTES / READ_LEN;
    let sub = ((tid + step) % sub_slots) * READ_LEN;
    (chunk * CHUNK_BYTES + sub) as u64
}

fn run_case(label: &str, archive: &PathBuf, cache_bytes: usize) -> u64 {
    let reader = Arc::new(SzvdReader::open_with_cache_bytes(archive, cache_bytes).unwrap());
    let handle = reader.open("assets.bin").unwrap();
    let total_chunks = FILE_BYTES / CHUNK_BYTES;

    let start_barrier = Arc::new(Barrier::new(THREADS + 1));
    let mut workers = Vec::with_capacity(THREADS);
    for tid in 0..THREADS {
        let r = Arc::clone(&reader);
        let b = Arc::clone(&start_barrier);
        workers.push(thread::spawn(move || {
            let mut buf = vec![0u8; READ_LEN];
            let mut acc = 0u64;
            b.wait();
            for step in 0..READS_PER_THREAD {
                let off = read_offset(tid, step, total_chunks);
                let n = r.read_at(&handle, off, &mut buf).unwrap();
                assert_eq!(n, READ_LEN);
                // Sample first/last word so reads cannot be optimized away.
                let first = u64::from_le_bytes(buf[0..8].try_into().unwrap());
                let last = u64::from_le_bytes(buf[n - 8..n].try_into().unwrap());
                acc = acc.wrapping_add(first ^ last);
            }
            acc
        }));
    }

    start_barrier.wait();
    let t0 = Instant::now();
    let mut checksum = 0u64;
    for w in workers {
        checksum = checksum.wrapping_add(w.join().unwrap());
    }
    let elapsed = t0.elapsed();

    let stats = reader.cache_stats();
    let logical_bytes = (THREADS * READS_PER_THREAD * READ_LEN) as f64;
    let secs = elapsed.as_secs_f64();
    let mib_s = (logical_bytes / (1024.0 * 1024.0)) / secs;
    let total_reqs = stats.hits + stats.misses;
    let hit_rate = if total_reqs > 0 {
        (stats.hits as f64 / total_reqs as f64) * 100.0
    } else {
        0.0
    };

    println!(
        "{label:<22} | time={:>7.2} ms | throughput={:>9.1} MiB/s | decomp={:>6} | hits={:>6} | misses={:>6} | coalesced={:>4} | evict={:>4} | hit_rate={:>5.1}% | mem={:>5.1} MiB",
        secs * 1000.0,
        mib_s,
        stats.decompressions,
        stats.hits,
        stats.misses,
        stats.coalesced,
        stats.evictions,
        hit_rate,
        stats.bytes_used as f64 / (1024.0 * 1024.0),
    );
    checksum
}

fn main() {
    let tmp = TempDir::new();
    let src = tmp.0.join("src");
    let archive = tmp.0.join("bench.szvd");
    fs::create_dir_all(&src).unwrap();

    let payload = synthetic_payload(FILE_BYTES);
    fs::write(src.join("assets.bin"), &payload).unwrap();

    let opts = SzvdOptions::default().with_chunk_kib(CHUNK_KIB).unwrap();
    let info = SzvdWriter::pack_dir(&src, &archive, opts).unwrap();
    println!(
        "archive: {} MiB logical -> {:.2} MiB on disk ({} zstd chunks, {} raw chunks, {} bytes/chunk)",
        FILE_BYTES / (1024 * 1024),
        info.container_bytes as f64 / (1024.0 * 1024.0),
        info.zstd_chunks,
        info.raw_chunks,
        info.chunk_size,
    );
    println!(
        "workload: {THREADS} threads x {READS_PER_THREAD} reads x {} KiB = {} MiB logical\n",
        READ_LEN / 1024,
        (THREADS * READS_PER_THREAD * READ_LEN) / (1024 * 1024),
    );

    // Warm the OS page cache identically before timing any case.
    let _ = fs::read(&archive).unwrap();

    let c0 = run_case("disabled (0 MiB)", &archive, 0);
    let c8 = run_case("bounded (8 MiB)", &archive, 8 * 1024 * 1024);
    let c64 = run_case("default (64 MiB)", &archive, DEFAULT_CHUNK_CACHE_BYTES);
    assert_eq!(c0, c8, "checksum mismatch on 8 MiB cache");
    assert_eq!(c0, c64, "checksum mismatch on 64 MiB cache");
}
