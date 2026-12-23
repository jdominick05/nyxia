use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::thread;

use nyxia_vfs::{
    CancelToken, ChunkKind, LayeredVfs, LooseDirVfs, MAX_THREADS, ProgressPhase, ProgressSnapshot,
    SzvdOptions, SzvdReader, SzvdWriter, TitleVfs, VfsError, szvd_extract,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-vfs-test-{prefix}-{}-{id}",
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

fn deterministic_bytes(len: usize, seed: u32) -> Vec<u8> {
    let mut state = seed.wrapping_add(0x9E37_79B9);
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if i % 64 < 32 {
            // Mix compressible runs with pseudo-random segments.
            out.push((i / 64) as u8);
        } else {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            out.push((state & 0xFF) as u8);
        }
    }
    out
}

#[test]
fn multi_file_roundtrip_concurrent_read_at_and_extract() {
    let tmp = TempDir::new("roundtrip");
    let src = tmp.path().join("src");
    let out = tmp.path().join("extracted");
    let archive = tmp.path().join("bundle.szvd");

    fs::create_dir_all(src.join("assets/shaders")).unwrap();
    fs::create_dir_all(src.join("empty_dir")).unwrap();

    // Multi-chunk file (> 3 chunks at 64 KiB) + uncompressible random file + small file.
    let big_data = deterministic_bytes(64 * 1024 * 3 + 13_579, 42);
    let mut rng_state = 0x1234_5678u32;
    let mut incompressible = vec![0u8; 96 * 1024];
    for b in &mut incompressible {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        *b = rng_state as u8;
    }
    let small_data = b"clean-room-manifest-entry".to_vec();

    fs::write(src.join("assets/shaders/big.bin"), &big_data).unwrap();
    fs::write(src.join("assets/noise.bin"), &incompressible).unwrap();
    fs::write(src.join("Readme.txt"), &small_data).unwrap();
    fs::write(src.join("zero_len.dat"), &[]).unwrap();

    let opts = SzvdOptions::default().with_chunk_kib(64).unwrap();
    let info = SzvdWriter::pack_dir(&src, &archive, opts).unwrap();
    assert_eq!(info.file_count, 4);
    assert!(
        info.raw_chunks >= 1,
        "expected incompressible chunk to store as Raw"
    );

    let reader = Arc::new(SzvdReader::open(&archive).unwrap());
    let report = reader.verify().unwrap();
    assert!(report.merkle_verified);
    assert_eq!(report.files_verified, 4);

    // Case-insensitive lookup and exact-case fallback.
    let handle = reader.open("ASSETS\\SHADERS/BIG.BIN").unwrap();
    assert_eq!(handle.size() as usize, big_data.len());

    // Concurrent multi-threaded random-access reads crossing chunk boundaries.
    let big_arc = Arc::new(big_data.clone());
    let mut workers = Vec::new();
    for tid in 0..8usize {
        let r = Arc::clone(&reader);
        let expected = Arc::clone(&big_arc);
        workers.push(thread::spawn(move || {
            for step in 0..16usize {
                let offset = ((tid * 19_937 + step * 31_337) % (expected.len() - 4096)) as u64;
                let len = 3000 + ((tid + step) % 2000);
                let end = (offset as usize + len).min(expected.len());
                let mut buf = vec![0u8; end - offset as usize];
                let n = r.read_at(&handle, offset, &mut buf).unwrap();
                assert_eq!(n, buf.len());
                assert_eq!(&buf[..], &expected[offset as usize..end]);
            }
        }));
    }
    for w in workers {
        w.join().unwrap();
    }

    // Also verify LooseDirVfs case-insensitive open and concurrent read_at.
    let loose = LooseDirVfs::open(&src).unwrap();
    let loose_handle = loose.open("readme.txt").unwrap();
    let mut loose_buf = vec![0u8; small_data.len()];
    assert_eq!(
        loose.read_at(&loose_handle, 0, &mut loose_buf).unwrap(),
        small_data.len()
    );
    assert_eq!(loose_buf, small_data);
    assert!(matches!(loose.verify(), Err(VfsError::Unsupported(_))));

    // Extract and verify byte-exact equality.
    let extracted_count = szvd_extract(&*reader, &out).unwrap();
    assert_eq!(extracted_count, 4);
    assert_eq!(
        fs::read(out.join("assets/shaders/big.bin")).unwrap(),
        big_data
    );
    assert_eq!(
        fs::read(out.join("assets/noise.bin")).unwrap(),
        incompressible
    );
    assert_eq!(fs::read(out.join("Readme.txt")).unwrap(), small_data);
    assert_eq!(
        fs::read(out.join("zero_len.dat")).unwrap(),
        Vec::<u8>::new()
    );
    assert!(out.join("empty_dir").is_dir());
}

#[test]
fn zero_block_compression_packs_16_mib_under_16_kib() {
    let tmp = TempDir::new("zeros");
    let src = tmp.path().join("src");
    let archive = tmp.path().join("zeros.szvd");
    fs::create_dir_all(&src).unwrap();

    let zeros = vec![0u8; 16 * 1024 * 1024];
    fs::write(src.join("all_zero.bin"), &zeros).unwrap();

    let info = SzvdWriter::pack_dir(&src, &archive, SzvdOptions::default()).unwrap();
    assert!(
        info.container_bytes < 16 * 1024,
        "16 MiB all-zero file packed to {} bytes (expected < 16384)",
        info.container_bytes
    );
    assert_eq!(info.zero_chunks, 1);

    let reader = SzvdReader::open(&archive).unwrap();
    let report = reader.verify().unwrap();
    assert_eq!(report.bytes_verified, 16 * 1024 * 1024);

    let handle = reader.open("all_zero.bin").unwrap();
    let mut slice = vec![0xAAu8; 4096];
    let n = reader
        .read_at(&handle, 7 * 1024 * 1024 + 123, &mut slice)
        .unwrap();
    assert_eq!(n, 4096);
    assert!(slice.iter().all(|&b| b == 0));
}

#[test]
fn content_addressed_dedup_shares_physical_offsets() {
    let tmp = TempDir::new("dedup");
    let src = tmp.path().join("src");
    let archive = tmp.path().join("dedup.szvd");
    fs::create_dir_all(src.join("dir_a")).unwrap();
    fs::create_dir_all(src.join("dir_b/nested")).unwrap();

    let payload = deterministic_bytes(300 * 1024, 99);
    fs::write(src.join("dir_a/alpha.bin"), &payload).unwrap();
    fs::write(src.join("dir_b/nested/beta.bin"), &payload).unwrap();

    let info = SzvdWriter::pack_dir(&src, &archive, SzvdOptions::default()).unwrap();
    assert_eq!(info.file_count, 2);
    // 300 KiB at 128 KiB/chunk = 3 unique chunks shared between both files.
    assert_eq!(info.chunk_count, 3);

    let reader = SzvdReader::open(&archive).unwrap();
    let chunks_a = reader.file_chunks("dir_a/alpha.bin").unwrap();
    let chunks_b = reader.file_chunks("dir_b/nested/beta.bin").unwrap();
    assert_eq!(chunks_a.len(), 3);
    assert_eq!(chunks_a, chunks_b);
    for (a, b) in chunks_a.iter().zip(chunks_b.iter()) {
        assert_eq!(a.phys_offset, b.phys_offset);
        assert_ne!(a.phys_offset, 0);
    }
}

#[test]
fn delta_overlay_with_whiteout_preserves_untouched_and_hides_deleted() {
    let tmp = TempDir::new("delta");
    let base_dir = tmp.path().join("base");
    let updated_dir = tmp.path().join("updated");
    let base_szvd = tmp.path().join("base.szvd");
    let patch_szvd = tmp.path().join("patch.szvd");

    fs::create_dir_all(&base_dir).unwrap();
    fs::create_dir_all(&updated_dir).unwrap();

    let mut large = deterministic_bytes(4 * 1024 * 1024, 7);
    let untouched = deterministic_bytes(128 * 1024, 13);
    let deleted = b"obsolete file contents".to_vec();

    fs::write(base_dir.join("large.bin"), &large).unwrap();
    fs::write(base_dir.join("untouched.bin"), &untouched).unwrap();
    fs::write(base_dir.join("old.txt"), &deleted).unwrap();

    let opts = SzvdOptions::default().with_chunk_kib(128).unwrap();
    SzvdWriter::pack_dir(&base_dir, &base_szvd, opts).unwrap();
    let base_reader = Arc::new(SzvdReader::open(&base_szvd).unwrap());

    // Modify 1 chunk in the 4 MiB file (chunk #10), delete old.txt, add new.txt.
    let mod_offset = 10 * 128 * 1024 + 512;
    for i in 0..256 {
        large[mod_offset + i] ^= 0x5A;
    }
    let added = b"brand new overlay file".to_vec();
    fs::write(updated_dir.join("large.bin"), &large).unwrap();
    fs::write(updated_dir.join("untouched.bin"), &untouched).unwrap();
    fs::write(updated_dir.join("new.txt"), &added).unwrap();

    let patch_info = SzvdWriter::pack_delta(&base_reader, &updated_dir, &patch_szvd, opts).unwrap();
    assert!(
        patch_info.container_bytes < 256 * 1024,
        "delta archive {} bytes is too large",
        patch_info.container_bytes
    );
    assert_eq!(patch_info.parent_ref_chunks, 31);
    assert_eq!(patch_info.whiteout_count, 1);

    let patch_reader = Arc::new(SzvdReader::open(&patch_szvd).unwrap());
    let vfs = LayeredVfs::new(vec![
        Arc::clone(&base_reader) as Arc<dyn TitleVfs>,
        Arc::clone(&patch_reader) as Arc<dyn TitleVfs>,
    ])
    .unwrap();

    let report = vfs.verify().unwrap();
    assert!(report.merkle_verified);

    // Modified file reads modified bytes + ParentRef chunks seamlessly.
    let h_large = vfs.open("large.bin").unwrap();
    let mut got_large = vec![0u8; large.len()];
    let n = vfs.read_at(&h_large, 0, &mut got_large).unwrap();
    assert_eq!(n, large.len());
    assert_eq!(got_large, large);

    // Deleted file is hidden by whiteout.
    assert!(matches!(vfs.open("old.txt"), Err(VfsError::NotFound(_))));
    assert!(matches!(vfs.stat("old.txt"), Err(VfsError::NotFound(_))));

    // Untouched file comes from base, added file comes from delta.
    let h_untouched = vfs.open("untouched.bin").unwrap();
    let mut got_untouched = vec![0u8; untouched.len()];
    assert_eq!(
        vfs.read_at(&h_untouched, 0, &mut got_untouched).unwrap(),
        untouched.len()
    );
    assert_eq!(got_untouched, untouched);

    let h_new = vfs.open("new.txt").unwrap();
    let mut got_new = vec![0u8; added.len()];
    assert_eq!(vfs.read_at(&h_new, 0, &mut got_new).unwrap(), added.len());
    assert_eq!(got_new, added);

    // Root listing includes large.bin, new.txt, untouched.bin and excludes old.txt.
    let entries: Vec<String> = vfs
        .read_dir("")
        .unwrap()
        .into_iter()
        .map(|e| e.name)
        .collect();
    assert_eq!(entries, vec!["large.bin", "new.txt", "untouched.bin"]);
}

#[test]
fn bit_flip_corruption_returns_integrity_mismatch() {
    let tmp = TempDir::new("corrupt");
    let src = tmp.path().join("src");
    let archive = tmp.path().join("corrupt.szvd");
    fs::create_dir_all(&src).unwrap();

    let data = deterministic_bytes(200 * 1024, 555);
    fs::write(src.join("payload.bin"), &data).unwrap();
    SzvdWriter::pack_dir(&src, &archive, SzvdOptions::default()).unwrap();

    let clean = SzvdReader::open(&archive).unwrap();
    let chunks = clean.file_chunks("payload.bin").unwrap();
    let flip_offset = chunks[0].phys_offset + 8;
    drop(clean);

    // Flip 1 bit inside the first chunk payload.
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&archive)
        .unwrap();
    f.seek(SeekFrom::Start(flip_offset)).unwrap();
    let mut byte = [0u8; 1];
    f.read_exact(&mut byte).unwrap();
    byte[0] ^= 0x01;
    f.seek(SeekFrom::Start(flip_offset)).unwrap();
    f.write_all(&byte).unwrap();
    f.flush().unwrap();
    drop(f);

    let corrupted = SzvdReader::open(&archive).unwrap();
    assert!(
        matches!(corrupted.verify(), Err(VfsError::IntegrityMismatch(_))),
        "verify() must detect bit flip in chunk payload"
    );

    let handle = corrupted.open("payload.bin").unwrap();
    let mut buf = vec![0u8; 4096];
    assert!(
        matches!(
            corrupted.read_at(&handle, 0, &mut buf),
            Err(VfsError::IntegrityMismatch(_))
        ),
        "checked read_at() must detect bit flip in chunk payload"
    );
}

fn incompressible_bytes(len: usize, mut seed: u32) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for b in &mut out {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        *b = seed as u8;
    }
    out
}

#[test]
fn determinism_1_thread_vs_4_threads_byte_identical() {
    let tmp = TempDir::new("determinism");
    let src = tmp.path().join("src");
    let updated = tmp.path().join("updated");
    fs::create_dir_all(src.join("sub")).unwrap();
    fs::create_dir_all(updated.join("sub")).unwrap();

    // Mix zero blocks, compressible chunks, incompressible chunks, and duplicate chunks.
    let mut mixed = Vec::new();
    mixed.extend(vec![0u8; 64 * 1024]);
    mixed.extend(deterministic_bytes(192 * 1024, 17));
    mixed.extend(incompressible_bytes(128 * 1024, 0xDEAD_BEEF));
    let dup = deterministic_bytes(96 * 1024, 31);

    fs::write(src.join("mixed.bin"), &mixed).unwrap();
    fs::write(src.join("dup_a.bin"), &dup).unwrap();
    fs::write(src.join("sub/dup_b.bin"), &dup).unwrap();
    fs::write(src.join("empty.dat"), &[]).unwrap();

    let out_1t = tmp.path().join("base_1t.szvd");
    let out_4t = tmp.path().join("base_4t.szvd");
    let opts_1t = SzvdOptions::default()
        .with_chunk_kib(64)
        .unwrap()
        .with_threads(Some(1));
    let opts_4t = SzvdOptions::default()
        .with_chunk_kib(64)
        .unwrap()
        .with_threads(Some(4));

    let info_1t = SzvdWriter::pack_dir(&src, &out_1t, opts_1t).unwrap();
    let info_4t = SzvdWriter::pack_dir(&src, &out_4t, opts_4t).unwrap();
    assert_eq!(info_1t.root_hash, info_4t.root_hash);
    assert_eq!(info_1t, info_4t);
    assert_eq!(fs::read(&out_1t).unwrap(), fs::read(&out_4t).unwrap());

    // Also verify delta packing determinism across 1 vs 4 threads.
    let mut mixed_v2 = mixed.clone();
    mixed_v2[70_000] ^= 0xAA;
    fs::write(updated.join("mixed.bin"), &mixed_v2).unwrap();
    fs::write(updated.join("dup_a.bin"), &dup).unwrap();
    fs::write(
        updated.join("sub/added.bin"),
        deterministic_bytes(80 * 1024, 55),
    )
    .unwrap();

    let base_reader = SzvdReader::open(&out_1t).unwrap();
    let delta_1t = tmp.path().join("delta_1t.szvd");
    let delta_4t = tmp.path().join("delta_4t.szvd");
    let dinfo_1t = SzvdWriter::pack_delta(&base_reader, &updated, &delta_1t, opts_1t).unwrap();
    let dinfo_4t = SzvdWriter::pack_delta(&base_reader, &updated, &delta_4t, opts_4t).unwrap();
    assert_eq!(dinfo_1t.root_hash, dinfo_4t.root_hash);
    assert_eq!(dinfo_1t, dinfo_4t);
    assert_eq!(fs::read(&delta_1t).unwrap(), fs::read(&delta_4t).unwrap());
}

#[test]
fn streaming_multi_chunk_dedup_zero_raw_zstd_and_parallel_verify() {
    let tmp = TempDir::new("streaming-multi");
    let src = tmp.path().join("src");
    let archive = tmp.path().join("stream.szvd");
    fs::create_dir_all(&src).unwrap();

    // > 4 MiB across 64+ chunks (64 KiB each): zero, compressible, raw, and duplicated segments.
    let mut big = Vec::with_capacity(4 * 1024 * 1024 + 12345);
    let repeated_block = deterministic_bytes(128 * 1024, 91);
    big.extend(vec![0u8; 512 * 1024]); // 8 zero chunks
    big.extend(&repeated_block); // 2 compressible chunks
    big.extend(incompressible_bytes(256 * 1024, 0xCAFE_BABE)); // 4 raw chunks
    big.extend(&repeated_block); // 2 duplicated chunks
    big.extend(deterministic_bytes(3 * 1024 * 1024 + 12345, 77));

    fs::write(src.join("large_stream.bin"), &big).unwrap();
    fs::write(src.join("twin_block.bin"), &repeated_block).unwrap();

    let mut opts = SzvdOptions::default()
        .with_chunk_kib(64)
        .unwrap()
        .with_threads(Some(4));
    opts.zstd_level = 1;

    let info = SzvdWriter::pack_dir(&src, &archive, opts).unwrap();
    assert_eq!(info.file_count, 2);
    assert!(info.zero_chunks >= 1);
    assert!(info.raw_chunks >= 4);
    assert!(info.zstd_chunks >= 4);

    let reader = SzvdReader::open(&archive).unwrap();
    let report = reader.verify_with_progress(Some(4), None, |_| {}).unwrap();
    assert!(report.merkle_verified);
    assert_eq!(report.files_verified, 2);
    assert_eq!(
        report.bytes_verified,
        big.len() as u64 + repeated_block.len() as u64
    );

    let extracted = tmp.path().join("out");
    szvd_extract(&reader, &extracted).unwrap();
    assert_eq!(fs::read(extracted.join("large_stream.bin")).unwrap(), big);
    assert_eq!(
        fs::read(extracted.join("twin_block.bin")).unwrap(),
        repeated_block
    );
}

#[test]
fn cancellation_aborts_cleanly_and_leaves_no_partial_files() {
    let tmp = TempDir::new("cancel");
    let src = tmp.path().join("src");
    let archive = tmp.path().join("cancelled.szvd");
    let valid_archive = tmp.path().join("valid.szvd");
    fs::create_dir_all(&src).unwrap();

    // Enough chunks so cancellation triggers mid-stream.
    for i in 0..8 {
        fs::write(
            src.join(format!("part_{i}.bin")),
            deterministic_bytes(256 * 1024, 100 + i),
        )
        .unwrap();
    }

    let cancel = CancelToken::new();
    let opts = SzvdOptions::default()
        .with_chunk_kib(64)
        .unwrap()
        .with_threads(Some(2));
    let cancel_clone = cancel.clone();
    let res = SzvdWriter::pack_dir_with_progress(&src, &archive, opts, Some(&cancel), |snap| {
        if snap.phase == ProgressPhase::Packing && snap.chunks_done >= 2 {
            cancel_clone.cancel();
        }
    });
    assert!(matches!(res, Err(VfsError::Cancelled)));
    assert!(
        !archive.exists(),
        "cancelled pack must not leave output file"
    );
    let leftovers: Vec<_> = fs::read_dir(tmp.path())
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().contains(".part."))
        .collect();
    assert!(
        leftovers.is_empty(),
        "cancelled pack must clean up temp .part files: {leftovers:?}"
    );

    // Pack cleanly first, then test mid-verify cancellation.
    SzvdWriter::pack_dir(&src, &valid_archive, opts).unwrap();
    let reader = SzvdReader::open(&valid_archive).unwrap();
    let verify_cancel = CancelToken::new();
    let vc_clone = verify_cancel.clone();
    let vres = reader.verify_with_progress(Some(2), Some(&verify_cancel), |snap| {
        if snap.chunks_done >= 1 {
            vc_clone.cancel();
        }
    });
    assert!(matches!(vres, Err(VfsError::Cancelled)));
}

#[test]
fn progress_callbacks_are_monotonic_and_accurate() {
    let tmp = TempDir::new("progress");
    let base_dir = tmp.path().join("base");
    let updated_dir = tmp.path().join("updated");
    let base_archive = tmp.path().join("base.szvd");
    let delta_archive = tmp.path().join("delta.szvd");
    fs::create_dir_all(&base_dir).unwrap();
    fs::create_dir_all(&updated_dir).unwrap();

    let f1 = deterministic_bytes(300 * 1024, 1);
    let f2 = vec![0u8; 256 * 1024];
    fs::write(base_dir.join("a.bin"), &f1).unwrap();
    fs::write(base_dir.join("b.bin"), &f2).unwrap();

    let opts = SzvdOptions::default()
        .with_chunk_kib(64)
        .unwrap()
        .with_threads(Some(2));
    let mut snapshots: Vec<ProgressSnapshot> = Vec::new();
    let info = SzvdWriter::pack_dir_with_progress(&base_dir, &base_archive, opts, None, |s| {
        snapshots.push(*s);
    })
    .unwrap();

    assert!(snapshots.iter().any(|s| s.phase == ProgressPhase::Scanning));
    assert!(snapshots.iter().any(|s| s.phase == ProgressPhase::Packing));
    assert_eq!(snapshots.last().unwrap().phase, ProgressPhase::Finalizing);
    let last = snapshots.last().unwrap();
    assert_eq!(last.files_done, 2);
    assert_eq!(last.files_total, 2);
    assert_eq!(last.bytes_done, info.uncompressed_bytes);
    assert_eq!(last.bytes_total, info.uncompressed_bytes);
    assert_eq!(last.chunks_done, last.chunks_total);
    for pair in snapshots.windows(2) {
        assert!(pair[1].bytes_done >= pair[0].bytes_done);
        assert!(pair[1].chunks_done >= pair[0].chunks_done);
    }

    // Verify progress monotonicity on base.
    let reader = SzvdReader::open(&base_archive).unwrap();
    let mut v_snaps = Vec::new();
    reader
        .verify_with_progress(Some(2), None, |s| v_snaps.push(*s))
        .unwrap();
    assert!(!v_snaps.is_empty());
    let v_last = v_snaps.last().unwrap();
    assert_eq!(v_last.phase, ProgressPhase::Verifying);
    assert_eq!(v_last.files_done, 2);
    assert_eq!(v_last.files_total, 2);
    assert_eq!(v_last.bytes_done, v_last.bytes_total);
    assert_eq!(v_last.chunks_done, v_last.chunks_total);
    for pair in v_snaps.windows(2) {
        assert!(pair[1].bytes_done >= pair[0].bytes_done);
        assert!(pair[1].chunks_done >= pair[0].chunks_done);
    }

    // Delta with one unchanged file + one modified file keeps progress exact and monotonic.
    let mut f1_mod = f1.clone();
    f1_mod[100] ^= 0xFF;
    fs::write(updated_dir.join("a.bin"), &f1_mod).unwrap();
    fs::write(updated_dir.join("b.bin"), &f2).unwrap();

    let mut d_snaps = Vec::new();
    SzvdWriter::pack_delta_with_progress(&reader, &updated_dir, &delta_archive, opts, None, |s| {
        d_snaps.push(*s);
    })
    .unwrap();
    let d_last = d_snaps.last().unwrap();
    assert_eq!(d_last.files_done, 2);
    assert_eq!(d_last.files_total, 2);
    assert_eq!(d_last.bytes_done, d_last.bytes_total);
    assert_eq!(d_last.chunks_done, d_last.chunks_total);
    for pair in d_snaps.windows(2) {
        assert!(pair[1].bytes_done >= pair[0].bytes_done);
    }

    // Combined delta+base verify progress is monotonic across both layers.
    let delta_reader = SzvdReader::open(&delta_archive).unwrap();
    let mut vb_snaps = Vec::new();
    delta_reader
        .verify_with_base_progress(&reader, Some(2), None, |s| vb_snaps.push(*s))
        .unwrap();
    let vb_last = vb_snaps.last().unwrap();
    assert_eq!(vb_last.bytes_done, vb_last.bytes_total);
    assert_eq!(vb_last.chunks_done, vb_last.chunks_total);
    for pair in vb_snaps.windows(2) {
        assert!(pair[1].bytes_done >= pair[0].bytes_done);
        assert!(pair[1].chunks_done >= pair[0].chunks_done);
    }
}

#[test]
fn duplicate_heavy_archive_deduplicates_deterministically_and_bounds_threads() {
    let tmp = TempDir::new("dup-bounds");
    let src = tmp.path().join("src");
    fs::create_dir_all(&src).unwrap();

    // 16 identical 128 KiB blocks across 4 files -> 15 duplicate hits after the first chunk.
    let block = deterministic_bytes(128 * 1024, 404);
    let mut four_blocks = Vec::with_capacity(block.len() * 4);
    for _ in 0..4 {
        four_blocks.extend_from_slice(&block);
    }
    for i in 0..4 {
        fs::write(src.join(format!("copy_{i}.bin")), &four_blocks).unwrap();
    }

    let out_1t = tmp.path().join("dup_1t.szvd");
    let out_4t = tmp.path().join("dup_4t.szvd");

    // Reject 0 and > MAX_THREADS on pack_dir.
    assert!(matches!(
        SzvdWriter::pack_dir(&src, &out_1t, SzvdOptions::default().with_threads(Some(0))),
        Err(VfsError::InvalidFormat(_))
    ));
    assert!(matches!(
        SzvdWriter::pack_dir(
            &src,
            &out_1t,
            SzvdOptions::default().with_threads(Some(MAX_THREADS + 1)),
        ),
        Err(VfsError::InvalidFormat(_))
    ));

    let mut snap_1t = ProgressSnapshot::default();
    let info_1t = SzvdWriter::pack_dir_with_progress(
        &src,
        &out_1t,
        SzvdOptions::default().with_threads(Some(1)),
        None,
        |s| snap_1t = *s,
    )
    .unwrap();

    let mut snap_4t = ProgressSnapshot::default();
    let info_4t = SzvdWriter::pack_dir_with_progress(
        &src,
        &out_4t,
        SzvdOptions::default().with_threads(Some(4)),
        None,
        |s| snap_4t = *s,
    )
    .unwrap();

    assert_eq!(info_1t.chunk_count, 1);
    assert_eq!(info_1t, info_4t);
    assert_eq!(snap_1t.dedup_chunks, 15);
    assert_eq!(snap_4t.dedup_chunks, 15);
    assert_eq!(fs::read(&out_1t).unwrap(), fs::read(&out_4t).unwrap());

    // Reject 0 and > MAX_THREADS on verify_with_progress.
    let reader = SzvdReader::open(&out_4t).unwrap();
    assert!(matches!(
        reader.verify_with_progress(Some(0), None, |_| {}),
        Err(VfsError::InvalidFormat(_))
    ));
    assert!(matches!(
        reader.verify_with_progress(Some(MAX_THREADS + 1), None, |_| {}),
        Err(VfsError::InvalidFormat(_))
    ));
}

#[test]
fn chunk_cache_hits_avoid_redecompression_and_zero_capacity_bypasses() {
    let tmp = TempDir::new("cache-hits");
    let src = tmp.path().join("src");
    let archive = tmp.path().join("compressed.szvd");
    fs::create_dir_all(&src).unwrap();

    let chunk_bytes = 64 * 1024;
    let payload = deterministic_bytes(chunk_bytes * 4, 101);
    fs::write(src.join("stream.bin"), &payload).unwrap();

    let opts = SzvdOptions::default().with_chunk_kib(64).unwrap();
    let info = SzvdWriter::pack_dir(&src, &archive, opts).unwrap();
    assert_eq!(info.zstd_chunks, 4);

    // Cache enabled: repeated sub-chunk reads into chunk 0 decompress only once.
    let cached = SzvdReader::open_with_cache_bytes(&archive, chunk_bytes * 4).unwrap();
    let handle = cached.open("stream.bin").unwrap();
    let mut buf = vec![0u8; 4096];
    for i in 0..8 {
        let off = (i * 4096) as u64;
        assert_eq!(cached.read_at(&handle, off, &mut buf).unwrap(), buf.len());
        assert_eq!(&buf[..], &payload[off as usize..off as usize + buf.len()]);
    }
    let stats = cached.cache_stats();
    assert_eq!(stats.decompressions, 1);
    assert_eq!(stats.loads, 1);
    assert_eq!(stats.misses, 1);
    assert_eq!(stats.hits, 7);
    assert_eq!(stats.cached_chunks, 1);
    assert_eq!(stats.bytes_used, chunk_bytes);

    cached.clear_cache();
    let after_clear = cached.cache_stats();
    assert_eq!(after_clear.cached_chunks, 0);
    assert_eq!(after_clear.bytes_used, 0);

    // Cache disabled (capacity 0): every read decompresses again with zero cached bytes.
    let uncached = SzvdReader::open_with_cache_bytes(&archive, 0).unwrap();
    let u_handle = uncached.open("stream.bin").unwrap();
    for i in 0..5 {
        let off = (i * 4096) as u64;
        assert_eq!(
            uncached.read_at(&u_handle, off, &mut buf).unwrap(),
            buf.len()
        );
        assert_eq!(&buf[..], &payload[off as usize..off as usize + buf.len()]);
    }
    let u_stats = uncached.cache_stats();
    assert_eq!(u_stats.max_bytes, 0);
    assert_eq!(u_stats.bytes_used, 0);
    assert_eq!(u_stats.cached_chunks, 0);
    assert_eq!(u_stats.hits, 0);
    assert_eq!(u_stats.decompressions, 5);
}

#[test]
fn chunk_cache_eviction_stays_strictly_within_byte_budget() {
    let tmp = TempDir::new("cache-budget");
    let src = tmp.path().join("src");
    let archive = tmp.path().join("multi.szvd");
    fs::create_dir_all(&src).unwrap();

    let chunk_bytes = 64 * 1024;
    let payload = deterministic_bytes(chunk_bytes * 6, 202);
    fs::write(src.join("multi.bin"), &payload).unwrap();

    let opts = SzvdOptions::default().with_chunk_kib(64).unwrap();
    let info = SzvdWriter::pack_dir(&src, &archive, opts).unwrap();
    assert_eq!(info.zstd_chunks, 6);

    let budget = chunk_bytes * 2;
    let reader = SzvdReader::open_with_cache_bytes(&archive, budget).unwrap();
    let handle = reader.open("multi.bin").unwrap();
    let mut buf = vec![0u8; 1024];

    for chunk_idx in 0..6usize {
        let off = (chunk_idx * chunk_bytes) as u64;
        assert_eq!(reader.read_at(&handle, off, &mut buf).unwrap(), buf.len());
        assert_eq!(&buf[..], &payload[off as usize..off as usize + buf.len()]);
        let st = reader.cache_stats();
        assert!(
            st.bytes_used <= budget,
            "bytes_used {} exceeded budget {budget}",
            st.bytes_used
        );
    }

    let st = reader.cache_stats();
    assert_eq!(st.bytes_used, budget);
    assert_eq!(st.cached_chunks, 2);
    assert_eq!(st.evictions, 4);

    // Chunks 4 and 5 are still resident (MRU/LRU).
    let hits_before = st.hits;
    for chunk_idx in [4usize, 5usize] {
        let off = (chunk_idx * chunk_bytes) as u64;
        assert_eq!(reader.read_at(&handle, off, &mut buf).unwrap(), buf.len());
    }
    assert_eq!(reader.cache_stats().hits, hits_before + 2);
}

#[test]
fn chunk_cache_single_flight_and_corrupt_chunk_fanout() {
    let tmp = TempDir::new("cache-single-flight");
    let src = tmp.path().join("src");
    let archive = tmp.path().join("sf.szvd");
    fs::create_dir_all(&src).unwrap();

    let chunk_bytes = 64 * 1024;
    let payload = deterministic_bytes(chunk_bytes * 2, 303);
    fs::write(src.join("data.bin"), &payload).unwrap();

    let opts = SzvdOptions::default().with_chunk_kib(64).unwrap();
    SzvdWriter::pack_dir(&src, &archive, opts).unwrap();

    let reader = Arc::new(SzvdReader::open_with_cache_bytes(&archive, chunk_bytes * 4).unwrap());
    let chunks = reader.file_chunks("data.bin").unwrap();
    assert_eq!(chunks[0].kind, ChunkKind::Zstd);

    // 8 threads race to read chunk 0 simultaneously: verify exact bytes and bounded decompress count.
    let handle = reader.open("data.bin").unwrap();
    let expected = Arc::new(payload.clone());
    let barrier = Arc::new(Barrier::new(8));
    let mut workers = Vec::new();
    for tid in 0..8usize {
        let r = Arc::clone(&reader);
        let b = Arc::clone(&barrier);
        let exp = Arc::clone(&expected);
        workers.push(thread::spawn(move || {
            let mut buf = vec![0u8; 4096];
            let off = (tid * 1024) as u64;
            b.wait();
            let n = r.read_at(&handle, off, &mut buf).unwrap();
            assert_eq!(n, buf.len());
            assert_eq!(&buf[..], &exp[off as usize..off as usize + buf.len()]);
        }));
    }
    for w in workers {
        w.join().unwrap();
    }
    let st = reader.cache_stats();
    assert_eq!(st.decompressions, 1);
    assert_eq!(st.hits + st.misses, 8);
    assert_eq!(st.cached_chunks, 1);

    // Corrupt chunk 0 on disk and verify all concurrent waiters receive IntegrityMismatch
    // without poisoning the cache.
    let flip_offset = chunks[0].phys_offset + 8;
    drop(reader);
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&archive)
        .unwrap();
    f.seek(SeekFrom::Start(flip_offset)).unwrap();
    let mut byte = [0u8; 1];
    f.read_exact(&mut byte).unwrap();
    byte[0] ^= 0x01;
    f.seek(SeekFrom::Start(flip_offset)).unwrap();
    f.write_all(&byte).unwrap();
    f.flush().unwrap();
    drop(f);

    let corrupt = Arc::new(SzvdReader::open_with_cache_bytes(&archive, chunk_bytes * 4).unwrap());
    let c_handle = corrupt.open("data.bin").unwrap();
    let c_barrier = Arc::new(Barrier::new(8));
    let mut c_workers = Vec::new();
    for _ in 0..8 {
        let r = Arc::clone(&corrupt);
        let b = Arc::clone(&c_barrier);
        c_workers.push(thread::spawn(move || {
            let mut buf = vec![0u8; 4096];
            b.wait();
            r.read_at(&c_handle, 0, &mut buf)
        }));
    }
    for w in c_workers {
        let res = w.join().unwrap();
        assert!(
            matches!(res, Err(VfsError::IntegrityMismatch(_))),
            "expected IntegrityMismatch on corrupt chunk, got {res:?}"
        );
    }
    let c_stats = corrupt.cache_stats();
    assert_eq!(c_stats.cached_chunks, 0);
    assert_eq!(c_stats.bytes_used, 0);
    assert_eq!(c_stats.hits, 0);
}

#[test]
fn delta_parent_ref_reads_hit_base_chunk_cache() {
    let tmp = TempDir::new("cache-delta");
    let base_dir = tmp.path().join("base");
    let updated_dir = tmp.path().join("updated");
    let base_szvd = tmp.path().join("base.szvd");
    let patch_szvd = tmp.path().join("patch.szvd");
    fs::create_dir_all(&base_dir).unwrap();
    fs::create_dir_all(&updated_dir).unwrap();

    let chunk_bytes = 64 * 1024;
    let mut data = deterministic_bytes(chunk_bytes * 4, 404);
    fs::write(base_dir.join("big.bin"), &data).unwrap();

    let opts = SzvdOptions::default().with_chunk_kib(64).unwrap();
    SzvdWriter::pack_dir(&base_dir, &base_szvd, opts).unwrap();
    let base_reader =
        Arc::new(SzvdReader::open_with_cache_bytes(&base_szvd, chunk_bytes * 4).unwrap());

    // Modify only chunk 3 so chunk 0 is a ParentRef into base.
    data[chunk_bytes * 3 + 16] ^= 0xFF;
    fs::write(updated_dir.join("big.bin"), &data).unwrap();
    SzvdWriter::pack_delta(&base_reader, &updated_dir, &patch_szvd, opts).unwrap();
    let patch_reader =
        Arc::new(SzvdReader::open_delta(&patch_szvd, Arc::clone(&base_reader)).unwrap());

    let handle = patch_reader.open("big.bin").unwrap();
    let mut buf = vec![0u8; 4096];
    for i in 0..4 {
        let off = (i * 4096) as u64;
        assert_eq!(
            patch_reader.read_at(&handle, off, &mut buf).unwrap(),
            buf.len()
        );
        assert_eq!(&buf[..], &data[off as usize..off as usize + buf.len()]);
    }
    let base_stats = base_reader.cache_stats();
    assert_eq!(base_stats.decompressions, 1);
    assert_eq!(base_stats.hits, 3);
}

#[test]
fn fast_read_matches_verified_read_and_verify_still_rejects_corrupt_chunk() {
    use std::io::{Seek, SeekFrom, Write};

    let tmp = TempDir::new("fast-read");
    let src = tmp.path().join("src");
    let archive = tmp.path().join("mixed.szvd");
    fs::create_dir_all(&src).unwrap();

    let chunk_bytes = 64 * 1024;
    let zstd_data = deterministic_bytes(chunk_bytes * 2 + 123, 707);
    let zero_data = vec![0u8; chunk_bytes];
    // High-entropy pseudo-random bytes so the packer stores a Raw chunk.
    let mut raw_data = vec![0u8; chunk_bytes];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for b in &mut raw_data {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *b = (state >> 24) as u8;
    }

    fs::write(src.join("zstd.bin"), &zstd_data).unwrap();
    fs::write(src.join("zero.bin"), &zero_data).unwrap();
    fs::write(src.join("raw.bin"), &raw_data).unwrap();

    let opts = SzvdOptions::default().with_chunk_kib(64).unwrap();
    let info = SzvdWriter::pack_dir(&src, &archive, opts).unwrap();
    assert!(info.zstd_chunks >= 1);
    assert!(info.zero_chunks >= 1);
    assert!(info.raw_chunks >= 1);

    let verified = SzvdReader::open_with_cache_bytes(&archive, 0).unwrap();
    let fast = SzvdReader::open_with_options(&archive, 0, true).unwrap();
    assert!(!verified.fast_read_enabled());
    assert!(fast.fast_read_enabled());

    for (name, expected) in [
        ("zstd.bin", &zstd_data),
        ("zero.bin", &zero_data),
        ("raw.bin", &raw_data),
    ] {
        let hv = verified.open(name).unwrap();
        let hf = fast.open(name).unwrap();
        let mut bv = vec![0u8; expected.len()];
        let mut bf = vec![0u8; expected.len()];
        assert_eq!(verified.read_at(&hv, 0, &mut bv).unwrap(), expected.len());
        assert_eq!(fast.read_at(&hf, 0, &mut bf).unwrap(), expected.len());
        assert_eq!(&bv, expected, "{name} verified mismatch");
        assert_eq!(&bf, expected, "{name} fast-read mismatch");
    }

    // Flip one byte inside the Raw chunk payload.
    let raw_chunks = verified.file_chunks("raw.bin").unwrap();
    assert_eq!(raw_chunks[0].kind, nyxia_vfs::ChunkKind::Raw);
    let corrupt_off = raw_chunks[0].phys_offset + 128;
    {
        let mut f = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&archive)
            .unwrap();
        f.seek(SeekFrom::Start(corrupt_off)).unwrap();
        f.write_all(&[raw_data[128] ^ 0xA5]).unwrap();
    }

    // Default verifying reader rejects the flipped Raw chunk on read_at.
    let verified_after = SzvdReader::open_with_cache_bytes(&archive, 0).unwrap();
    let hv = verified_after.open("raw.bin").unwrap();
    let mut buf = vec![0u8; raw_data.len()];
    assert!(matches!(
        verified_after.read_at(&hv, 0, &mut buf),
        Err(VfsError::IntegrityMismatch(_))
    ));

    // Fast-read skips per-chunk BLAKE3 on read_at (returns the flipped byte),
    // but verify() MUST still hash every chunk and reject the corruption.
    let fast_after = SzvdReader::open_fast_read(&archive).unwrap();
    let hf = fast_after.open("raw.bin").unwrap();
    let mut fast_buf = vec![0u8; raw_data.len()];
    assert_eq!(
        fast_after.read_at(&hf, 0, &mut fast_buf).unwrap(),
        raw_data.len()
    );
    assert_eq!(fast_buf[128], raw_data[128] ^ 0xA5);
    assert!(matches!(
        fast_after.verify(),
        Err(VfsError::IntegrityMismatch(_))
    ));
}
