use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use nyxia_vfs::{
    LayeredVfs, LooseDirVfs, SzvdOptions, SzvdReader, SzvdWriter, TitleVfs, VfsError, szvd_extract,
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
