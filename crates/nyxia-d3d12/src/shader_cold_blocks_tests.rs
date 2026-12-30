use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::pipeline::ShaderStage;
use nyxia_os::scratch::{HostScratch, ScratchFile};

use super::{ColdHost, MAX_CACHE_RELOADS};

use crate::shader::{CompiledSpirv, SPIRV_MAGIC, ShaderCache, ShaderCompileOptions};

fn words(tag: u32) -> Vec<u32> {
    let mut words = vec![SPIRV_MAGIC, 0x0001_0600, tag, 1, 0];
    let mut state = tag.wrapping_add(0x9E37_79B9);
    // Half of the words are noise, so that the compressed block is well over the smallest one
    // that moves.
    while words.len() < 16 * 1024 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        words.push(if words.len().is_multiple_of(2) {
            state
        } else {
            0x0001_0000
        });
    }
    words
}

fn blob(tag: u32) -> Vec<u8> {
    [b"DXBC".as_slice(), &tag.to_le_bytes(), &[0; 56]].concat()
}

fn lookup(cache: &ShaderCache, tag: u32) -> Vec<u32> {
    let result = cache
        .get_or_compile_with_translator(
            &blob(tag),
            ShaderStage::Compute,
            None,
            ShaderCompileOptions::default(),
            0,
            |_| {
                Ok(CompiledSpirv {
                    words: words(tag),
                    required_subgroup_size: None,
                    inline_static_samplers: Vec::new(),
                    param_widths: None,
                })
            },
        )
        .expect("a module");
    result.words.to_vec()
}

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("nyxia-cold-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a directory");
        Self(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn move_out(cache: &ShaderCache, path: &Path) -> super::ShaderCacheColdMove {
    cache
        .stage_saved_modules_out(path)
        .expect("staged")
        .release()
}

fn saved_cache(path: &Path) -> ShaderCache {
    let cache = ShaderCache::new();
    for tag in 0..4 {
        lookup(&cache, tag);
    }
    cache.save_to_path(path).expect("saved");
    cache
}

fn in_memory(cache: &ShaderCache) -> usize {
    cache
        .compiled_blocks()
        .iter()
        .map(|(_, block)| block.in_memory())
        .sum()
}

/// A scratch file in memory, which the test can fill up or take away.
#[derive(Clone, Debug, Default)]
struct Fake(Arc<FakeState>);

#[derive(Debug, Default)]
struct FakeState {
    bytes: Mutex<Vec<u8>>,
    /// Writes past this size fail as on a full disk; 0 for no limit.
    room: AtomicUsize,
    gone: AtomicBool,
    /// Reads give other bytes than were written.
    garbled: AtomicBool,
    /// Reads from this offset on fail; 0 for none.
    blind_from: AtomicUsize,
}

impl ScratchFile for Fake {
    fn write_at(&self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        let end = offset as usize + bytes.len();
        let room = self.0.room.load(Ordering::Relaxed);
        if room != 0 && end > room {
            return Err(io::ErrorKind::StorageFull.into());
        }
        let mut file = self.0.bytes.lock().expect("the file");
        if file.len() < end {
            file.resize(end, 0);
        }
        file[offset as usize..end].copy_from_slice(bytes);
        Ok(())
    }

    fn read_at(&self, offset: u64, bytes: &mut [u8]) -> io::Result<()> {
        let blind_from = self.0.blind_from.load(Ordering::Relaxed);
        if self.0.gone.load(Ordering::Relaxed) || (blind_from != 0 && offset as usize >= blind_from)
        {
            return Err(io::ErrorKind::NotFound.into());
        }
        let file = self.0.bytes.lock().expect("the file");
        let from = offset as usize;
        let held = file
            .get(from..from + bytes.len())
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        bytes.copy_from_slice(held);
        if self.0.garbled.load(Ordering::Relaxed) {
            bytes[0] ^= 1;
        }
        Ok(())
    }
}

impl HostScratch for Fake {
    fn create(&self, _directory: &Path) -> io::Result<Box<dyn ScratchFile>> {
        Ok(Box::new(self.clone()))
    }

    fn available_space(&self, _directory: &Path) -> Option<u64> {
        None
    }
}

/// A count of reloads that no other test shares.
fn own_reloads() -> &'static AtomicU32 {
    Box::leak(Box::default())
}

fn move_to(cache: &ShaderCache, fake: &Fake, reloads: &'static AtomicU32, path: &Path) -> u64 {
    let host = ColdHost {
        scratch: fake,
        reloads,
    };
    let staged = cache.stage_on(host, path).expect("staged");
    staged.release().moved_modules
}

#[test]
fn only_saved_modules_leave_and_they_come_back_bit_for_bit() {
    let dir = Dir::new("leave");
    let path = dir.0.join("shaders.spvcache");
    let cache = saved_cache(&path);
    // Not saved: stays.
    lookup(&cache, 9);
    let before = in_memory(&cache);
    let staged = cache.stage_saved_modules_out(&path).expect("staged");
    assert!(!staged.is_empty() && staged.stopped().is_none());
    assert_eq!(in_memory(&cache), before, "writing frees nothing");
    let moved = staged.release();
    assert_eq!(moved.moved_modules, 4);
    assert_eq!(moved.moved_bytes, moved.file_bytes);
    assert_eq!(before - in_memory(&cache), moved.moved_bytes as usize);
    for tag in [0, 1, 2, 3, 9] {
        assert_eq!(lookup(&cache, tag), words(tag), "module {tag}");
    }
    // The next checkpoint covers the fifth, which then leaves too.
    cache.checkpoint_to_path(&path).expect("checkpoint");
    assert_eq!(move_out(&cache, &path).moved_modules, 1);
    assert_eq!(in_memory(&cache), 0);
    // A full save reads the blocks that left.
    let copy = dir.0.join("copy.spvcache");
    lookup(&cache, 10);
    cache.save_to_path(&copy).expect("saved with blocks out");
    let (loaded, _) = ShaderCache::load_from_path(&copy);
    assert_eq!(loaded.len(), 6);
}

#[test]
fn a_save_cut_at_its_cap_keeps_what_it_holds_eligible() {
    let dir = Dir::new("cap");
    let path = dir.0.join("shaders.spvcache");
    // All four are saved; a fifth module then makes the next save a full one.
    let cache = saved_cache(&path);
    lookup(&cache, 9);
    // Room for two modules and a half.
    let room = words(0).len() * 4 * 5 / 2;
    let outcome = crate::shader_disk_cache::save_shader_cache_to_path_with_uncompressed_cap(
        &cache, &path, room,
    )
    .expect("saved");
    assert!(outcome.truncated_at_cap);
    assert!((1..5).contains(&outcome.saved_entries), "{outcome:?}");

    assert_eq!(
        move_out(&cache, &path).moved_modules,
        outcome.saved_entries,
        "what the file holds may leave, and only that"
    );
    for tag in [0, 1, 2, 3, 9] {
        assert_eq!(lookup(&cache, tag), words(tag), "module {tag}");
    }
}

#[test]
fn a_block_that_a_capped_save_dropped_is_translated_again_after_a_wrong_read() {
    let dir = Dir::new("dropped");
    let path = dir.0.join("shaders.spvcache");
    let cache = saved_cache(&path);
    let fake = Fake::default();
    let reloads = own_reloads();
    assert_eq!(move_to(&cache, &fake, reloads, &path), 4);

    // The blocks are out; the next full save has room for only some of them.
    lookup(&cache, 9);
    let room = words(0).len() * 4 * 5 / 2;
    let outcome = crate::shader_disk_cache::save_shader_cache_to_path_with_uncompressed_cap(
        &cache, &path, room,
    )
    .expect("saved");
    assert!(outcome.truncated_at_cap);

    fake.0.gone.store(true, Ordering::Relaxed);
    let translated = cache.misses();
    for tag in [0, 1, 2, 3, 9] {
        assert_eq!(lookup(&cache, tag), words(tag), "module {tag}");
    }
    let again = cache.misses() - translated;
    assert!(
        (1..4).contains(&again),
        "only what the file lacked: {again}"
    );
    for tag in [0, 1, 2, 3, 9] {
        assert_eq!(lookup(&cache, tag), words(tag), "module {tag}");
    }
    assert_eq!(cache.misses() - translated, again, "once each");
}

#[test]
fn a_lost_block_does_not_stop_a_save() {
    let dir = Dir::new("lost");
    let path = dir.0.join("shaders.spvcache");
    let cache = saved_cache(&path);
    let fake = Fake::default();
    let reloads = own_reloads();
    // The one reload is spent, so nothing brings the blocks back.
    reloads.store(MAX_CACHE_RELOADS, Ordering::Relaxed);
    assert_eq!(move_to(&cache, &fake, reloads, &path), 4);
    lookup(&cache, 9);
    fake.0.gone.store(true, Ordering::Relaxed);

    cache
        .save_to_path(&path)
        .expect("saved without the lost ones");
    let (loaded, _) = ShaderCache::load_from_path(&path);
    assert_eq!(loaded.len(), 1);
    assert_eq!(lookup(&loaded, 9), words(9));
    let misses = cache.misses();
    for tag in 0..4 {
        assert_eq!(lookup(&cache, tag), words(tag), "module {tag}");
    }
    assert_eq!(cache.misses() - misses, 4, "translated again");
    cache.save_to_path(&path).expect("saved again");
    assert_eq!(ShaderCache::load_from_path(&path).0.len(), 5);
    // The lost blocks are gone, so the next pass closes the file.
    assert_eq!(Arc::strong_count(&fake.0), 2, "open");
    assert_eq!(move_to(&cache, &fake, reloads, &path), 0);
    assert_eq!(Arc::strong_count(&fake.0), 1, "closed");
}

#[test]
fn a_bad_read_back_moves_nothing_and_reloads_nothing() {
    for garbled in [true, false] {
        let dir = Dir::new(if garbled { "garbled" } else { "blind" });
        let path = dir.0.join("shaders.spvcache");
        let cache = saved_cache(&path);
        let before = in_memory(&cache);
        let fake = Fake::default();
        fake.0.garbled.store(garbled, Ordering::Relaxed);
        // The first block reads back, the second does not.
        fake.0
            .blind_from
            .store(usize::from(!garbled), Ordering::Relaxed);
        let reloads = own_reloads();
        let host = ColdHost {
            scratch: &fake,
            reloads,
        };

        let staged = cache.stage_on(host, &path).expect("staged");
        assert!(staged.is_empty(), "{garbled}");
        assert_eq!(staged.release().moved_modules, 0, "{garbled}");
        assert_eq!(in_memory(&cache), before, "{garbled}");
        assert_eq!(Arc::strong_count(&fake.0), 1, "the file is closed");
        assert_eq!(cache.modules_in_scratch(), 0);
        assert_eq!(reloads.load(Ordering::Relaxed), 0, "nothing was out");
    }
}

#[test]
fn loaded_modules_count_as_saved_and_the_file_goes_with_the_cache() {
    let dir = Dir::new("loaded");
    let path = dir.0.join("shaders.spvcache");
    drop(saved_cache(&path));
    let (cache, _) = ShaderCache::load_from_path(&path);
    let scratch_files = || {
        std::fs::read_dir(&dir.0)
            .expect("the directory")
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("nyxia-scratch-")
            })
            .count()
    };

    assert_eq!(move_out(&cache, &path).moved_modules, 4);
    drop(cache);
    assert_eq!(scratch_files(), 0);
}

#[test]
fn a_full_disk_ends_the_moving_and_keeps_what_was_written() {
    let dir = Dir::new("full");
    let path = dir.0.join("shaders.spvcache");
    let cache = saved_cache(&path);
    let all = in_memory(&cache);
    let fake = Fake::default();
    // Room for some of the four blocks and not for all of them.
    fake.0.room.store(all / 2 + 1024, Ordering::Relaxed);
    let reloads = own_reloads();

    let host = ColdHost {
        scratch: &fake,
        reloads,
    };
    let staged = cache.stage_on(host, &path).expect("staged");
    assert_eq!(
        staged.stopped().map(io::Error::kind),
        Some(io::ErrorKind::StorageFull)
    );
    let moved = staged.release();
    assert!((1..4).contains(&moved.moved_modules), "{moved:?}");
    assert_eq!(in_memory(&cache), all - moved.moved_bytes as usize);
    for tag in 0..4 {
        assert_eq!(lookup(&cache, tag), words(tag), "module {tag}");
    }
    assert_eq!(
        move_to(&cache, &fake, reloads, &path),
        0,
        "nothing more leaves"
    );
    assert_eq!(
        reloads.load(Ordering::Relaxed),
        0,
        "nothing was wrong to reload for"
    );
}

/// A file that no longer reads, or that reads other bytes than the ones written.
#[test]
fn a_scratch_file_that_reads_wrong_is_made_up_from_the_saved_cache() {
    for garbled in [false, true] {
        let dir = Dir::new(if garbled { "altered" } else { "gone" });
        let path = dir.0.join("shaders.spvcache");
        let cache = saved_cache(&path);
        let before = in_memory(&cache);
        let fake = Fake::default();
        let reloads = own_reloads();
        assert_eq!(move_to(&cache, &fake, reloads, &path), 4);

        if garbled {
            fake.0.garbled.store(true, Ordering::Relaxed);
        } else {
            fake.0.gone.store(true, Ordering::Relaxed);
        }
        assert_eq!(lookup(&cache, 2), words(2), "{garbled}");
        assert_eq!(in_memory(&cache), before, "every block is back");
        assert_eq!(Arc::strong_count(&fake.0), 1, "the file is closed");
        for tag in 0..4 {
            assert_eq!(lookup(&cache, tag), words(tag), "{garbled}");
        }
        assert_eq!(
            move_to(&cache, &fake, reloads, &path),
            0,
            "nothing more leaves"
        );
        assert_eq!(cache.misses(), 4, "nothing was translated again");
        assert_eq!(reloads.load(Ordering::Relaxed), 1);
    }
}

#[test]
fn a_block_staged_twice_leaves_once() {
    let dir = Dir::new("twice");
    let path = dir.0.join("shaders.spvcache");
    let cache = saved_cache(&path);
    let fake = Fake::default();
    let host = ColdHost {
        scratch: &fake,
        reloads: own_reloads(),
    };
    let first = cache.stage_on(host, &path).expect("staged");
    let second = cache.stage_on(host, &path).expect("staged");

    assert_eq!(first.release().moved_modules, 4);
    assert_eq!(second.release().moved_modules, 0);
    for tag in 0..4 {
        assert_eq!(lookup(&cache, tag), words(tag), "module {tag}");
    }
}

#[test]
fn a_saved_cache_is_reloaded_only_so_often() {
    let dir = Dir::new("again");
    let reloads = own_reloads();
    let mut caches = Vec::new();
    for name in ["first", "second"] {
        let path = dir.0.join(format!("{name}.spvcache"));
        let cache = saved_cache(&path);
        let fake = Fake::default();
        assert_eq!(move_to(&cache, &fake, reloads, &path), 4);
        fake.0.gone.store(true, Ordering::Relaxed);
        caches.push(cache);
    }

    assert_eq!(lookup(&caches[0], 1), words(1));
    assert!(in_memory(&caches[0]) > 0, "reloaded");
    // The second cache's read fails, and its module is translated again.
    assert_eq!(lookup(&caches[1], 1), words(1));
    assert_eq!(caches[1].misses(), 5);
    assert_eq!(
        reloads.load(Ordering::Relaxed),
        MAX_CACHE_RELOADS + 1,
        "both asked, one was served"
    );
}

#[test]
fn cold_bytes_in_memory_is_lock_free_across_move_and_reload() {
    let dir = Dir::new("lockfree");
    let path = dir.0.join("cache.spvcache");
    let cache = saved_cache(&path);
    let blocks = cache.compiled_blocks();
    assert!(!blocks.is_empty());
    let sample = blocks[0].1.clone();
    let expected_len = sample.len();

    // While in memory, `in_memory()` must read without locking `Block::at`.
    {
        let _held = sample.0.at.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(sample.in_memory(), expected_len);
    }

    // After moving out to the scratch file, `in_memory()` reports 0 without locking `Block::at`.
    let fake = Fake::default();
    let reloads = own_reloads();
    assert_eq!(move_to(&cache, &fake, reloads, &path), 4);
    {
        let _held = sample.0.at.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(sample.in_memory(), 0);
    }

    // After a wrong read triggers reload from the saved cache, `in_memory()` returns to `len`
    // without locking `Block::at`.
    fake.0.gone.store(true, Ordering::Relaxed);
    assert_eq!(lookup(&cache, 0), words(0));
    {
        let _held = sample.0.at.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(sample.in_memory(), expected_len);
    }
}
