//! Compact in-memory storage for compiled SPIR-V word streams in [`ShaderCache`].
//!
//! Kept outside `TRANSLATOR_FILES` in `build.rs` so future storage-only tweaks do not
//! invalidate persistent `.spvcache` files.

use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

#[cfg(doc)]
use crate::shader::ShaderCache;
use crate::shader_cold_blocks::ColdBytes;

/// Minimum payload size (in bytes) eligible for in-memory zstd compression.
pub(crate) const SPIRV_ZSTD_THRESHOLD_BYTES: usize = 4096;

/// Zstd compression level used for in-memory SPIR-V payloads (matches disk cache level 1).
const SPIRV_ZSTD_LEVEL: i32 = 1;

/// Scratch buffer size used while streaming decompressed SPIR-V bytes.
const DECOMPRESS_SCRATCH_BYTES: usize = 16 * 1024;

static DECOMPRESS_COUNT: AtomicU64 = AtomicU64::new(0);
static DECOMPRESS_US: AtomicU64 = AtomicU64::new(0);

/// `(count, microseconds)` of every module decompression in this process.
pub(crate) fn decompression_totals() -> (u64, u64) {
    (
        DECOMPRESS_COUNT.load(Ordering::Relaxed),
        DECOMPRESS_US.load(Ordering::Relaxed),
    )
}

/// Weak memo of one compressed module's words, so hits share the vector a pipeline still holds
/// instead of decompressing another copy. Clones of a store share the memo. It never keeps words
/// alive, and its lock covers only the pointer, never decompression.
#[derive(Clone, Debug, Default)]
pub(crate) struct LiveWords(Arc<Mutex<Weak<Vec<u32>>>>);

impl LiveWords {
    fn seeded(words: &Arc<Vec<u32>>) -> Self {
        Self(Arc::new(Mutex::new(Arc::downgrade(words))))
    }

    fn get(&self) -> Option<Arc<Vec<u32>>> {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).upgrade()
    }

    /// Record freshly decompressed words. If another thread recorded live words first, return
    /// those and discard `words`.
    fn publish(&self, words: Arc<Vec<u32>>) -> Arc<Vec<u32>> {
        let mut slot = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(live) = slot.upgrade() {
            return live;
        }
        *slot = Arc::downgrade(&words);
        words
    }
}

/// In-memory representation of a cached compiled SPIR-V module.
///
/// Modules smaller than [`SPIRV_ZSTD_THRESHOLD_BYTES`] or modules that do not shrink under
/// level-1 zstd stay [`Self::Raw`] to avoid CPU and RAM overhead for zero gain.
#[derive(Clone, Debug)]
pub(crate) enum SpirvWordStore {
    Raw(Arc<Vec<u32>>),
    Zstd {
        compressed: ColdBytes,
        word_count: usize,
        live: LiveWords,
    },
}

impl SpirvWordStore {
    /// Wrap compiled SPIR-V words, zstd-compressing large compressible modules into explicit
    /// little-endian bytes without alignment-unsafe casts.
    pub(crate) fn from_words(words: Arc<Vec<u32>>) -> Self {
        let Some(byte_len) = words.len().checked_mul(4) else {
            return Self::Raw(words);
        };
        if byte_len < SPIRV_ZSTD_THRESHOLD_BYTES {
            return Self::Raw(words);
        }

        let mut raw_bytes = Vec::new();
        if raw_bytes.try_reserve_exact(byte_len).is_err() {
            return Self::Raw(words);
        }
        for &word in words.iter() {
            raw_bytes.extend_from_slice(&word.to_le_bytes());
        }

        match zstd::bulk::compress(&raw_bytes, SPIRV_ZSTD_LEVEL) {
            Ok(compressed) if compressed.len() < byte_len => Self::Zstd {
                compressed: ColdBytes::from(Arc::from(compressed.into_boxed_slice())),
                word_count: words.len(),
                live: LiveWords::seeded(&words),
            },
            _ => Self::Raw(words),
        }
    }

    /// Materialize the SPIR-V words as an `Arc<Vec<u32>>`.
    ///
    /// For [`Self::Zstd`], returns the words another holder still has when there are any.
    /// Otherwise it validates the exact decompressed byte length (`word_count * 4`),
    /// rejects trailing frame bytes, and decodes explicit little-endian `u32` words.
    pub(crate) fn materialize(&self) -> Result<Arc<Vec<u32>>, &'static str> {
        match self {
            Self::Raw(words) => Ok(Arc::clone(words)),
            Self::Zstd {
                compressed,
                word_count,
                live,
            } => {
                if let Some(words) = live.get() {
                    return Ok(words);
                }
                let started = Instant::now();
                let compressed = compressed.read()?;
                let expected_bytes = word_count
                    .checked_mul(4)
                    .ok_or("SPIR-V word count overflow")?;
                let mut decoder = zstd::stream::read::Decoder::with_buffer(compressed.as_ref())
                    .map_err(|_| "corrupt zstd SPIR-V stream")?
                    .single_frame();

                let initial_reserve =
                    expected_bytes.min(compressed.len().saturating_mul(8).max(4096));
                let mut decoded = Vec::new();
                if initial_reserve > 0 {
                    decoded
                        .try_reserve_exact(initial_reserve)
                        .map_err(|_| "SPIR-V decompression buffer allocation failed")?;
                }

                let mut scratch = [0u8; DECOMPRESS_SCRATCH_BYTES];
                {
                    let mut limited = decoder
                        .by_ref()
                        .take((expected_bytes as u64).saturating_add(1));
                    loop {
                        let n = limited
                            .read(&mut scratch)
                            .map_err(|_| "corrupt zstd SPIR-V stream")?;
                        if n == 0 {
                            break;
                        }
                        let new_len = decoded
                            .len()
                            .checked_add(n)
                            .ok_or("decompressed SPIR-V length overflow")?;
                        if new_len > expected_bytes {
                            return Err("decompressed SPIR-V length mismatch");
                        }
                        if decoded.capacity() - decoded.len() < n {
                            let remaining = expected_bytes - decoded.len();
                            let grow = decoded.len().max(n).min(remaining);
                            decoded
                                .try_reserve(grow)
                                .or_else(|_| decoded.try_reserve_exact(n))
                                .map_err(|_| "SPIR-V decompression buffer allocation failed")?;
                        }
                        decoded.extend_from_slice(&scratch[..n]);
                    }
                }

                if decoded.len() != expected_bytes {
                    return Err("decompressed SPIR-V length mismatch");
                }
                if !decoder.finish().is_empty() {
                    return Err("trailing bytes in zstd SPIR-V stream");
                }

                let mut words = Vec::new();
                words
                    .try_reserve_exact(*word_count)
                    .map_err(|_| "SPIR-V word buffer allocation failed")?;
                for chunk in decoded.chunks_exact(4) {
                    words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                DECOMPRESS_COUNT.fetch_add(1, Ordering::Relaxed);
                DECOMPRESS_US.fetch_add(
                    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
                Ok(live.publish(Arc::new(words)))
            }
        }
    }

    /// Logical number of SPIR-V `u32` words without decompressing.
    #[inline]
    pub(crate) fn word_count(&self) -> usize {
        match self {
            Self::Raw(words) => words.len(),
            Self::Zstd { word_count, .. } => *word_count,
        }
    }

    /// Payload bytes held in memory: compressed bytes for [`Self::Zstd`], none once they have
    /// left for the scratch file, raw bytes for [`Self::Raw`].
    #[inline]
    pub(crate) fn in_memory_compressed_bytes(&self) -> usize {
        match self {
            Self::Raw(words) => words.len().saturating_mul(4),
            Self::Zstd { compressed, .. } => compressed.in_memory(),
        }
    }

    /// Logical uncompressed byte size (`word_count * 4`).
    #[inline]
    pub(crate) fn in_memory_uncompressed_bytes(&self) -> usize {
        self.word_count().saturating_mul(4)
    }

    /// Whether this entry is stored zstd-compressed in memory.
    #[cfg(test)]
    #[inline]
    pub(crate) fn is_compressed(&self) -> bool {
        matches!(self, Self::Zstd { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::SPIRV_MAGIC;

    fn repetitive_words(word_count: usize, tag: u32) -> Vec<u32> {
        let mut words = vec![SPIRV_MAGIC, 0x0001_0600, tag, 1, 0];
        let pattern = [0x0004_0015u32, 0x0001_0000, 0x0002_0020, 0x0000_0042];
        while words.len() < word_count {
            words.push(pattern[words.len() % pattern.len()]);
        }
        words
    }

    fn incompressible_words(word_count: usize, seed: u32) -> Vec<u32> {
        let mut words = vec![SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let mut state = seed.wrapping_add(0x9E37_79B9);
        while words.len() < word_count {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state);
        }
        words
    }

    #[test]
    fn raw_below_threshold_keeps_same_arc_and_bytes() {
        // 1023 words = 4092 bytes (< 4096)
        let original = Arc::new(repetitive_words(1023, 7));
        let store = SpirvWordStore::from_words(Arc::clone(&original));
        assert!(!store.is_compressed());
        assert_eq!(store.word_count(), 1023);
        assert_eq!(store.in_memory_compressed_bytes(), 1023 * 4);
        assert_eq!(store.in_memory_uncompressed_bytes(), 1023 * 4);

        let materialized = store.materialize().expect("raw materialize");
        assert!(Arc::ptr_eq(&materialized, &original));
        assert_eq!(*materialized, *original);
    }

    #[test]
    fn zstd_large_repetitive_round_trips_bit_identically() {
        // 4096 words = 16 KiB (>= 4 KiB)
        let original = Arc::new(repetitive_words(4096, 42));
        let store = SpirvWordStore::from_words(Arc::clone(&original));
        assert!(store.is_compressed());
        assert_eq!(store.word_count(), 4096);
        assert_eq!(store.in_memory_uncompressed_bytes(), 4096 * 4);
        assert!(store.in_memory_compressed_bytes() < store.in_memory_uncompressed_bytes() / 2);

        let materialized = store.materialize().expect("zstd materialize");
        assert_eq!(*materialized, *original);
    }

    #[test]
    fn incompressible_large_module_stays_raw() {
        // 2048 words = 8 KiB pseudo-random (incompressible)
        let original = Arc::new(incompressible_words(2048, 0x1234_5678));
        let store = SpirvWordStore::from_words(Arc::clone(&original));
        assert!(!store.is_compressed());
        assert_eq!(store.word_count(), 2048);
        assert_eq!(store.in_memory_compressed_bytes(), 2048 * 4);
        assert_eq!(store.in_memory_uncompressed_bytes(), 2048 * 4);

        let materialized = store.materialize().expect("incompressible materialize");
        assert!(Arc::ptr_eq(&materialized, &original));
        assert_eq!(*materialized, *original);
    }

    #[test]
    fn zstd_hits_share_live_words_and_free_them_after_the_last_drop() {
        let original = Arc::new(repetitive_words(4096, 3));
        let expected = (*original).clone();
        let store = SpirvWordStore::from_words(Arc::clone(&original));
        assert!(store.is_compressed());

        // The words the store was built from are reused while their holder lives.
        let first = store.materialize().expect("first hit");
        assert!(Arc::ptr_eq(&first, &original));
        let built_from = Arc::downgrade(&original);
        drop((original, first));
        assert!(
            built_from.upgrade().is_none(),
            "the memo must not keep words"
        );

        // With no holder left, two live hits (one through a cloned store) share one copy.
        let a = store.materialize().expect("decompress");
        let b = store.clone().materialize().expect("shared hit");
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(*a, expected);

        let decoded = Arc::downgrade(&a);
        drop((a, b));
        assert!(decoded.upgrade().is_none(), "the memo must not keep words");
        assert_eq!(*store.materialize().expect("later hit"), expected);
    }

    #[test]
    fn racing_zstd_hits_settle_on_one_copy() {
        let expected = repetitive_words(16 * 1024, 4);
        let store = SpirvWordStore::from_words(Arc::new(expected.clone()));
        let barrier = std::sync::Barrier::new(8);
        for _ in 0..16 {
            let results: Vec<_> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..8)
                    .map(|_| {
                        scope.spawn(|| {
                            barrier.wait();
                            store.materialize().expect("racing hit")
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            assert!(results.iter().all(|w| Arc::ptr_eq(w, &results[0])));
            assert_eq!(*results[0], expected);
        }
    }

    #[test]
    fn corrupt_or_mismatched_zstd_store_fails_closed() {
        // Garbage frame bytes.
        let garbage = SpirvWordStore::Zstd {
            compressed: ColdBytes::from(b"not-valid-zstd".as_slice()),
            word_count: 1024,
            live: LiveWords::default(),
        };
        assert!(garbage.materialize().is_err());

        // Valid frame with wrong word_count (truncated and expanded).
        let raw_bytes = vec![0u8; 4096];
        let compressed: Arc<[u8]> =
            Arc::from(zstd::bulk::compress(&raw_bytes, SPIRV_ZSTD_LEVEL).expect("compress"));
        let whole = ColdBytes::from(Arc::clone(&compressed));
        let too_many = SpirvWordStore::Zstd {
            compressed: whole.clone(),
            word_count: 1025,
            live: LiveWords::default(),
        };
        assert!(too_many.materialize().is_err());

        let too_few = SpirvWordStore::Zstd {
            compressed: whole.clone(),
            word_count: 1023,
            live: LiveWords::default(),
        };
        assert!(too_few.materialize().is_err());

        // Valid frame with trailing garbage byte.
        let mut with_trailing = compressed.to_vec();
        with_trailing.push(0xAB);
        let trailing = SpirvWordStore::Zstd {
            compressed: ColdBytes::from(with_trailing.as_slice()),
            word_count: 1024,
            live: LiveWords::default(),
        };
        assert!(trailing.materialize().is_err());
    }
}
