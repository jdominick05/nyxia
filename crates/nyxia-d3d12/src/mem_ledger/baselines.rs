//! Retained CPU baselines of guest-backed textures (`last_flushed`, raw tiled baseline).

use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Bytes of spare snapshot buffers one device keeps.
pub(crate) const SPARE_SNAPSHOT_LIMIT: u64 = 64 * 1024 * 1024;

/// Live baseline bytes of one device, split by guest texture tiling.
#[derive(Debug, Default)]
pub(crate) struct BaselineCounters {
    linear: AtomicU64,
    tiled: AtomicU64,
    spare: AtomicU64,
}

impl BaselineCounters {
    /// Bytes held in spare snapshot buffers, on top of the baselines.
    #[cfg(test)]
    pub(crate) fn spare_bytes(&self) -> u64 {
        self.spare.load(Ordering::Relaxed)
    }

    /// `(linear, tiled)` live bytes.
    pub(crate) fn bytes(&self) -> (u64, u64) {
        (
            self.linear.load(Ordering::Relaxed),
            self.tiled.load(Ordering::Relaxed),
        )
    }
}

/// A buffer kept between uploads so the next snapshot needs no allocation, counted until
/// dropped.
pub(crate) struct SpareBytes {
    data: Vec<u8>,
    counters: Arc<BaselineCounters>,
}

impl SpareBytes {
    /// Keep `data`, or drop it when the device already holds [`SPARE_SNAPSHOT_LIMIT`].
    pub(crate) fn keep(data: Vec<u8>, counters: &Arc<BaselineCounters>) -> Option<Self> {
        let size = data.capacity() as u64;
        counters
            .spare
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
                held.checked_add(size)
                    .filter(|&total| total <= SPARE_SNAPSHOT_LIMIT)
            })
            .ok()?;
        crate::frame_cost::add_upload_spare_bytes(size as i64);
        Some(Self {
            data,
            counters: Arc::clone(counters),
        })
    }

    #[cfg(test)]
    pub(crate) fn address(&self) -> usize {
        self.data.as_ptr() as usize
    }

    /// The buffer, emptied and no longer counted.
    pub(crate) fn take(mut self) -> Vec<u8> {
        let mut data = std::mem::take(&mut self.data);
        self.uncount(data.capacity());
        data.clear();
        data
    }

    fn uncount(&self, size: usize) {
        self.counters
            .spare
            .fetch_sub(size as u64, Ordering::Relaxed);
        crate::frame_cost::add_upload_spare_bytes(-(size as i64));
    }
}

impl Drop for SpareBytes {
    fn drop(&mut self) {
        // `take` leaves an empty vector, which counts nothing.
        self.uncount(self.data.capacity());
    }
}

/// A fixed-length byte buffer counted in [`BaselineCounters`] until dropped.
///
/// It dereferences to a slice, so its length cannot change behind the counter's back.
pub(crate) struct TrackedBytes {
    data: Vec<u8>,
    counters: Arc<BaselineCounters>,
    tiled: bool,
}

impl TrackedBytes {
    pub(crate) fn zeroed(len: usize, counters: &Arc<BaselineCounters>, tiled: bool) -> Self {
        let this = Self {
            data: vec![0u8; len],
            counters: Arc::clone(counters),
            tiled,
        };
        this.counter().fetch_add(len as u64, Ordering::Relaxed);
        crate::trace::resource_memory_profile().record_texture_cpu_shadow_alloc(len as u64);
        this
    }

    /// Exchange contents with a buffer of the same length, so that a snapshot becomes the
    /// baseline without a copy. Returns `false`, changing nothing, for another length.
    pub(crate) fn swap_data(&mut self, other: &mut Vec<u8>) -> bool {
        if other.len() != self.data.len() {
            return false;
        }
        std::mem::swap(&mut self.data, other);
        true
    }

    fn counter(&self) -> &AtomicU64 {
        if self.tiled {
            &self.counters.tiled
        } else {
            &self.counters.linear
        }
    }
}

impl Deref for TrackedBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.data
    }
}

impl DerefMut for TrackedBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }
}

impl Drop for TrackedBytes {
    fn drop(&mut self) {
        self.counter()
            .fetch_sub(self.data.len() as u64, Ordering::Relaxed);
        crate::trace::resource_memory_profile()
            .record_texture_cpu_shadow_free(self.data.len() as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spare_buffers_stop_at_the_device_limit_and_uncount_when_given_back() {
        let counters = Arc::new(BaselineCounters::default());
        let half = SPARE_SNAPSHOT_LIMIT as usize / 2;
        let keep = |size: usize| SpareBytes::keep(Vec::with_capacity(size), &counters);

        let first = keep(half).expect("first half");
        let second = keep(half).expect("second half");
        assert_eq!(counters.spare_bytes(), SPARE_SNAPSHOT_LIMIT);
        assert!(keep(1).is_none());
        assert_eq!(counters.spare_bytes(), SPARE_SNAPSHOT_LIMIT);

        drop(first);
        assert_eq!(counters.spare_bytes(), half as u64);
        assert!(keep(half + 1).is_none());
        let buffer = second.take();
        assert!(buffer.is_empty() && buffer.capacity() >= half);
        assert_eq!(counters.spare_bytes(), 0);
    }
}
