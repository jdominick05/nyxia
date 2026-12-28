//! Retained CPU baselines of guest-backed textures (`last_flushed`, raw tiled baseline).

use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Live baseline bytes of one device, split by guest texture tiling.
#[derive(Debug, Default)]
pub(crate) struct BaselineCounters {
    linear: AtomicU64,
    tiled: AtomicU64,
}

impl BaselineCounters {
    /// `(linear, tiled)` live bytes.
    pub(crate) fn bytes(&self) -> (u64, u64) {
        (
            self.linear.load(Ordering::Relaxed),
            self.tiled.load(Ordering::Relaxed),
        )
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
