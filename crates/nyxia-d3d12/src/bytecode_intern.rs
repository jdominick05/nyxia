//! One shared copy of each distinct guest shader blob retained by pending pipeline translations.
//!
//! The table holds weak references only, so a blob is freed when its last holder drops it. The
//! allocation is `Arc<Box<[u8]>>` rather than `Arc<[u8]>` for that reason: a weak reference to an
//! `Arc<[u8]>` keeps the bytes themselves allocated.

use std::collections::HashMap;
use std::ops::Deref;
use std::sync::{Arc, LazyLock, Mutex, Weak};

/// Smallest key count at which the table is swept for dead entries.
const MIN_SWEEP_LEN: usize = 64;

/// Immutable guest bytecode, shared between every holder of the same content.
#[derive(Clone, Debug)]
pub(crate) struct SharedBytecode(Arc<Box<[u8]>>);

impl SharedBytecode {
    /// Return the process-wide copy of `bytes`, whose content digest is `digest`.
    pub(crate) fn intern(digest: [u8; 32], bytes: &[u8]) -> Self {
        static PROCESS: LazyLock<BytecodeInterner> = LazyLock::new(BytecodeInterner::default);
        PROCESS.intern(digest, bytes)
    }
}

impl Deref for SharedBytecode {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}

/// An unshared copy, for tests that build pending translations directly.
#[cfg(test)]
impl From<&[u8]> for SharedBytecode {
    fn from(bytes: &[u8]) -> Self {
        Self(Arc::new(Box::from(bytes)))
    }
}

#[derive(Default)]
struct Table {
    /// Digest to the blobs seen under it. More than one only if digests collide.
    buckets: HashMap<[u8; 32], Vec<Weak<Box<[u8]>>>>,
    /// Key count that triggers the next sweep, so dead keys stay proportional to live ones.
    sweep_at: usize,
}

impl Table {
    fn sweep_if_due(&mut self) {
        if self.buckets.len() < self.sweep_at.max(MIN_SWEEP_LEN) {
            return;
        }
        self.buckets.retain(|_, bucket| {
            bucket.retain(|blob| blob.strong_count() > 0);
            !bucket.is_empty()
        });
        self.sweep_at = self.buckets.len().saturating_mul(2);
    }
}

/// Weak intern table. The lock is never held while bytes are copied or compared.
#[derive(Default)]
struct BytecodeInterner {
    table: Mutex<Table>,
}

impl BytecodeInterner {
    fn intern(&self, digest: [u8; 32], bytes: &[u8]) -> SharedBytecode {
        // Candidates already found to hold different bytes.
        let mut rejected: Vec<Arc<Box<[u8]>>> = Vec::new();
        let mut copy: Option<Arc<Box<[u8]>>> = None;
        loop {
            let candidate = {
                let mut table = self.table.lock().unwrap_or_else(|p| p.into_inner());
                table.sweep_if_due();
                let bucket = table.buckets.entry(digest).or_default();
                bucket.retain(|blob| blob.strong_count() > 0);
                let unseen = bucket
                    .iter()
                    .filter_map(Weak::upgrade)
                    .find(|blob| !rejected.iter().any(|seen| Arc::ptr_eq(seen, blob)));
                if unseen.is_none()
                    && let Some(copy) = &copy
                {
                    bucket.push(Arc::downgrade(copy));
                    return SharedBytecode(Arc::clone(copy));
                }
                unseen
            };
            match candidate {
                // Slice equality checks the length before the contents.
                Some(blob) if **blob == *bytes => return SharedBytecode(blob),
                Some(blob) => rejected.push(blob),
                // Copy outside the lock, then look again in case another thread got there first.
                None => copy = Some(Arc::new(Box::from(bytes))),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same_allocation(a: &SharedBytecode, b: &SharedBytecode) -> bool {
        Arc::ptr_eq(&a.0, &b.0)
    }

    #[test]
    fn identical_bytes_share_one_allocation() {
        let interner = BytecodeInterner::default();
        let bytes = vec![7u8; 4096];
        let a = interner.intern([1; 32], &bytes);
        let b = interner.intern([1; 32], &bytes.clone());
        assert!(same_allocation(&a, &b));
        assert_eq!(&*a, &bytes[..]);
    }

    #[test]
    fn equal_digest_with_different_bytes_does_not_share() {
        let interner = BytecodeInterner::default();
        let a = interner.intern([1; 32], &[1, 2, 3, 4]);
        let same_len = interner.intern([1; 32], &[1, 2, 3, 5]);
        let prefix = interner.intern([1; 32], &[1, 2, 3]);
        assert!(!same_allocation(&a, &same_len));
        assert!(!same_allocation(&a, &prefix));
        assert_eq!(&*a, &[1, 2, 3, 4]);
        assert_eq!(&*same_len, &[1, 2, 3, 5]);
        assert_eq!(&*prefix, &[1, 2, 3]);
        // Each colliding blob is still found again.
        assert!(same_allocation(
            &same_len,
            &interner.intern([1; 32], &[1, 2, 3, 5])
        ));
    }

    #[test]
    fn last_drop_frees_the_bytes_and_dead_entries_are_pruned() {
        let interner = BytecodeInterner::default();
        let a = interner.intern([1; 32], &[9; 128]);
        let b = interner.intern([1; 32], &[9; 128]);
        let watch = Arc::downgrade(&a.0);
        drop(a);
        assert!(watch.upgrade().is_some());
        drop(b);
        assert!(watch.upgrade().is_none());

        // Dead keys do not accumulate, and a live blob survives the sweeps.
        let kept = interner.intern([0xFF; 32], b"kept");
        for i in 0..(MIN_SWEEP_LEN as u32 * 8) {
            let mut digest = [0u8; 32];
            digest[..4].copy_from_slice(&i.to_le_bytes());
            drop(interner.intern(digest, &i.to_le_bytes()));
        }
        assert!(interner.table.lock().unwrap().buckets.len() <= MIN_SWEEP_LEN);
        assert!(same_allocation(
            &kept,
            &interner.intern([0xFF; 32], b"kept")
        ));
    }

    #[test]
    fn racing_interns_settle_on_one_allocation() {
        let interner = BytecodeInterner::default();
        let bytes = vec![3u8; 64 * 1024];
        let barrier = std::sync::Barrier::new(8);
        for _ in 0..16 {
            let results: Vec<_> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..8)
                    .map(|_| {
                        scope.spawn(|| {
                            barrier.wait();
                            interner.intern([2; 32], &bytes)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            assert!(results.iter().all(|r| same_allocation(r, &results[0])));
        }
    }
}
