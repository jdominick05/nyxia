//! Generic weak-valued canonical registry used by the mesh and compute PSO deduplication.
//!
//! This is the same scheme as [`crate::graphics_pso_registry`]: the registry interns a fully built
//! candidate under a canonical key and hands back the live shared `Arc<T>` for that key, while
//! every guest `Create*PipelineState` call still returns its own `ID3D12PipelineState` COM object.
//!
//! * Entries are `Weak`: the registry never keeps a template alive. A [`RegistryGuard`] stored
//!   inside the registered value removes the entry when the last strong reference goes away, so
//!   dead templates are never leaked.
//! * The registry mutex only guards map operations. No host pipeline creation ever runs under it.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex, Weak};

type RegistryMap<K, T> = HashMap<Arc<K>, Weak<T>>;

/// Weak-valued canonical registry of live shared templates keyed by `K`.
pub(crate) struct CanonicalRegistry<K, T> {
    map: Arc<Mutex<RegistryMap<K, T>>>,
}

impl<K, T> Default for CanonicalRegistry<K, T> {
    fn default() -> Self {
        Self {
            map: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

/// Drop guard owned by a registered template; removes the template's (by then dead) entry.
pub(crate) struct RegistryGuard<K: Eq + Hash, T> {
    map: Weak<Mutex<RegistryMap<K, T>>>,
    key: Arc<K>,
}

impl<K: Eq + Hash, T> Drop for RegistryGuard<K, T> {
    fn drop(&mut self) {
        let Some(map) = self.map.upgrade() else {
            return;
        };
        let mut guard = map.lock().unwrap_or_else(|p| p.into_inner());
        // A newer live template may already have replaced our dead entry for the same key.
        if guard
            .get(&*self.key)
            .is_some_and(|weak| weak.strong_count() == 0)
        {
            guard.remove(&*self.key);
        }
    }
}

impl<K: Eq + Hash, T> CanonicalRegistry<K, T> {
    /// Intern `candidate` under `key`: return the live shared template for the key, or register
    /// `candidate` as the new canonical template (calling `attach` so it can store the drop
    /// guard). The `bool` is `true` for a registry miss.
    ///
    /// The registry lock is held only for the map lookup/insert; callers create host pipelines
    /// afterwards, outside any registry lock.
    pub(crate) fn intern(
        &self,
        key: K,
        mut candidate: T,
        attach: impl FnOnce(&mut T, RegistryGuard<K, T>),
    ) -> (Arc<T>, bool) {
        let key = Arc::new(key);
        let mut map = self.map.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(existing) = map.get(&*key).and_then(Weak::upgrade) {
            drop(map);
            return (existing, false);
        }
        attach(
            &mut candidate,
            RegistryGuard {
                map: Arc::downgrade(&self.map),
                key: Arc::clone(&key),
            },
        );
        let shared = Arc::new(candidate);
        map.insert(key, Arc::downgrade(&shared));
        drop(map);
        (shared, true)
    }

    /// The live shared template for `key`, if any (never registers anything).
    ///
    /// Lets callers skip building an expensive candidate on a hit; a racing miss simply falls
    /// back to [`Self::intern`], which re-checks under the same lock.
    pub(crate) fn get(&self, key: &K) -> Option<Arc<T>> {
        self.map
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(key)
            .and_then(Weak::upgrade)
    }

    /// Number of registry entries (live or not yet cleaned up).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn entry_count(&self) -> usize {
        self.map.lock().unwrap_or_else(|p| p.into_inner()).len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Item {
        value: u32,
        guard: Option<RegistryGuard<u32, Item>>,
    }

    fn intern(reg: &CanonicalRegistry<u32, Item>, key: u32, value: u32) -> (Arc<Item>, bool) {
        reg.intern(key, Item { value, guard: None }, |item, guard| {
            item.guard = Some(guard);
        })
    }

    #[test]
    fn intern_shares_live_entries_and_cleans_up_dead_ones() {
        let reg = CanonicalRegistry::<u32, Item>::default();
        let (a, a_new) = intern(&reg, 1, 10);
        let (b, b_new) = intern(&reg, 1, 99);
        assert!(a_new && !b_new);
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(
            b.value, 10,
            "the first registered candidate stays canonical"
        );
        assert!(Arc::ptr_eq(&reg.get(&1).expect("live"), &a));
        assert!(reg.get(&2).is_none());
        let (c, c_new) = intern(&reg, 2, 20);
        assert!(c_new && !Arc::ptr_eq(&a, &c));
        assert_eq!(reg.entry_count(), 2);

        drop(a);
        assert_eq!(reg.entry_count(), 2, "another owner still holds the entry");
        drop(b);
        assert_eq!(reg.entry_count(), 1);
        drop(c);
        assert_eq!(reg.entry_count(), 0);

        assert!(reg.get(&1).is_none(), "dead entries are never returned");
        let (d, d_new) = intern(&reg, 1, 30);
        assert!(d_new);
        assert_eq!(d.value, 30);
        assert!(d.guard.is_some());
    }

    #[test]
    fn stale_guard_never_removes_a_live_replacement_entry() {
        let reg = CanonicalRegistry::<u32, Item>::default();
        let (a, _) = intern(&reg, 1, 10);
        let key = Arc::new(1u32);
        let replacement = {
            let mut map = reg.map.lock().unwrap();
            let fresh = Arc::new(Item {
                value: 11,
                guard: None,
            });
            map.insert(Arc::clone(&key), Arc::downgrade(&fresh));
            fresh
        };
        drop(RegistryGuard::<u32, Item> {
            map: Arc::downgrade(&reg.map),
            key: Arc::clone(&key),
        });
        assert_eq!(
            reg.entry_count(),
            1,
            "live entry must survive a stale guard"
        );
        drop(replacement);
        drop(a);
    }
}
