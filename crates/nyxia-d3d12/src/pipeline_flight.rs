//! Reusable per-key single-flight materializer for host pipeline objects.
//!
//! [`SingleFlightMap`] caches `K -> V` results of an expensive, fallible `create` closure (for
//! example a host Vulkan pipeline compile keyed by primitive topology) with these guarantees:
//!
//! * **No lock is held across `create`.** The internal state mutex guards only map lookups and
//!   inserts; the compile itself runs unlocked, so unrelated keys compile in parallel and
//!   readers of already-materialized keys never wait on a compile.
//! * **Per-key single flight.** Concurrent callers for the same missing key elect one *leader*
//!   that runs `create`; the others block on a condvar-backed slot and receive the leader's
//!   result (the `InFlightSlot` + `Condvar` pattern used by `ShaderCache`).
//! * **Only deterministic failures are latched.** A failed `create` is delivered to every waiter
//!   of that flight. If the error is on the explicit [`is_deterministic_pipeline_error`]
//!   allowlist (the same inputs can never succeed) it is memoized per key and returned in O(1)
//!   by later calls; every other error (out of memory, device lost, timeouts, unknown future
//!   variants) is forgotten, so a later call retries.
//! * **Leader panics unblock waiters.** If `create` unwinds, waiters receive
//!   [`GpuError::InvalidArgument`] instead of hanging and the key is retried by the next caller
//!   (a panic is never latched).
//!
//! Lock hierarchy: callers may hold their own outer locks (for example a command-list recording
//! mutex) while calling in, because the leader never acquires any caller-owned lock. The
//! internal `state` mutex and per-flight slot mutex are leaf locks.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Condvar, Mutex};

use gantry_host_api::{GpuError, GpuResult};

/// How a [`SingleFlightMap::get_or_materialize`] call obtained its value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FlightRole {
    /// The value was already materialized; no waiting or creation happened.
    Hit,
    /// This caller ran `create` (and published the result).
    Led,
    /// This caller waited for another thread's in-flight `create`.
    Waited,
}

enum SlotState<V> {
    Pending,
    Done(GpuResult<V>),
}

struct InFlightSlot<V> {
    state: Mutex<SlotState<V>>,
    ready: Condvar,
}

impl<V: Clone> InFlightSlot<V> {
    fn new() -> Self {
        Self {
            state: Mutex::new(SlotState::Pending),
            ready: Condvar::new(),
        }
    }

    fn resolve(&self, result: GpuResult<V>) {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        *guard = SlotState::Done(result);
        drop(guard);
        self.ready.notify_all();
    }

    fn wait(&self) -> GpuResult<V> {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            match &*guard {
                SlotState::Pending => {
                    guard = self.ready.wait(guard).unwrap_or_else(|p| p.into_inner());
                }
                SlotState::Done(result) => return result.clone(),
            }
        }
    }
}

/// Whether a host pipeline creation error is a pure function of the pipeline inputs, so retrying
/// the identical create can never succeed and the failure may be memoized.
///
/// This is an explicit allowlist: anything not listed (`OutOfMemory`, `DeviceLost`, `Timeout`,
/// `SurfaceLost`, `OutOfDate`, and any future variant) stays retryable. A transient error that
/// is wrongly left uncached only costs a retry; a transient error wrongly latched would be
/// permanent.
#[must_use]
pub(crate) fn is_deterministic_pipeline_error(err: &GpuError) -> bool {
    matches!(
        err,
        GpuError::InvalidArgument(_)
            | GpuError::Unsupported(_)
            | GpuError::InvalidHandle
            | GpuError::OutOfRange
    )
}

struct FlightState<K, V> {
    ready: HashMap<K, V>,
    /// Memoized deterministic failures (see [`is_deterministic_pipeline_error`]).
    failed: HashMap<K, GpuError>,
    in_flight: HashMap<K, Arc<InFlightSlot<V>>>,
}

/// Concurrent `K -> V` cache with per-key single-flight materialization.
pub(crate) struct SingleFlightMap<K, V> {
    state: Mutex<FlightState<K, V>>,
}

impl<K, V> Default for SingleFlightMap<K, V> {
    fn default() -> Self {
        Self {
            state: Mutex::new(FlightState {
                ready: HashMap::new(),
                failed: HashMap::new(),
                in_flight: HashMap::new(),
            }),
        }
    }
}

/// Removes the in-flight registration and wakes waiters if the leader unwinds.
struct LeaderGuard<'a, K: Eq + Hash + Clone, V: Clone> {
    map: &'a SingleFlightMap<K, V>,
    key: K,
    slot: Arc<InFlightSlot<V>>,
    finished: bool,
}

impl<K: Eq + Hash + Clone, V: Clone> LeaderGuard<'_, K, V> {
    /// Publish `result` (successes into `ready`, deterministic failures into `failed`), retire
    /// the flight, and wake waiters.
    fn finish(mut self, result: GpuResult<V>) -> GpuResult<V> {
        {
            let mut state = self.map.lock_state();
            match &result {
                Ok(value) => {
                    state.ready.insert(self.key.clone(), value.clone());
                }
                Err(err) if is_deterministic_pipeline_error(err) => {
                    state.failed.insert(self.key.clone(), *err);
                }
                Err(_) => {}
            }
            state.in_flight.remove(&self.key);
        }
        self.slot.resolve(result.clone());
        // Only mark finished once the result is published and waiters are woken, so `Drop`
        // still unwinds waiters if anything above panics.
        self.finished = true;
        result
    }
}

impl<K: Eq + Hash + Clone, V: Clone> Drop for LeaderGuard<'_, K, V> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        self.map.lock_state().in_flight.remove(&self.key);
        self.slot.resolve(Err(GpuError::InvalidArgument(
            "pipeline materialization panicked",
        )));
    }
}

impl<K: Eq + Hash + Clone, V: Clone> SingleFlightMap<K, V> {
    /// Create an empty map.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Create a map pre-seeded with already materialized entries.
    pub(crate) fn from_ready(ready: HashMap<K, V>) -> Self {
        Self {
            state: Mutex::new(FlightState {
                ready,
                failed: HashMap::new(),
                in_flight: HashMap::new(),
            }),
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, FlightState<K, V>> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Return the materialized value for `key`, if any.
    pub(crate) fn get(&self, key: &K) -> Option<V> {
        self.lock_state().ready.get(key).cloned()
    }

    /// Return the memoized deterministic failure for `key`, if one is latched.
    ///
    /// Lets callers tell a latched re-bind (no host work, nothing to count or trace) from a fresh
    /// failure.
    pub(crate) fn failed(&self, key: &K) -> Option<GpuError> {
        self.lock_state().failed.get(key).copied()
    }

    /// Number of materialized entries.
    pub(crate) fn len(&self) -> usize {
        self.lock_state().ready.len()
    }

    /// Return the materialized value for `key`, or run `create` exactly once across all
    /// concurrent callers of that key and return its result.
    ///
    /// `create` runs with **no** internal lock held. A latched deterministic failure is returned
    /// immediately without running `create`.
    pub(crate) fn get_or_materialize<F>(&self, key: K, create: F) -> GpuResult<(V, FlightRole)>
    where
        F: FnOnce() -> GpuResult<V>,
    {
        self.get_or_materialize_with_block_hook(key, |_| (), create)
    }

    /// Like [`Self::get_or_materialize`], invoking `on_block(is_leader)` only when the caller
    /// must either wait on an in-flight compile (`is_leader == false`) or run `create` itself
    /// (`is_leader == true`). The returned RAII guard is held strictly for the blocking wait or
    /// compile (including on panic or error) and is **never** called on ready hits or latched
    /// failures.
    pub(crate) fn get_or_materialize_with_block_hook<F, B, G>(
        &self,
        key: K,
        on_block: B,
        create: F,
    ) -> GpuResult<(V, FlightRole)>
    where
        F: FnOnce() -> GpuResult<V>,
        B: FnOnce(bool) -> G,
    {
        let slot = {
            let mut state = self.lock_state();
            if let Some(value) = state.ready.get(&key) {
                return Ok((value.clone(), FlightRole::Hit));
            }
            if let Some(err) = state.failed.get(&key) {
                return Err(*err);
            }
            if let Some(slot) = state.in_flight.get(&key) {
                let slot = Arc::clone(slot);
                drop(state);
                let _block_guard = on_block(false);
                let _cost = crate::frame_cost::scope(crate::frame_cost::Category::PipelineWait);
                return slot.wait().map(|value| (value, FlightRole::Waited));
            }
            let slot = Arc::new(InFlightSlot::new());
            state.in_flight.insert(key.clone(), Arc::clone(&slot));
            slot
        };
        let _block_guard = on_block(true);
        let leader = LeaderGuard {
            map: self,
            key,
            slot,
            finished: false,
        };
        let result = create();
        leader.finish(result).map(|value| (value, FlightRole::Led))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[test]
    fn hit_after_lead_and_transient_failures_are_not_cached() {
        let map: SingleFlightMap<u32, u64> = SingleFlightMap::new();
        let (v, role) = map.get_or_materialize(1, || Ok(10)).unwrap();
        assert_eq!((v, role), (10, FlightRole::Led));
        let (v, role) = map
            .get_or_materialize(1, || panic!("must not run"))
            .unwrap();
        assert_eq!((v, role), (10, FlightRole::Hit));
        assert_eq!(map.get(&1), Some(10));

        let err = map
            .get_or_materialize(2, || Err(GpuError::OutOfMemory))
            .unwrap_err();
        assert_eq!(err, GpuError::OutOfMemory);
        assert_eq!(map.get(&2), None);
        let (v, role) = map.get_or_materialize(2, || Ok(20)).unwrap();
        assert_eq!((v, role), (20, FlightRole::Led));
        assert_eq!(map.len(), 2);
    }

    #[test]
    fn concurrent_same_key_runs_create_once_and_shares_result() {
        let map: Arc<SingleFlightMap<u32, u64>> = Arc::new(SingleFlightMap::new());
        let creates = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(std::sync::Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let map = Arc::clone(&map);
                let creates = Arc::clone(&creates);
                let started = Arc::clone(&started);
                std::thread::spawn(move || {
                    started.wait();
                    map.get_or_materialize(7, || {
                        creates.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(50));
                        Ok(70)
                    })
                    .unwrap()
                })
            })
            .collect();
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(creates.load(Ordering::SeqCst), 1);
        assert!(results.iter().all(|(v, _)| *v == 70));
        assert_eq!(
            results
                .iter()
                .filter(|(_, r)| *r == FlightRole::Led)
                .count(),
            1
        );
    }

    #[test]
    fn create_runs_without_holding_the_state_lock() {
        let map: SingleFlightMap<u32, u64> = SingleFlightMap::new();
        // Reading another key (and re-entering a hit) from inside `create` would deadlock if the
        // state mutex were held across the compile.
        map.get_or_materialize(1, || Ok(1)).unwrap();
        let (v, _) = map
            .get_or_materialize(2, || {
                assert_eq!(map.get(&1), Some(1));
                let (inner, role) = map.get_or_materialize(1, || panic!("hit")).unwrap();
                assert_eq!(role, FlightRole::Hit);
                Ok(inner + 1)
            })
            .unwrap();
        assert_eq!(v, 2);
    }

    #[test]
    fn leader_failure_reaches_waiters_and_panic_unblocks_them() {
        let map: Arc<SingleFlightMap<u32, u64>> = Arc::new(SingleFlightMap::new());
        let gate = nyxia_os::test_wait::BoundedBarrier::new(2);
        let _abort = gate.abort_guard();
        let leader = {
            let map = Arc::clone(&map);
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                map.get_or_materialize(3, || {
                    gate.wait("single-flight leader entered create");
                    std::thread::sleep(Duration::from_millis(50));
                    Err(GpuError::Unsupported("subgroup size"))
                })
            })
        };
        gate.wait("single-flight leader entered create");
        // The leader is inside `create` now; this caller joins its flight.
        let waited = map.get_or_materialize(3, || Ok(99));
        let led = leader.join().unwrap();
        assert_eq!(led.unwrap_err(), GpuError::Unsupported("subgroup size"));
        // Either we joined the failing flight, or it had already retired and the deterministic
        // failure was latched; both observe the leader's error.
        assert_eq!(waited.unwrap_err(), GpuError::Unsupported("subgroup size"));
        assert_eq!(map.failed(&3), Some(GpuError::Unsupported("subgroup size")));

        let map2: Arc<SingleFlightMap<u32, u64>> = Arc::new(SingleFlightMap::new());
        let panicked = {
            let map2 = Arc::clone(&map2);
            std::thread::spawn(move || {
                let _ = map2.get_or_materialize(5, || panic!("boom"));
            })
            .join()
        };
        assert!(panicked.is_err());
        let (v, role) = map2.get_or_materialize(5, || Ok(55)).unwrap();
        assert_eq!((v, role), (55, FlightRole::Led));
        assert_eq!(map2.failed(&5), None);
    }

    #[test]
    fn deterministic_failures_latch_and_skip_create() {
        let deterministic = [
            GpuError::InvalidArgument("bad"),
            GpuError::Unsupported("cap"),
            GpuError::InvalidHandle,
            GpuError::OutOfRange,
        ];
        for (key, err) in (0u32..).zip(deterministic) {
            let map: SingleFlightMap<u32, u64> = SingleFlightMap::new();
            let creates = AtomicUsize::new(0);
            for _ in 0..3 {
                let got = map
                    .get_or_materialize(key, || {
                        creates.fetch_add(1, Ordering::SeqCst);
                        Err(err)
                    })
                    .unwrap_err();
                assert_eq!(got, err);
            }
            assert_eq!(creates.load(Ordering::SeqCst), 1, "{err:?}");
            assert_eq!(map.failed(&key), Some(err));
            assert_eq!(map.get(&key), None);
            // Other keys are unaffected.
            let (v, role) = map.get_or_materialize(key + 100, || Ok(1)).unwrap();
            assert_eq!((v, role), (1, FlightRole::Led));
        }
    }

    #[test]
    fn transient_failures_are_never_latched() {
        for err in [
            GpuError::OutOfMemory,
            GpuError::DeviceLost,
            GpuError::Timeout,
            GpuError::SurfaceLost,
            GpuError::OutOfDate,
        ] {
            assert!(!is_deterministic_pipeline_error(&err), "{err:?}");
            let map: SingleFlightMap<u32, u64> = SingleFlightMap::new();
            let creates = AtomicUsize::new(0);
            for _ in 0..2 {
                let got = map
                    .get_or_materialize(1, || {
                        creates.fetch_add(1, Ordering::SeqCst);
                        Err(err)
                    })
                    .unwrap_err();
                assert_eq!(got, err);
            }
            assert_eq!(creates.load(Ordering::SeqCst), 2, "{err:?}");
            assert_eq!(map.failed(&1), None);
            let (v, role) = map.get_or_materialize(1, || Ok(9)).unwrap();
            assert_eq!((v, role), (9, FlightRole::Led));
        }
    }

    #[test]
    fn leader_panic_is_not_latched_even_though_waiters_see_invalid_argument() {
        let map: Arc<SingleFlightMap<u32, u64>> = Arc::new(SingleFlightMap::new());
        let gate = nyxia_os::test_wait::BoundedBarrier::new(2);
        let _abort = gate.abort_guard();
        let leader = {
            let map = Arc::clone(&map);
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                let _ = map.get_or_materialize(8, || {
                    gate.wait("single-flight panic leader entered create");
                    std::thread::sleep(Duration::from_millis(50));
                    panic!("boom")
                });
            })
        };
        gate.wait("single-flight panic leader entered create");
        let waited = map.get_or_materialize(8, || Ok(80));
        assert!(leader.join().is_err());
        // The waiter either joined the panicking flight (synthesized InvalidArgument) or led a
        // retry after it retired; neither may leave a latched failure behind.
        if let Err(e) = waited {
            assert!(matches!(e, GpuError::InvalidArgument(_)));
        }
        assert_eq!(map.failed(&8), None);
        let (v, _) = map.get_or_materialize(8, || Ok(80)).unwrap();
        assert_eq!(v, 80);
    }
}
