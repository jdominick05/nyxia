//! Lock-free, fixed-capacity ring buffer of per-present frame intervals.
//!
//! A single producer (serialized by [`super::FrameSink`]) records each inter-present duration in
//! nanoseconds without heap allocation or blocking on UI readers. Readers maintain their own
//! [`PresentIntervalCursor`] and drain newly recorded intervals without acquiring any lock.

use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::time::Duration;

/// Default fixed capacity of [`PresentIntervalRing`] embedded in [`super::FrameSink`].
///
/// Holds 256 inter-present intervals (4 KiB inline) — more than a full 180-sample HUD sparkline
/// and over 2 seconds at 120 FPS — without per-frame heap allocation.
pub const PRESENT_INTERVAL_RING_CAPACITY: usize = 256;

struct PresentIntervalSlot {
    /// Sequence stamp: `0` = empty, `2 * seq + 1` = write in progress, `2 * seq + 2` = committed.
    seq: AtomicU64,
    /// Inter-present duration in nanoseconds for the committed sequence number.
    interval_ns: AtomicU64,
}

impl PresentIntervalSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            interval_ns: AtomicU64::new(0),
        }
    }
}

/// Reader cursor tracking the next unread sequence index in a [`PresentIntervalRing`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PresentIntervalCursor {
    next_seq: u64,
}

impl PresentIntervalCursor {
    /// Create a cursor positioned at the beginning of a fresh ring (`seq = 0`).
    #[must_use]
    pub const fn new() -> Self {
        Self { next_seq: 0 }
    }

    /// Reset the cursor back to `0` (for example when restarting against a fresh sink).
    pub fn reset(&mut self) {
        self.next_seq = 0;
    }

    /// Next sequence index this cursor expects to drain.
    #[must_use]
    pub const fn next_seq(&self) -> u64 {
        self.next_seq
    }
}

/// Result returned by [`PresentIntervalRing::drain`] and
/// [`super::FrameSink::drain_present_intervals`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PresentIntervalDrain {
    /// Number of chronological present intervals passed to the drain callback.
    pub drained: usize,
    /// Number of older unread intervals overwritten before the reader drained them.
    pub dropped: u64,
}

/// Fixed-capacity, wait-free-producer / lock-free-reader ring buffer of inter-present intervals.
///
/// When a reader does not drain for long enough that the ring wraps, older unread intervals are
/// overwritten so the ring always retains the newest `N` intervals, and [`Self::drain`] reports
/// the exact number of dropped intervals.
pub struct PresentIntervalRing<const N: usize = PRESENT_INTERVAL_RING_CAPACITY> {
    slots: [PresentIntervalSlot; N],
    write_seq: AtomicU64,
}

impl<const N: usize> Default for PresentIntervalRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> std::fmt::Debug for PresentIntervalRing<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PresentIntervalRing")
            .field("capacity", &N)
            .field("total_written", &self.total_written())
            .finish()
    }
}

impl<const N: usize> PresentIntervalRing<N> {
    /// Construct an empty ring buffer with fixed capacity `N`.
    ///
    /// # Panics
    ///
    /// Panics if `N == 0`.
    #[must_use]
    pub const fn new() -> Self {
        assert!(N > 0, "PresentIntervalRing capacity must be non-zero");
        Self {
            slots: [const { PresentIntervalSlot::new() }; N],
            write_seq: AtomicU64::new(0),
        }
    }

    /// Fixed number of intervals retained before overwriting the oldest entry.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Total number of intervals written into this ring since creation.
    #[must_use]
    pub fn total_written(&self) -> u64 {
        self.write_seq.load(Ordering::Acquire)
    }

    /// Record one inter-present duration without blocking readers or allocating.
    ///
    /// Callers must serialize concurrent writers (for example under `FrameSink`'s lock).
    pub fn push(&self, interval: Duration) {
        let ns = u64::try_from(interval.as_nanos()).unwrap_or(u64::MAX);
        self.push_ns(ns);
    }

    /// Record one inter-present duration in nanoseconds without blocking readers or allocating.
    ///
    /// Callers must serialize concurrent writers (for example under `FrameSink`'s lock).
    pub fn push_ns(&self, interval_ns: u64) {
        let seq = self.write_seq.load(Ordering::Relaxed);
        let slot = &self.slots[(seq as usize) % N];
        let writing_stamp = seq.wrapping_mul(2).wrapping_add(1);
        let committed_stamp = seq.wrapping_mul(2).wrapping_add(2);
        // Mark the slot odd before mutating its payload; the release fence pairs with the
        // reader's acquire fence so a reader that sees the new payload cannot also see the
        // previous generation's committed stamp.
        slot.seq.store(writing_stamp, Ordering::Relaxed);
        fence(Ordering::Release);
        slot.interval_ns.store(interval_ns, Ordering::Relaxed);
        slot.seq.store(committed_stamp, Ordering::Release);
        self.write_seq.store(seq.wrapping_add(1), Ordering::Release);
    }

    /// Drain all unread intervals since `cursor` in chronological order without blocking the
    /// presenting thread and without heap allocation.
    ///
    /// If the ring wrapped before this call, `cursor` advances to the oldest retained interval
    /// and [`PresentIntervalDrain::dropped`] reports how many intervals were missed.
    pub fn drain(
        &self,
        cursor: &mut PresentIntervalCursor,
        mut on_interval: impl FnMut(Duration),
    ) -> PresentIntervalDrain {
        let mut head = self.write_seq.load(Ordering::Acquire);
        if head <= cursor.next_seq {
            return PresentIntervalDrain::default();
        }

        let cap = N as u64;
        let mut drained = 0usize;
        let mut dropped = 0u64;

        let min_seq = head.saturating_sub(cap);
        if cursor.next_seq < min_seq {
            dropped = dropped.saturating_add(min_seq - cursor.next_seq);
            cursor.next_seq = min_seq;
        }

        // Bound per-call work so a runaway producer thread cannot starve a UI repaint.
        let max_steps = N.saturating_mul(2);
        let mut steps = 0usize;

        while cursor.next_seq < head && steps < max_steps {
            steps += 1;
            let want = cursor.next_seq;
            let slot = &self.slots[(want as usize) % N];
            let expected_stamp = want.wrapping_mul(2).wrapping_add(2);

            let s1 = slot.seq.load(Ordering::Acquire);
            if s1 != expected_stamp {
                head = self.write_seq.load(Ordering::Acquire);
                let new_min = head.saturating_sub(cap);
                let next = new_min.max(want.saturating_add(1));
                dropped = dropped.saturating_add(next.saturating_sub(want));
                cursor.next_seq = next;
                continue;
            }

            let ns = slot.interval_ns.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let s2 = slot.seq.load(Ordering::Relaxed);
            if s2 != expected_stamp {
                head = self.write_seq.load(Ordering::Acquire);
                let new_min = head.saturating_sub(cap);
                let next = new_min.max(want.saturating_add(1));
                dropped = dropped.saturating_add(next.saturating_sub(want));
                cursor.next_seq = next;
                continue;
            }

            on_interval(Duration::from_nanos(ns));
            drained += 1;
            cursor.next_seq = want.saturating_add(1);
        }

        PresentIntervalDrain { drained, dropped }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn empty_and_sequential_drain_deliver_exact_intervals() {
        let ring = PresentIntervalRing::<8>::new();
        let mut cursor = PresentIntervalCursor::new();
        let mut out = Vec::new();

        let empty = ring.drain(&mut cursor, |d| out.push(d));
        assert_eq!(empty, PresentIntervalDrain::default());
        assert!(out.is_empty());

        let expected = [
            Duration::from_micros(16_667),
            Duration::from_micros(33_333),
            Duration::from_micros(8_333),
            Duration::from_micros(20_000),
            Duration::from_micros(16_666),
        ];
        for d in expected {
            ring.push(d);
        }
        assert_eq!(ring.total_written(), 5);

        let res = ring.drain(&mut cursor, |d| out.push(d));
        assert_eq!(
            res,
            PresentIntervalDrain {
                drained: 5,
                dropped: 0,
            }
        );
        assert_eq!(out, expected);
        assert_eq!(cursor.next_seq(), 5);

        out.clear();
        let again = ring.drain(&mut cursor, |d| out.push(d));
        assert_eq!(again, PresentIntervalDrain::default());
        assert!(out.is_empty());
    }

    #[test]
    fn overflow_retains_newest_intervals_and_counts_dropped() {
        let ring = PresentIntervalRing::<4>::new();
        let mut cursor = PresentIntervalCursor::new();

        for ms in 1..=10u64 {
            ring.push(Duration::from_millis(ms));
        }

        let mut out = Vec::new();
        let res = ring.drain(&mut cursor, |d| out.push(d));
        assert_eq!(
            res,
            PresentIntervalDrain {
                drained: 4,
                dropped: 6,
            }
        );
        assert_eq!(
            out,
            vec![
                Duration::from_millis(7),
                Duration::from_millis(8),
                Duration::from_millis(9),
                Duration::from_millis(10),
            ]
        );

        ring.push(Duration::from_millis(11));
        ring.push(Duration::from_millis(12));
        out.clear();
        let res2 = ring.drain(&mut cursor, |d| out.push(d));
        assert_eq!(
            res2,
            PresentIntervalDrain {
                drained: 2,
                dropped: 0,
            }
        );
        assert_eq!(
            out,
            vec![Duration::from_millis(11), Duration::from_millis(12)]
        );
    }

    #[test]
    fn cursor_reset_restarts_cleanly_against_fresh_ring() {
        let ring1 = PresentIntervalRing::<4>::new();
        let mut cursor = PresentIntervalCursor::new();
        ring1.push(Duration::from_millis(16));
        ring1.push(Duration::from_millis(17));
        let _ = ring1.drain(&mut cursor, |_| {});
        assert_eq!(cursor.next_seq(), 2);

        let ring2 = PresentIntervalRing::<4>::new();
        cursor.reset();
        assert_eq!(cursor.next_seq(), 0);
        ring2.push(Duration::from_millis(33));
        let mut out = Vec::new();
        let res = ring2.drain(&mut cursor, |d| out.push(d));
        assert_eq!(
            res,
            PresentIntervalDrain {
                drained: 1,
                dropped: 0,
            }
        );
        assert_eq!(out, vec![Duration::from_millis(33)]);
    }

    #[test]
    fn concurrent_producer_and_reader_preserve_accounting_and_order() {
        const TOTAL: u64 = 20_000;
        let ring = Arc::new(PresentIntervalRing::<16>::new());
        let prod_ring = Arc::clone(&ring);

        let producer = std::thread::spawn(move || {
            for k in 1..=TOTAL {
                prod_ring.push_ns(k * 1_000);
            }
        });

        let mut cursor = PresentIntervalCursor::new();
        let mut total_drained = 0u64;
        let mut total_dropped = 0u64;
        let mut last_ns = 0u64;

        while ring.total_written() < TOTAL {
            let res = ring.drain(&mut cursor, |d| {
                let ns = u64::try_from(d.as_nanos()).expect("fits u64");
                assert_eq!(ns % 1_000, 0, "corrupted interval payload: {ns}");
                assert!(ns > last_ns, "out-of-order interval: {ns} <= {last_ns}");
                assert!(ns <= TOTAL * 1_000, "out-of-range interval: {ns}");
                last_ns = ns;
            });
            total_drained += res.drained as u64;
            total_dropped += res.dropped;
            std::thread::yield_now();
        }
        producer.join().expect("producer finished");

        while cursor.next_seq() < TOTAL {
            let res = ring.drain(&mut cursor, |d| {
                let ns = u64::try_from(d.as_nanos()).expect("fits u64");
                assert_eq!(ns % 1_000, 0, "corrupted interval payload: {ns}");
                assert!(ns > last_ns, "out-of-order interval: {ns} <= {last_ns}");
                assert!(ns <= TOTAL * 1_000, "out-of-range interval: {ns}");
                last_ns = ns;
            });
            total_drained += res.drained as u64;
            total_dropped += res.dropped;
        }

        assert_eq!(total_drained + total_dropped, TOTAL);
        assert!(total_drained > 0);
    }
}
