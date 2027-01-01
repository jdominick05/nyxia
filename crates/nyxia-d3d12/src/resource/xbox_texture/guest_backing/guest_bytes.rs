//! Pinned guest-memory byte views supporting both zero-allocation contiguous slices and sparse
//! sorted committed runs for non-contiguous tiled UMA textures (`#1343`, `#1070`).

use std::ops::Range;

use super::super::layout::has_any_nonzero_byte;
use crate::exports::GuestMemoryPin;

/// Active guest-memory pins held strictly for their `Drop` implementations.
#[allow(dead_code)]
enum GuestPins {
    None,
    One(Box<dyn GuestMemoryPin>),
    Many(Vec<Box<dyn GuestMemoryPin>>),
}

enum PinnedGuestKind {
    Contiguous(usize),
    /// Sorted, non-empty, disjoint, non-adjacent byte-offset ranges relative to `base_addr`.
    Sparse(Vec<Range<usize>>),
}

/// Active pinned guest-memory view whose pins remain held until dropped.
///
/// Callers MUST drop this value strictly BEFORE acquiring `upload_state` or performing any host
/// Vulkan staging/submission calls.
pub(crate) struct PinnedGuestBytes {
    base_addr: usize,
    total_len: usize,
    kind: PinnedGuestKind,
    _pins: GuestPins,
}

impl PinnedGuestBytes {
    pub(super) fn contiguous(
        base_addr: usize,
        len: usize,
        pin: Option<Box<dyn GuestMemoryPin>>,
    ) -> Self {
        Self {
            base_addr,
            total_len: len,
            kind: PinnedGuestKind::Contiguous(len),
            _pins: match pin {
                Some(p) => GuestPins::One(p),
                None => GuestPins::None,
            },
        }
    }

    pub(super) fn sparse_single_pin(
        base_addr: usize,
        total_len: usize,
        runs: Vec<Range<usize>>,
        pin: Option<Box<dyn GuestMemoryPin>>,
    ) -> Self {
        Self {
            base_addr,
            total_len,
            kind: PinnedGuestKind::Sparse(runs),
            _pins: match pin {
                Some(p) => GuestPins::One(p),
                None => GuestPins::None,
            },
        }
    }

    pub(super) fn sparse_many_pins(
        base_addr: usize,
        total_len: usize,
        runs: Vec<Range<usize>>,
        pins: Vec<Box<dyn GuestMemoryPin>>,
    ) -> Self {
        Self {
            base_addr,
            total_len,
            kind: PinnedGuestKind::Sparse(runs),
            _pins: if pins.is_empty() {
                GuestPins::None
            } else {
                GuestPins::Many(pins)
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn verified_runs(&self) -> Vec<Range<usize>> {
        match &self.kind {
            PinnedGuestKind::Contiguous(len) => vec![0..*len],
            PinnedGuestKind::Sparse(runs) => runs.clone(),
        }
    }

    /// Borrow verified committed guest bytes strictly bounded by the lifetime of `self` (and
    /// therefore all active pins).
    pub(super) fn as_guest_bytes(&self) -> GuestBytes<'_> {
        match &self.kind {
            PinnedGuestKind::Contiguous(len) => {
                // SAFETY: `pin_readable_guest_bytes` verified `[base_addr .. base_addr + len)`
                // is committed, readable, bounded by `isize::MAX`, and pinned (when wired) for
                // the lifetime of `self`.
                let slice =
                    unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, *len) };
                GuestBytes::Contiguous(slice)
            }
            PinnedGuestKind::Sparse(runs) => {
                let mut slices = Vec::with_capacity(runs.len());
                for run in runs {
                    // SAFETY: `pin_readable_guest_bytes` verified each
                    // `[base_addr + run.start .. base_addr + run.end)` is committed, readable,
                    // bounded by `isize::MAX`, and pinned (when wired) for the lifetime of `self`.
                    let ptr = (self.base_addr + run.start) as *const u8;
                    let slice = unsafe { std::slice::from_raw_parts(ptr, run.len()) };
                    slices.push((run.start, slice));
                }
                GuestBytes::Sparse {
                    total_len: self.total_len,
                    runs: slices,
                }
            }
        }
    }
}

/// Borrowed view of verified committed guest bytes: either a single prefix slice (`0..len`) or
/// sorted, non-empty, disjoint, non-adjacent `(offset, slice)` runs within `0..total_len`.
pub(super) enum GuestBytes<'a> {
    Contiguous(&'a [u8]),
    Sparse {
        total_len: usize,
        runs: Vec<(usize, &'a [u8])>,
    },
}

impl<'a> GuestBytes<'a> {
    /// Logical extent upper bound (`len` for contiguous, `layout.total_size` for sparse).
    #[inline]
    pub(super) fn total_len(&self) -> usize {
        match self {
            Self::Contiguous(s) => s.len(),
            Self::Sparse { total_len, .. } => *total_len,
        }
    }

    /// Return the full contiguous slice when represented as [`Self::Contiguous`].
    #[inline]
    pub(super) fn as_contiguous(&self) -> Option<&'a [u8]> {
        match self {
            Self::Contiguous(s) => Some(s),
            Self::Sparse { .. } => None,
        }
    }

    /// Return a single contiguous slice covering all of `range` if one exists without any hole.
    #[inline]
    pub(super) fn single_slice_for(&self, range: &Range<usize>) -> Option<&'a [u8]> {
        if range.is_empty() {
            return Some(&[]);
        }
        match self {
            Self::Contiguous(s) => (range.end <= s.len()).then(|| &s[range.clone()]),
            Self::Sparse { runs, .. } => {
                let pos = runs.partition_point(|&(off, bytes)| off + bytes.len() <= range.start);
                let &(r_off, r_bytes) = runs.get(pos)?;
                let r_end = r_off + r_bytes.len();
                (r_off <= range.start && range.end <= r_end)
                    .then(|| &r_bytes[range.start - r_off..range.end - r_off])
            }
        }
    }

    /// Count total committed bytes intersecting `range`.
    #[inline]
    pub(super) fn committed_bytes_in(&self, range: &Range<usize>) -> usize {
        if range.is_empty() {
            return 0;
        }
        match self {
            Self::Contiguous(s) => range.end.min(s.len()).saturating_sub(range.start),
            Self::Sparse { runs, .. } => {
                let mut total = 0usize;
                let mut i = runs.partition_point(|&(off, bytes)| off + bytes.len() <= range.start);
                while let Some(&(r_off, r_bytes)) = runs.get(i) {
                    if r_off >= range.end {
                        break;
                    }
                    let lo = range.start.max(r_off);
                    let hi = range.end.min(r_off + r_bytes.len());
                    if lo < hi {
                        total += hi - lo;
                    }
                    i += 1;
                }
                total
            }
        }
    }

    /// Return `true` if any committed byte intersecting `range` is non-zero.
    #[inline]
    pub(super) fn has_any_nonzero_in(&self, range: &Range<usize>) -> bool {
        if range.is_empty() {
            return false;
        }
        match self {
            Self::Contiguous(s) => {
                let hi = range.end.min(s.len());
                range.start < hi && has_any_nonzero_byte(&s[range.start..hi])
            }
            Self::Sparse { runs, .. } => {
                let mut i = runs.partition_point(|&(off, bytes)| off + bytes.len() <= range.start);
                while let Some(&(r_off, r_bytes)) = runs.get(i) {
                    if r_off >= range.end {
                        break;
                    }
                    let lo = range.start.max(r_off);
                    let hi = range.end.min(r_off + r_bytes.len());
                    if lo < hi && has_any_nonzero_byte(&r_bytes[lo - r_off..hi - r_off]) {
                        return true;
                    }
                    i += 1;
                }
                false
            }
        }
    }

    /// Inspect all committed sub-runs intersecting `range`, passing `(offset_from_base, bytes)`.
    pub(super) fn for_each_run_in(&self, range: &Range<usize>, mut f: impl FnMut(usize, &'a [u8])) {
        if range.is_empty() {
            return;
        }
        match self {
            Self::Contiguous(s) => {
                let hi = range.end.min(s.len());
                if range.start < hi {
                    f(range.start, &s[range.start..hi]);
                }
            }
            Self::Sparse { runs, .. } => {
                let mut i = runs.partition_point(|&(off, bytes)| off + bytes.len() <= range.start);
                while let Some(&(r_off, r_bytes)) = runs.get(i) {
                    if r_off >= range.end {
                        break;
                    }
                    let lo = range.start.max(r_off);
                    let hi = range.end.min(r_off + r_bytes.len());
                    if lo < hi {
                        f(lo, &r_bytes[lo - r_off..hi - r_off]);
                    }
                    i += 1;
                }
            }
        }
    }

    /// Copy only committed bytes intersecting `range` into owned `(offset_from_base, Vec<u8>)` runs.
    /// Uncommitted gaps are never allocated or copied.
    pub(super) fn copy_runs_in(&self, range: &Range<usize>) -> Vec<(usize, Vec<u8>)> {
        let mut out = Vec::new();
        self.for_each_run_in(range, |off, bytes| out.push((off, bytes.to_vec())));
        out
    }

    /// Return the underlying `(offset_from_base, slice)` run slice when sparse.
    #[inline]
    pub(super) fn sparse_runs(&self) -> Option<&[(usize, &'a [u8])]> {
        match self {
            Self::Contiguous(_) => None,
            Self::Sparse { runs, .. } => Some(runs.as_slice()),
        }
    }
}
