//! Cursor lookup helper for detiling and scanning sparse committed guest-memory runs.

/// Cached-cursor reader over sorted, non-empty, disjoint `(offset, bytes)` runs.
pub(super) struct SparseRunCursor<'a> {
    runs: &'a [(usize, &'a [u8])],
    idx: usize,
}

impl<'a> SparseRunCursor<'a> {
    #[inline]
    pub(super) fn new(runs: &'a [(usize, &'a [u8])]) -> Self {
        Self { runs, idx: 0 }
    }

    /// Return the subslice for `[offset .. offset + len)` if fully contained in a single run.
    #[inline]
    fn get(&mut self, offset: usize, len: usize) -> Option<&'a [u8]> {
        let end = offset.checked_add(len)?;
        if let Some(&(r_off, r_bytes)) = self.runs.get(self.idx) {
            let r_end = r_off + r_bytes.len();
            if offset >= r_off && end <= r_end {
                return Some(&r_bytes[offset - r_off..end - r_off]);
            }
            if offset < r_end && end > r_off {
                return None;
            }
            if offset >= r_end {
                let mut i = self.idx + 1;
                while let Some(&(off, bytes)) = self.runs.get(i) {
                    let re = off + bytes.len();
                    if offset < re {
                        self.idx = i;
                        return (offset >= off && end <= re)
                            .then(|| &bytes[offset - off..end - off]);
                    }
                    i += 1;
                }
                self.idx = self.runs.len();
                return None;
            }
        }
        let pos = self
            .runs
            .partition_point(|&(off, bytes)| off + bytes.len() <= offset);
        self.idx = pos;
        let &(off, bytes) = self.runs.get(pos)?;
        let re = off + bytes.len();
        (offset >= off && end <= re).then(|| &bytes[offset - off..end - off])
    }

    /// Copy any committed bytes intersecting `[offset .. offset + dst.len())` into `dst`.
    /// Bytes falling inside uncommitted gaps are left untouched (callers pass zero-initialized `dst`).
    #[inline]
    pub(super) fn copy_into(&mut self, offset: usize, dst: &mut [u8]) {
        if let Some(slice) = self.get(offset, dst.len()) {
            dst.copy_from_slice(slice);
            return;
        }
        let Some(end) = offset.checked_add(dst.len()) else {
            return;
        };
        let mut i = self
            .runs
            .partition_point(|&(off, bytes)| off + bytes.len() <= offset);
        while let Some(&(r_off, r_bytes)) = self.runs.get(i) {
            if r_off >= end {
                break;
            }
            let r_end = r_off + r_bytes.len();
            let lo = offset.max(r_off);
            let hi = end.min(r_end);
            if lo < hi {
                dst[lo - offset..hi - offset].copy_from_slice(&r_bytes[lo - r_off..hi - r_off]);
                self.idx = i;
            }
            i += 1;
        }
    }

    /// Return `true` if any committed byte intersecting `[offset .. offset + len)` is non-zero.
    #[inline]
    pub(super) fn any_nonzero(&mut self, offset: usize, len: usize) -> bool {
        if let Some(slice) = self.get(offset, len) {
            return slice.iter().any(|&b| b != 0);
        }
        let Some(end) = offset.checked_add(len) else {
            return false;
        };
        let mut i = self
            .runs
            .partition_point(|&(off, bytes)| off + bytes.len() <= offset);
        while let Some(&(r_off, r_bytes)) = self.runs.get(i) {
            if r_off >= end {
                break;
            }
            let r_end = r_off + r_bytes.len();
            let lo = offset.max(r_off);
            let hi = end.min(r_end);
            if lo < hi && r_bytes[lo - r_off..hi - r_off].iter().any(|&b| b != 0) {
                self.idx = i;
                return true;
            }
            i += 1;
        }
        false
    }
}
