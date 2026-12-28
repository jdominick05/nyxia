//! Interval union over guest byte ranges.

/// Bytes covered by the union of `(start, len)` ranges. Sorts `ranges` in place.
pub(super) fn union_len(ranges: &mut [(u64, u64)]) -> u64 {
    ranges.sort_unstable();
    let mut total = 0u64;
    let mut covered_to = 0u64;
    for &(start, len) in ranges.iter() {
        let end = start.saturating_add(len);
        if end > covered_to {
            total = total.saturating_add(end - start.max(covered_to));
            covered_to = end;
        }
    }
    total
}
