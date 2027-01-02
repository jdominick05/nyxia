//! How the segments of one `ExecuteCommandLists` are spread over host submissions.
//!
//! A submission is the unit the operating system can preempt, and one that runs for too long is
//! taken for a hang. So a batch with a split compute list keeps each submission within the
//! dispatches of one full segment.

use crate::cmdlist::COMPUTE_SEGMENT_MAX_DISPATCHES;

/// Maximum segment count submitted in a single `HostGpu::submit` call before chunking
/// asynchronously via the queue's persistent timeline chain fence.
pub(super) const SUBMIT_CHUNK_MAX_SEGMENTS: usize = 64;

/// Most segments in one submission of a chunked batch.
pub(super) const SUBMIT_CHUNK_SIZE: usize = 32;

/// The index after the last segment of each submission, in order. `dispatches` holds how many
/// each segment recorded; `split_compute` says whether a list of the batch was split.
pub(super) fn submission_ends(dispatches: &[u32], split_compute: bool) -> Vec<usize> {
    let count = dispatches.len();
    if !split_compute && count <= SUBMIT_CHUNK_MAX_SEGMENTS {
        return vec![count];
    }
    let mut ends = Vec::with_capacity(count.div_ceil(SUBMIT_CHUNK_SIZE));
    let (mut start, mut sum) = (0, 0u32);
    for (index, &recorded) in dispatches.iter().enumerate() {
        let with_this = sum.saturating_add(recorded);
        let over_budget = split_compute && with_this > COMPUTE_SEGMENT_MAX_DISPATCHES;
        if index > start && (index - start == SUBMIT_CHUNK_SIZE || over_budget) {
            ends.push(index);
            start = index;
            sum = recorded;
        } else {
            sum = with_this;
        }
    }
    ends.push(count);
    ends
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: u32 = COMPUTE_SEGMENT_MAX_DISPATCHES;

    #[test]
    fn a_batch_without_a_split_list_goes_by_its_segments_alone() {
        assert_eq!(submission_ends(&[], false), [0]);
        assert_eq!(submission_ends(&[FULL; 64], false), [64]);
        assert_eq!(submission_ends(&[FULL; 65], false), [32, 64, 65]);
    }

    #[test]
    fn small_segments_beside_a_split_list_share_a_submission() {
        assert_eq!(submission_ends(&[1, 2, 3], true), [3]);
        assert_eq!(submission_ends(&[0; 65], true), [32, 64, 65]);
        assert_eq!(
            submission_ends(&[FULL, 0, 1, 5, FULL, 3], true),
            [2, 4, 5, 6]
        );
    }

    #[test]
    fn compute_segment_max_dispatches_is_2048_and_non_budget_splits_stay_single_submit() {
        assert_eq!(COMPUTE_SEGMENT_MAX_DISPATCHES, 2048);
        assert_eq!(submission_ends(&[1, 1], false), [2]);
        assert_eq!(submission_ends(&[1, 1, FULL, FULL], false), [4]);
        assert_eq!(submission_ends(&[1, 1, FULL, FULL], true), [2, 3, 4]);
    }

    #[test]
    fn a_submission_never_holds_more_dispatches_than_a_full_segment() {
        assert_eq!(submission_ends(&[FULL, FULL, 1], true), [1, 2, 3]);
        assert_eq!(submission_ends(&[FULL - 1, 1, 1], true), [2, 3]);
        assert_eq!(submission_ends(&[u32::MAX, u32::MAX], true), [1, 2]);
    }
}
