//! RT GPU timestamps for replayed command lists.
//!
//! A replay is a fresh host recording of the list's operations, so the timestamps written while
//! the guest recorded it are never executed. Each timed dispatch leaves a marker in the
//! operation stream, and the replay brackets that dispatch with a slot of its own.

use gantry_host_api::query::QueryRange;
use gantry_host_api::{CommandListId, HostGpu};

use super::replay_log::ReplayOpRef;
use crate::rt_control::{
    AcquiredRtTimestampSlot, RecordedRtTimestamp, RtTimestampCollector, RtTimestampDispatchTag,
};

/// Times the marked dispatches of one replay.
pub(super) struct ReplayRtTimer<'a> {
    collector: &'a RtTimestampCollector,
    /// Slots written by this replay, committed when it is submitted.
    slots: &'a mut Vec<RecordedRtTimestamp>,
    marked: Option<RtTimestampDispatchTag>,
}

/// An open bracket around one replayed dispatch.
pub(super) struct ReplaySpan {
    slot: AcquiredRtTimestampSlot,
    index: usize,
    tag: RtTimestampDispatchTag,
}

impl<'a> ReplayRtTimer<'a> {
    pub(super) fn new(
        collector: &'a RtTimestampCollector,
        slots: &'a mut Vec<RecordedRtTimestamp>,
    ) -> Self {
        Self {
            collector,
            slots,
            marked: None,
        }
    }

    /// Call before replaying `op`.
    pub(super) fn before(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        op: ReplayOpRef<'_>,
    ) -> Option<ReplaySpan> {
        if let ReplayOpRef::RtTimestamp(tag) = op {
            self.marked = Some(tag.clone());
            return None;
        }
        // A marker whose dispatch was never recorded must not time another pipeline's.
        if matches!(op, ReplayOpRef::BindComputePipeline(..)) {
            self.marked = None;
            return None;
        }
        if !matches!(
            op,
            ReplayOpRef::Dispatch(_)
                | ReplayOpRef::DispatchIndirect(_)
                | ReplayOpRef::DispatchIndirectEx(_)
        ) {
            return None;
        }
        let tag = self.marked.take()?;
        let slot = self.collector.try_acquire_slot()?;
        let range = QueryRange::new(slot.heap, slot.begin_query, 2);
        if host.reset_queries(cmd, range).is_err() {
            self.collector.release_unsubmitted_slot(slot.slot_index);
            self.collector.record_dropped(1);
            return None;
        }
        // Retained untagged from here: `cmd` references the slot.
        let index = self.slots.len();
        self.slots.push(RecordedRtTimestamp {
            slot_index: slot.slot_index,
            tag: None,
        });
        if host
            .write_timestamp(cmd, slot.heap, slot.begin_query)
            .is_err()
        {
            self.collector.record_dropped(1);
            return None;
        }
        Some(ReplaySpan { slot, index, tag })
    }

    /// Close the bracket opened by [`before`](Self::before).
    pub(super) fn after(&mut self, host: &dyn HostGpu, cmd: CommandListId, span: ReplaySpan) {
        let slot = span.slot;
        let range = QueryRange::new(slot.heap, slot.begin_query, 2);
        let written = host.write_timestamp(cmd, slot.heap, slot.end_query).is_ok()
            && host
                .resolve_queries(cmd, range, slot.resolve_dst_addr)
                .is_ok();
        match self.slots.get_mut(span.index) {
            Some(recorded) if written => recorded.tag = Some(span.tag),
            _ => self.collector.record_dropped(1),
        }
    }
}
