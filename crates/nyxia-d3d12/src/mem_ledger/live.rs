//! Counts of live guest API objects whose number drives driver and heap memory.

use std::sync::atomic::{AtomicU64, Ordering};

static PIPELINE_STATES: AtomicU64 = AtomicU64::new(0);
static COMMAND_LISTS: AtomicU64 = AtomicU64::new(0);
static COMMAND_ALLOCATORS: AtomicU64 = AtomicU64::new(0);

/// The live objects of each counted kind, over all devices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiveObjectWalk {
    pub pipeline_states: u64,
    pub command_lists: u64,
    pub command_allocators: u64,
}

pub(crate) fn live_objects() -> LiveObjectWalk {
    LiveObjectWalk {
        pipeline_states: PIPELINE_STATES.load(Ordering::Relaxed),
        command_lists: COMMAND_LISTS.load(Ordering::Relaxed),
        command_allocators: COMMAND_ALLOCATORS.load(Ordering::Relaxed),
    }
}

/// Counts its owner as live from construction to drop.
pub(crate) struct LiveObject(&'static AtomicU64);

impl LiveObject {
    fn new(counter: &'static AtomicU64) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(counter)
    }

    pub(crate) fn pipeline_state() -> Self {
        Self::new(&PIPELINE_STATES)
    }

    pub(crate) fn command_list() -> Self {
        Self::new(&COMMAND_LISTS)
    }

    pub(crate) fn command_allocator() -> Self {
        Self::new(&COMMAND_ALLOCATORS)
    }
}

impl Drop for LiveObject {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}
