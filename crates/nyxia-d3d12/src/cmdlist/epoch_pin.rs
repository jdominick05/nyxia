//! A setter looks an address up and then records what it found. A memory call of the guest may
//! take that buffer away in between, and keeps it only for the lists that hold a recording epoch
//! then. So a list takes its epoch before the lookup.

use std::sync::MutexGuard;
use std::sync::atomic::Ordering;

use gantry_host_api::CommandListId;

use crate::resource::{BufferSubrangeResolution, ResolvedBufferSubrange, ResourceInner};

use super::ID3D12GraphicsCommandList;
use super::recording::Recording;

#[cfg(test)]
thread_local! {
    /// Run once, when `take_if_open` has found its list closed and let go of it: where another
    /// thread's `Reset` can come in.
    pub(super) static AFTER_CLOSED: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

/// A list's recording epoch, held from before a lookup. Dropped without [`Self::keep`], an epoch
/// that this took is given back, as nothing was recorded under it.
///
/// Make it before the recording lock is taken, so that it is dropped after the lock's guard:
/// dropping it takes that lock.
#[must_use = "dropped at once, it gives the epoch back"]
pub(super) struct EpochForLookup<'a> {
    list: &'a ID3D12GraphicsCommandList,
    taken: bool,
}

impl<'a> EpochForLookup<'a> {
    pub(super) fn take(list: &'a ID3D12GraphicsCommandList) -> Self {
        if list.state.has_recording_epoch.load(Ordering::Acquire) {
            return Self { list, taken: false };
        }
        let mut rec = list
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let had = rec.recording_epoch.is_some();
        rec.ensure_recording_epoch();
        let taken = !had && rec.recording_epoch.is_some();
        Self { list, taken }
    }

    /// Take the list's recording epoch only if the list is open (`!rec.closed`).
    pub(super) fn take_if_open(list: &'a ID3D12GraphicsCommandList) -> Option<Self> {
        let mut rec = list
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if rec.closed {
            drop(rec);
            #[cfg(test)]
            if let Some(after) = AFTER_CLOSED.with_borrow_mut(Option::take) {
                after();
            }
            return None;
        }
        let had = rec.recording_epoch.is_some();
        rec.ensure_recording_epoch();
        let taken = !had && rec.recording_epoch.is_some();
        Some(Self { list, taken })
    }

    /// The record names what was found, or is about to: the epoch stays with the list. Takes no
    /// lock, so it may be called with the recording locked.
    pub(super) fn keep(mut self) {
        self.taken = false;
    }
}

impl Drop for EpochForLookup<'_> {
    fn drop(&mut self) {
        if self.taken {
            let mut rec = self
                .list
                .state
                .recording
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            // A closed list keeps the epoch until it is submitted or reset.
            if !rec.closed {
                rec.release_recording_epoch();
            }
        }
    }
}

/// Give back the epoch that a call took (`fresh`: the list had none before it) when the call was
/// refused and recorded nothing. Kept, it would hold up every later change of the title's memory
/// until the list is submitted. Takes the recording lock.
pub(super) fn give_back_fresh_epoch(list: &ID3D12GraphicsCommandList, fresh: bool) {
    if !fresh {
        return;
    }
    let mut rec = list
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if !rec.closed {
        rec.release_recording_epoch();
    }
}

/// Resolve one buffer subrange `[offset .. offset + len)` for an open command list whose recording
/// epoch is already pinned. `fresh` says that the caller has just pinned it; a refusal then gives
/// it back.
///
/// Hot path (when nothing was evicted): one `SeqCst` atomic load on `res` with no extra lock,
/// keeping `rec` locked. Slow path (after import eviction): drops `rec`, re-acquires only the
/// requested subrange through `res`'s `UmaAutoImporter`, re-locks `rec`, and verifies the command
/// list still holds the same pinned recording epoch (retrying if a concurrent `Reset` replaced it).
pub(super) fn resolve_buffer_subrange_for_recording<'a>(
    obj: &'a ID3D12GraphicsCommandList,
    mut rec: MutexGuard<'a, Recording>,
    mut cmd: CommandListId,
    fresh: bool,
    res: &ResourceInner,
    offset: u64,
    len: u64,
    op: &'static str,
) -> Option<(
    MutexGuard<'a, Recording>,
    CommandListId,
    ResolvedBufferSubrange,
)> {
    if let Ok(handle) = res.try_buffer_handle_fast()? {
        let Some(host_offset) = handle.host_offset.checked_add(offset) else {
            drop(rec);
            give_back_fresh_epoch(obj, fresh);
            return None;
        };
        return Some((
            rec,
            cmd,
            ResolvedBufferSubrange {
                buf_id: handle.buf_id,
                host_offset,
            },
        ));
    }
    let mut pinned_epoch = rec.recording_epoch;
    drop(rec);
    for _ in 0..3 {
        let sub = match res.resolve_buffer_subrange(offset, len, op) {
            BufferSubrangeResolution::Ready(sub) => sub,
            BufferSubrangeResolution::NotBuffer | BufferSubrangeResolution::Refused(_) => break,
        };
        rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        cmd = rec.active_segment_id_pinned(&*obj.state.host)?;
        if let Some(Ok(handle)) = res.try_buffer_handle_fast()
            && let Some(host_offset) = handle.host_offset.checked_add(offset)
        {
            return Some((
                rec,
                cmd,
                ResolvedBufferSubrange {
                    buf_id: handle.buf_id,
                    host_offset,
                },
            ));
        }
        if pinned_epoch.is_some() && rec.recording_epoch == pinned_epoch {
            return Some((rec, cmd, sub));
        }
        // Recording epoch changed while unlocked; retry under the current pinned epoch.
        pinned_epoch = rec.recording_epoch;
        drop(rec);
    }
    give_back_fresh_epoch(obj, fresh);
    None
}

/// Resolve a pair of buffer subranges (`dst`, `src`) for an open command list whose recording
/// epoch is already pinned. `fresh` is as in [`resolve_buffer_subrange_for_recording`].
///
/// Hot path (when neither buffer was evicted): one `SeqCst` atomic load per dynamic buffer,
/// keeping `rec` locked. Slow path: drops `rec`, re-acquires evicted subranges outside `rec`,
/// re-locks `rec`, and verifies the command list still holds the same pinned recording epoch.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_two_buffer_subranges_for_recording<'a>(
    obj: &'a ID3D12GraphicsCommandList,
    mut rec: MutexGuard<'a, Recording>,
    mut cmd: CommandListId,
    fresh: bool,
    dst: &ResourceInner,
    dst_offset: u64,
    dst_len: u64,
    src: &ResourceInner,
    src_offset: u64,
    src_len: u64,
    op: &'static str,
) -> Option<(
    MutexGuard<'a, Recording>,
    CommandListId,
    ResolvedBufferSubrange,
    ResolvedBufferSubrange,
)> {
    if let (Ok(d), Ok(s)) = (dst.try_buffer_handle_fast()?, src.try_buffer_handle_fast()?) {
        let (Some(d_off), Some(s_off)) = (
            d.host_offset.checked_add(dst_offset),
            s.host_offset.checked_add(src_offset),
        ) else {
            drop(rec);
            give_back_fresh_epoch(obj, fresh);
            return None;
        };
        return Some((
            rec,
            cmd,
            ResolvedBufferSubrange {
                buf_id: d.buf_id,
                host_offset: d_off,
            },
            ResolvedBufferSubrange {
                buf_id: s.buf_id,
                host_offset: s_off,
            },
        ));
    }
    let mut pinned_epoch = rec.recording_epoch;
    drop(rec);
    for _ in 0..3 {
        let dst_sub = match dst.resolve_buffer_subrange(dst_offset, dst_len, op) {
            BufferSubrangeResolution::Ready(sub) => sub,
            BufferSubrangeResolution::NotBuffer | BufferSubrangeResolution::Refused(_) => break,
        };
        let src_sub = match src.resolve_buffer_subrange(src_offset, src_len, op) {
            BufferSubrangeResolution::Ready(sub) => sub,
            BufferSubrangeResolution::NotBuffer | BufferSubrangeResolution::Refused(_) => break,
        };
        rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        cmd = rec.active_segment_id_pinned(&*obj.state.host)?;
        if let (Some(Ok(d)), Some(Ok(s))) =
            (dst.try_buffer_handle_fast(), src.try_buffer_handle_fast())
            && let (Some(d_off), Some(s_off)) = (
                d.host_offset.checked_add(dst_offset),
                s.host_offset.checked_add(src_offset),
            )
        {
            return Some((
                rec,
                cmd,
                ResolvedBufferSubrange {
                    buf_id: d.buf_id,
                    host_offset: d_off,
                },
                ResolvedBufferSubrange {
                    buf_id: s.buf_id,
                    host_offset: s_off,
                },
            ));
        }
        if pinned_epoch.is_some() && rec.recording_epoch == pinned_epoch {
            return Some((rec, cmd, dst_sub, src_sub));
        }
        pinned_epoch = rec.recording_epoch;
        drop(rec);
    }
    give_back_fresh_epoch(obj, fresh);
    None
}
