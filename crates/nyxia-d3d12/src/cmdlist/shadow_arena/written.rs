//! CPU writes into a part that is already `Shadow` (`#1066`). What a reconcile walk finds written
//! is copied aside, and the pre-submit flush copies it from there into the shadow. The part stays
//! `Shadow`, so a list that already holds the shadow address reads the new content.
//!
//! The hash a sub-page is tracked with from then on is the hash of that copy, so it describes
//! exactly the bytes the shadow gets: a write made after the copy was taken differs from it and
//! the next walk finds it.

use std::collections::{BTreeMap, HashMap};

use gantry_host_api::command::{BufferCopy, BufferRange, CommandListKind};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gantry_host_api::{BufferId, CommandListId, GpuError, GpuResult, HostGpu};

use super::copy_plan::resolve_shadow_chunk_span;
use super::owner::{ShadowArenaCore, ShadowArenaEntry, ShadowArenaOwner};
use super::ownership::hash_page_bytes;
use super::walk::MAX_RUN_BYTES;

/// Largest staging buffer of a flush; small in tests, so that they go through several.
/// Staged bytes submitted without a wait beyond which the next copy list is waited for, so staging
/// memory cannot pile up behind a slow GPU.
pub(super) const STAGING_UNWAITED_BYTES: u64 = if cfg!(test) {
    32 * 1024
} else {
    256 * 1024 * 1024
};

const STAGING_BYTES: u64 = if cfg!(test) {
    8 * 1024
} else {
    64 * 1024 * 1024
};

/// A written sub-page on its way: its shadow, slab offset and bytes.
type Queued<'a> = (&'a ShadowArenaEntry, u64, &'a [u8]);

/// The bytes waiting for one shadow, by slab offset. No two overlap.
pub(super) type SlabCopies = BTreeMap<u64, Vec<u8>>;

/// Copies waiting for the pre-submit flush, per shadow (slab and `entry_id`).
#[derive(Default)]
pub(super) struct WrittenCopies {
    slabs: HashMap<(BufferId, u64), SlabCopies>,
}

impl WrittenCopies {
    pub(super) fn len(&self) -> usize {
        self.slabs.values().map(BTreeMap::len).sum()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.slabs.is_empty()
    }

    /// Hand everything to the caller.
    pub(super) fn take(&mut self) -> Self {
        std::mem::take(self)
    }

    /// Queue `bytes` for the offset `start`, replacing what waited for any of those offsets.
    pub(super) fn put(&mut self, key: (BufferId, u64), start: u64, bytes: Vec<u8>) {
        self.trim(key, start, start + bytes.len() as u64);
        self.slabs.entry(key).or_default().insert(start, bytes);
    }

    /// Forget what waits for `[start, end)`: a newer copy of it is on its way.
    pub(super) fn trim(&mut self, key: (BufferId, u64), start: u64, end: u64) {
        let Some(copies) = self.slabs.get_mut(&key) else {
            return;
        };
        // One may begin before `start` and reach into it.
        if let Some((&at, bytes)) = copies.range(..start).next_back()
            && at + bytes.len() as u64 > start
            && let Some(mut head) = copies.remove(&at)
        {
            if at + head.len() as u64 > end {
                copies.insert(end, head[(end - at) as usize..].to_vec());
            }
            head.truncate((start - at) as usize);
            copies.insert(at, head);
        }
        let inside: Vec<u64> = copies.range(start..end).map(|(&at, _)| at).collect();
        for at in inside {
            if let Some(bytes) = copies.remove(&at)
                && at + bytes.len() as u64 > end
            {
                copies.insert(end, bytes[(end - at) as usize..].to_vec());
            }
        }
        if copies.is_empty() {
            self.slabs.remove(&key);
        }
    }

    /// Put back what a failed flush took. What was queued meanwhile is newer and stays.
    pub(super) fn put_back(&mut self, older: Self) {
        for (key, copies) in older.slabs {
            let newer = self.slabs.remove(&key).unwrap_or_default();
            self.slabs.insert(key, copies);
            for (at, bytes) in newer {
                self.put(key, at, bytes);
            }
        }
    }
}

/// One written sub-page: the hash it was tracked with, and a copy of it with the copy's hash.
struct Written {
    start: u64,
    end: u64,
    old: u64,
    new: u64,
    bytes: Vec<u8>,
}

/// Copy aside the sub-pages of `modified` (ascending). One that cannot be read is left out, and a
/// later walk looks at it again.
fn copy_written(
    core: &ShadowArenaCore,
    guest_base: u64,
    modified: &[(u64, u64, u64)],
) -> Vec<Written> {
    let one = |(start, end, old): (u64, u64, u64), bytes: &[u8]| {
        let bytes = bytes.to_vec();
        Written {
            start,
            end,
            old,
            new: hash_page_bytes(&bytes),
            bytes,
        }
    };
    let mut out = Vec::with_capacity(modified.len());
    // Adjacent sub-pages share one pin, as in the walk.
    for run in modified.chunk_by(|a, b| a.1 == b.0 && a.0 / MAX_RUN_BYTES == b.0 / MAX_RUN_BYTES) {
        let (Some(&(first, ..)), Some(&(_, last, _))) = (run.first(), run.last()) else {
            continue;
        };
        let whole = core.with_guest_range(guest_base, first, last, |bytes| {
            for &sub in run {
                let at = (sub.0 - first) as usize..(sub.1 - first) as usize;
                out.push(one(sub, &bytes[at]));
            }
        });
        if whole.is_none() {
            for &sub in run {
                out.extend(
                    core.with_guest_range(guest_base, sub.0, sub.1, |bytes| one(sub, bytes)),
                );
            }
        }
    }
    out
}

impl ShadowArenaOwner {
    /// Whether a written copy covering `offset` of `slab_id` waits for the flush.
    #[cfg(test)]
    pub(crate) fn has_written_copy(&self, slab_id: BufferId, offset: u64) -> bool {
        let pending = self
            .core
            .pending_pre_submit_copies
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        pending.written.slabs.iter().any(|(&(slab, _), copies)| {
            slab == slab_id
                && copies
                    .range(..=offset)
                    .next_back()
                    .is_some_and(|(&at, bytes)| offset < at + bytes.len() as u64)
        })
    }

    /// Queue the CPU's new content of the `modified` sub-pages of `entry`, which stay `Shadow`,
    /// for the pre-submit flush. Returns the pages and bytes queued.
    ///
    /// A page is copied whole, so GPU-written bytes that share a 4 KiB page with the CPU's write
    /// are overwritten with what guest memory holds. Handing the page back to `Guest`, as was done
    /// before, lost them at its next promotion in the same way.
    pub(super) fn keep_written(
        &self,
        entry: &ShadowArenaEntry,
        modified: &[(u64, u64, u64)],
    ) -> (u64, u64) {
        if modified.is_empty() {
            return (0, 0);
        }
        let written = copy_written(&self.core, entry.guest_base, modified);
        // The new hash and the queued copy appear together: another thread that finds a page
        // unchanged also finds its copy pending.
        let mut map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
        let mut pending = self
            .core
            .pending_pre_submit_copies
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let key = (entry.slab_id, entry.entry_id);
        let (mut pages, mut bytes) = (0u64, 0u64);
        for page in written {
            if map.rebaseline_subpage(page.start, page.end, page.old, page.new) {
                pages += 1;
                bytes += page.end - page.start;
                pending.written.put(key, page.start, page.bytes);
            }
        }
        self.core.note_written_pending(&pending);
        (pages, bytes)
    }

    /// Record into the copy list `cmd` the copies of `written`, through staging buffers of at
    /// most [`STAGING_BYTES`]. They are returned with their sizes for the caller to release once
    /// the list has run.
    pub(super) fn emit_written_copies(
        &self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        written: &WrittenCopies,
    ) -> GpuResult<Vec<(BufferId, u64)>> {
        // A shadow retired or rebuilt since the walk has nothing to receive its copies.
        let live: Vec<_> = written
            .slabs
            .iter()
            .filter_map(|(&(slab_id, entry_id), copies)| {
                let entry = self.get(slab_id)?;
                (entry.entry_id == entry_id).then_some((entry, copies))
            })
            .collect();
        let limit = STAGING_BYTES.min(host.features().max_buffer_bytes);
        let mut batches: Vec<(Vec<Queued<'_>>, u64)> = Vec::new();
        for (entry, copies) in &live {
            for (&start, bytes) in copies.iter() {
                let queued: Queued<'_> = (entry, start, bytes);
                let len = bytes.len() as u64;
                match batches.last_mut() {
                    Some((batch, size)) if *size + len <= limit => {
                        batch.push(queued);
                        *size += len;
                    }
                    _ => batches.push((vec![queued], len)),
                }
            }
        }
        let mut staging = Vec::with_capacity(batches.len());
        for (batch, size) in &batches {
            match self.emit_staged(host, cmd, batch, *size) {
                Ok(buffer) => staging.push((buffer, *size)),
                Err(error) => {
                    for (buffer, _) in staging {
                        host.destroy_buffer(buffer);
                    }
                    return Err(error);
                }
            }
        }
        Ok(staging)
    }

    /// One staging buffer of `size` bytes holding `batch`, and its copies into the shadows.
    fn emit_staged(
        &self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        batch: &[Queued<'_>],
        size: u64,
    ) -> GpuResult<BufferId> {
        let usage = BufferUsage {
            copy_source: true,
            ..BufferUsage::NONE
        };
        let staging =
            host.create_buffer(&BufferDesc::new(size, usage).in_memory(MemoryClass::Upload))?;
        let emit = || -> GpuResult<()> {
            let mut mapped = host.map_buffer(staging, 0, size)?;
            let mut at = 0u64;
            let written = batch.iter().try_for_each(|&(_, _, bytes)| {
                mapped.write(at, bytes)?;
                at += bytes.len() as u64;
                Ok::<_, GpuError>(())
            });
            host.unmap_buffer(mapped);
            written?;
            // Pages side by side in one slab lie side by side in the staging buffer too.
            let mut spans: Vec<(&ShadowArenaEntry, u64, u64)> = Vec::new();
            for &(entry, start, bytes) in batch {
                let end = start + bytes.len() as u64;
                match spans.last_mut() {
                    Some(last) if std::ptr::eq(last.0, entry) && last.2 == start => last.2 = end,
                    _ => spans.push((entry, start, end)),
                }
            }
            let mut copies = Vec::new();
            let mut chunks = Vec::new();
            let mut at = 0u64;
            for (entry, start, end) in spans {
                let mut cur = start;
                while cur < end {
                    let (chunk, offset, room) =
                        resolve_shadow_chunk_span(entry, cur).ok_or(GpuError::OutOfRange)?;
                    let take = (end - cur).min(room);
                    if take == 0 {
                        return Err(GpuError::OutOfRange);
                    }
                    copies.push(BufferCopy::new(
                        BufferRange::new(staging, at, take),
                        chunk,
                        offset,
                    ));
                    if !chunks.contains(&chunk) {
                        chunks.push(chunk);
                    }
                    cur += take;
                    at += take;
                }
            }
            self.emit_shadow_copies(host, cmd, CommandListKind::Copy, staging, &copies, &chunks)
        };
        match emit() {
            Ok(()) => Ok(staging),
            Err(error) => {
                host.destroy_buffer(staging);
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::mock::MockHost;

    fn queued(copies: &WrittenCopies, key: (BufferId, u64)) -> Vec<(u64, Vec<u8>)> {
        copies
            .slabs
            .get(&key)
            .map(|c| c.iter().map(|(&at, b)| (at, b.clone())).collect())
            .unwrap_or_default()
    }

    #[test]
    fn the_newest_copy_of_an_offset_is_the_one_that_waits() {
        let host = MockHost::new();
        let usage = BufferUsage {
            copy_source: true,
            ..BufferUsage::NONE
        };
        let slab = host
            .create_buffer(&BufferDesc::new(64, usage))
            .expect("buffer");
        let key = (slab, 1);
        let mut copies = WrittenCopies::default();
        copies.put(key, 4, vec![1; 8]);
        copies.put(key, 6, vec![2; 2]);
        assert_eq!(
            queued(&copies, key),
            vec![(4, vec![1; 2]), (6, vec![2; 2]), (8, vec![1; 4])]
        );
        copies.trim(key, 0, 7);
        assert_eq!(queued(&copies, key), vec![(7, vec![2; 1]), (8, vec![1; 4])]);

        // A failed flush puts back only what nothing newer covers.
        let older = copies.take();
        assert!(copies.is_empty());
        copies.put(key, 9, vec![3; 2]);
        copies.put_back(older);
        assert_eq!(
            queued(&copies, key),
            vec![
                (7, vec![2; 1]),
                (8, vec![1; 1]),
                (9, vec![3; 2]),
                (11, vec![1; 1])
            ]
        );
        copies.trim(key, 0, 64);
        assert!(copies.is_empty());
    }
}
