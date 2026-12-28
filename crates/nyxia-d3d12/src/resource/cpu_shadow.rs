//! Weak `BufferId` index over the CPU `Map` shadows of committed `Upload` buffers (`#1147`).
//!
//! While such a buffer is mapped, guest writes land in its CPU shadow and only reach the host
//! buffer at `Unmap` or `ExecuteCommandLists`, so record-time readers must read the shadow.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use gantry_host_api::BufferId;

use super::upload::ShadowBuffer;

/// Defensive upper bound for one shadow read, matching the host-visible buffer reader.
const MAX_CPU_SHADOW_READ_BYTES: u64 = 16 * 1024 * 1024;

/// Shared shadow storage cell owned by one `ResourceInner`.
pub(super) type ShadowCell = Mutex<Option<ShadowBuffer>>;

/// Device-scoped index of readable `Upload` shadows.
///
/// Entries point weakly at the shadow cell, not at the `ResourceInner`, so a reader can never run
/// resource teardown (reapers, drop hooks, GPU waits) on its own thread.
///
/// Lock order: `entries` is a strict leaf; it is released before any cell is upgraded or locked.
#[derive(Default)]
pub(crate) struct CpuShadowIndex {
    entries: Mutex<HashMap<BufferId, Weak<ShadowCell>>>,
}

impl CpuShadowIndex {
    fn entries(&self) -> std::sync::MutexGuard<'_, HashMap<BufferId, Weak<ShadowCell>>> {
        self.entries.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub(super) fn register(&self, id: BufferId, cell: &Arc<ShadowCell>) {
        self.entries().insert(id, Arc::downgrade(cell));
    }

    /// Remove `id` only while it still refers to `cell`, so a recycled `BufferId` keeps its newer
    /// entry.
    pub(super) fn unregister(&self, id: BufferId, cell: &Arc<ShadowCell>) {
        let mut entries = self.entries();
        if entries
            .get(&id)
            .is_some_and(|weak| std::ptr::eq(weak.as_ptr(), Arc::as_ptr(cell)))
        {
            entries.remove(&id);
        }
    }

    fn cell(&self, id: BufferId) -> Option<Arc<ShadowCell>> {
        let weak = self.entries().get(&id).cloned();
        weak?.upgrade()
    }

    /// `true` when `id` belongs to a live registered resource, mapped or not.
    pub(crate) fn contains(&self, id: BufferId) -> bool {
        self.cell(id).is_some()
    }

    /// Byte length of the shadow of `id`, or `None` unless it is currently mapped.
    ///
    /// An unmapped shadow is not authoritative: it may hold bytes that were never flushed, or be
    /// older than the host buffer.
    pub(crate) fn mapped_len(&self, id: BufferId) -> Option<u64> {
        let cell = self.cell(id)?;
        let guard = cell.lock().unwrap_or_else(|p| p.into_inner());
        let shadow = guard.as_ref().filter(|shadow| shadow.map_count > 0)?;
        u64::try_from(shadow.backing.len()).ok()
    }

    /// Snapshot `[offset, offset + len)` of the mapped shadow of `id`.
    ///
    /// Fails closed to `None` for unknown or unmapped buffers and for empty, oversized, or
    /// out-of-bounds ranges.
    pub(crate) fn read(&self, id: BufferId, offset: u64, len: u64) -> Option<Vec<u8>> {
        if len == 0 || len > MAX_CPU_SHADOW_READ_BYTES {
            return None;
        }
        let end = usize::try_from(offset.checked_add(len)?).ok()?;
        let offset = usize::try_from(offset).ok()?;
        let len = usize::try_from(len).ok()?;
        let cell = self.cell(id)?;
        let guard = cell.lock().unwrap_or_else(|p| p.into_inner());
        let shadow = guard.as_ref().filter(|shadow| shadow.map_count > 0)?;
        if end > shadow.backing.len() {
            return None;
        }
        let mut out = vec![0u8; len];
        // SAFETY: the cell lock keeps the backing allocated, `offset + len` is inside it, and
        // `out` is a distinct allocation of `len` bytes. The guest may store through its mapped
        // pointer concurrently, so the result is only a snapshot (as for the flush path).
        unsafe {
            std::ptr::copy_nonoverlapping(
                shadow.backing.as_slice().as_ptr().add(offset),
                out.as_mut_ptr(),
                len,
            );
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::super::upload::ShadowBacking;
    use super::*;

    fn cell(map_count: u32) -> Arc<ShadowCell> {
        Arc::new(Mutex::new(Some(ShadowBuffer {
            backing: ShadowBacking::Heap((0u8..16).collect()),
            map_count,
            pending_dirty: None,
        })))
    }

    fn buffer_id() -> BufferId {
        use gantry_host_api::HostGpu;
        use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
        gantry_host_api::mock::MockHost::new()
            .create_buffer(
                &BufferDesc::new(16, BufferUsage::STAGING).in_memory(MemoryClass::Upload),
            )
            .expect("buffer id")
    }

    #[test]
    fn recycled_buffer_id_keeps_the_newer_entry() {
        let index = CpuShadowIndex::default();
        let id = buffer_id();
        let (old, new) = (cell(1), cell(1));
        index.register(id, &old);
        index.register(id, &new);
        index.unregister(id, &old);
        assert_eq!(index.read(id, 4, 4), Some(vec![4, 5, 6, 7]));
        index.unregister(id, &new);
        assert!(!index.contains(id));
    }

    #[test]
    fn unmapped_or_dead_cells_are_not_readable() {
        let index = CpuShadowIndex::default();
        let id = buffer_id();
        let unmapped = cell(0);
        index.register(id, &unmapped);
        assert!(index.contains(id));
        assert_eq!(index.mapped_len(id), None);
        assert_eq!(index.read(id, 0, 4), None);
        drop(unmapped);
        assert!(!index.contains(id));
    }
}
