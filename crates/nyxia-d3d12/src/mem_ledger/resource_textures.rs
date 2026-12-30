//! Data-only records of live `ID3D12Resource` textures (and reserved resources), one ledger per
//! device.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::intervals::union_len;

/// Exclusive byte class, chosen from resource flags in this priority order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TextureClass {
    DepthStencil,
    RenderTarget,
    UnorderedAccess,
    SampledOnly,
    /// A reserved buffer or texture: address space only, so it is kept out of every other total.
    Reserved,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TextureRecord {
    pub(crate) class: TextureClass,
    /// `(guest address, length)` when the texture is backed by a known guest range.
    pub(crate) guest_range: Option<(u64, u64)>,
    pub(crate) estimated_bytes: u64,
}

#[derive(Debug, Default)]
pub(crate) struct ResourceTextureLedger {
    next_id: AtomicU64,
    records: Mutex<HashMap<u64, TextureRecord>>,
}

impl ResourceTextureLedger {
    /// Track `record` until the returned ticket is dropped.
    pub(crate) fn track(self: &Arc<Self>, record: TextureRecord) -> ResourceTextureTicket {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.records
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(id, record);
        ResourceTextureTicket {
            ledger: Arc::clone(self),
            id,
        }
    }

    /// Append a copy of every live record, reserving outside the lock.
    pub(super) fn collect(&self, out: &mut Vec<TextureRecord>) {
        let len = self.records.lock().unwrap_or_else(|p| p.into_inner()).len();
        out.reserve(len);
        let records = self.records.lock().unwrap_or_else(|p| p.into_inner());
        out.extend(records.values().copied());
    }

    /// Non-blocking variant of [`Self::collect`]. Returns `false` if `records` is currently held.
    pub(super) fn try_collect(&self, out: &mut Vec<TextureRecord>) -> bool {
        let records = match self.records.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        out.reserve(records.len());
        out.extend(records.values().copied());
        true
    }
}

#[derive(Debug)]
pub(crate) struct ResourceTextureTicket {
    ledger: Arc<ResourceTextureLedger>,
    id: u64,
}

impl Drop for ResourceTextureTicket {
    fn drop(&mut self) {
        self.ledger
            .records
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&self.id);
    }
}

/// Aggregate of live resource textures. Byte figures are estimates from the resource
/// description, not driver allocation sizes. Reserved resources appear only in `reserved_bytes`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResourceTextureWalk {
    pub count: u64,
    pub estimated_bytes: u64,
    /// Sum of the known guest ranges.
    pub guest_range_bytes: u64,
    /// Interval union of the known guest ranges.
    pub guest_union_bytes: u64,
    pub without_guest_range: u64,
    pub render_target_bytes: u64,
    pub depth_stencil_bytes: u64,
    pub unordered_access_bytes: u64,
    pub sampled_only_bytes: u64,
    /// Textures per class; the classes are exclusive.
    pub render_target_count: u64,
    pub depth_stencil_count: u64,
    pub unordered_access_count: u64,
    pub sampled_only_count: u64,
    /// Logical size of live reserved buffers and textures (no memory of their own).
    pub reserved_bytes: u64,
}

pub(super) fn aggregate(records: &[TextureRecord]) -> ResourceTextureWalk {
    let mut walk = ResourceTextureWalk::default();
    let mut ranges = Vec::with_capacity(records.len());
    for record in records {
        if record.class == TextureClass::Reserved {
            walk.reserved_bytes = walk.reserved_bytes.saturating_add(record.estimated_bytes);
            continue;
        }
        walk.count += 1;
        walk.estimated_bytes = walk.estimated_bytes.saturating_add(record.estimated_bytes);
        let (count, bytes) = match record.class {
            TextureClass::DepthStencil => {
                (&mut walk.depth_stencil_count, &mut walk.depth_stencil_bytes)
            }
            TextureClass::RenderTarget => {
                (&mut walk.render_target_count, &mut walk.render_target_bytes)
            }
            TextureClass::UnorderedAccess => (
                &mut walk.unordered_access_count,
                &mut walk.unordered_access_bytes,
            ),
            TextureClass::SampledOnly => {
                (&mut walk.sampled_only_count, &mut walk.sampled_only_bytes)
            }
            // Skipped above.
            TextureClass::Reserved => continue,
        };
        *count += 1;
        *bytes = bytes.saturating_add(record.estimated_bytes);
        match record.guest_range {
            Some((start, len)) => {
                walk.guest_range_bytes = walk.guest_range_bytes.saturating_add(len);
                ranges.push((start, len));
            }
            None => walk.without_guest_range += 1,
        }
    }
    walk.guest_union_bytes = union_len(&mut ranges);
    walk
}
