//! Task-buffer reading and candidate-address resolution for `ShadowArena` Loop 3, shared by the
//! record-time scan and the submit-time scan (`#1157`), plus the per-list scan records.
//!
//! Nothing here allocates a shadow, promotes a range or emits a host command.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gantry_host_api::BufferId;

use super::late_write::LateWriteSource;
use super::owner::ShadowArenaOwner;
use crate::cmdlist::recording::{InlineUploadBlock, PhaseRootState};
use crate::cmdlist::uma::BufferAddressRegistry;
use crate::exports::{GuestMemoryPin, GuestMemoryPinner, VirtualAllocationQueryCallback};
use crate::pipeline::IndirectVaRootDesc;

pub(in crate::cmdlist) const MIN_CANDIDATE_GUEST_VA: u64 = 0x1_0000;
pub(in crate::cmdlist) const MAX_CANDIDATE_GUEST_VA_EXCLUSIVE: u64 = 1u64 << 48;
/// Cap on tasks read from one task buffer.
pub(in crate::cmdlist) const MAX_INDIRECT_VA_TASKS: u64 = 4096;
/// Cap on distinct destination slabs per dispatch and descriptor group.
pub(in crate::cmdlist) const MAX_INDIRECT_VA_SLABS_PER_DISPATCH: usize = 64;
/// Cap on written ranges collected per dispatch.
pub(in crate::cmdlist) const MAX_INDIRECT_WRITTEN_RANGES: usize = 4096;
/// Cap on distinct submit-time scan records kept per command list.
pub(crate) const MAX_SUBMIT_SCANS_PER_LIST: usize = 64;

/// Where one root-descriptor task buffer lives, as bound at record time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::cmdlist) struct TaskBufferRef {
    pub(in crate::cmdlist) host_addr: u64,
    pub(in crate::cmdlist) bound_size: u64,
    pub(in crate::cmdlist) buf_id: Option<BufferId>,
    pub(in crate::cmdlist) primary_va: Option<u64>,
}

impl TaskBufferRef {
    /// The buffer bound to root descriptor `param`, if any.
    pub(in crate::cmdlist) fn from_root(root: &PhaseRootState, param: u32) -> Option<Self> {
        let &(host_addr, bound_size, buf_id, extent) = root.descriptors.get(&param)?;
        let primary_va = root
            .descriptor_guest_vas
            .get(&param)
            .copied()
            .filter(|&va| va != 0)
            .or_else(|| extent.map(|m| m.guest_va).filter(|&va| va != 0));
        Some(Self {
            host_addr,
            bound_size,
            buf_id,
            primary_va,
        })
    }

    /// Guest VA recovered from the backing registration of `buf_id`.
    pub(in crate::cmdlist) fn fallback_va(&self, sa: &ShadowArenaOwner) -> Option<u64> {
        let buf_id = self.buf_id?;
        let raw = sa.buffer_addrs().lookup_backing_by_id(buf_id)?;
        let off = self
            .host_addr
            .checked_sub(sa.host_buffer_address(buf_id)?)?;
        raw.base.checked_add(off)
    }
}

/// Task bytes read from one of the Loop 3 sources.
pub(in crate::cmdlist) enum TaskBytes {
    GuestRam {
        base_ptr: usize,
        tasks: u64,
        scan_len: usize,
        guest_base_va: u64,
        _pin: Option<Box<dyn GuestMemoryPin>>,
    },
    Copied {
        source: LateWriteSource,
        bytes: Vec<u8>,
        tasks: u64,
        buf_id: BufferId,
    },
}

impl TaskBytes {
    pub(in crate::cmdlist) fn tasks(&self) -> u64 {
        match self {
            Self::GuestRam { tasks, .. } | Self::Copied { tasks, .. } => *tasks,
        }
    }

    pub(in crate::cmdlist) fn len(&self) -> usize {
        match self {
            Self::GuestRam { scan_len, .. } => *scan_len,
            Self::Copied { bytes, .. } => bytes.len(),
        }
    }

    /// The eight bytes at `offset`, or `None` past the end.
    fn field(&self, offset: usize) -> Option<[u8; 8]> {
        let end = offset.checked_add(8)?;
        match self {
            Self::GuestRam {
                base_ptr, scan_len, ..
            } => (end <= *scan_len).then(|| {
                // SAFETY: `read_task_buffer` verified `[base_ptr .. base_ptr + scan_len)` is
                // committed and CPU-readable (re-verified under the pin held by `self` when a
                // pinner is wired), and `offset + 8 <= scan_len`.
                unsafe { ((base_ptr + offset) as *const [u8; 8]).read_unaligned() }
            }),
            Self::Copied { bytes, .. } => bytes.get(offset..end)?.try_into().ok(),
        }
    }

    /// The whole scanned range.
    pub(in crate::cmdlist) fn bytes(&self) -> &[u8] {
        match self {
            Self::GuestRam {
                base_ptr, scan_len, ..
            } => {
                // SAFETY: the same verified, pinned range as `field`.
                unsafe { std::slice::from_raw_parts(*base_ptr as *const u8, *scan_len) }
            }
            Self::Copied { bytes, .. } => bytes,
        }
    }

    /// Call `visit` with every task field that holds a plausible guest VA.
    pub(in crate::cmdlist) fn for_each_candidate_va(
        &self,
        stride: usize,
        field_offsets: impl Iterator<Item = usize> + Clone,
        mut visit: impl FnMut(u64),
    ) {
        for task_idx in 0..(self.tasks() as usize) {
            let task_base = task_idx * stride;
            for field_off in field_offsets.clone() {
                if field_off.saturating_add(8) > stride {
                    continue;
                }
                let Some(raw) = self.field(task_base.saturating_add(field_off)) else {
                    continue;
                };
                let va = u64::from_le_bytes(raw);
                if (MIN_CANDIDATE_GUEST_VA..MAX_CANDIDATE_GUEST_VA_EXCLUSIVE).contains(&va) {
                    visit(va);
                }
            }
        }
    }
}

/// Read up to `max_tasks` tasks of `buffer`, newest source first (`#1147`): the CPU shadow of a
/// mapped committed `Upload` buffer, pinned committed guest memory, the recording list's inline
/// upload chunk, then a live host-visible buffer read.
///
/// The caller holds the recording lock of the list that owns `inline_block`.
pub(in crate::cmdlist) fn read_task_buffer(
    sa: &ShadowArenaOwner,
    buffer: &TaskBufferRef,
    stride: u64,
    max_tasks: u64,
    va_query: Option<&VirtualAllocationQueryCallback>,
    memory_pinner: Option<&dyn GuestMemoryPinner>,
    inline_block: Option<&InlineUploadBlock>,
) -> Option<TaskBytes> {
    let TaskBufferRef {
        host_addr,
        bound_size,
        buf_id,
        primary_va,
    } = *buffer;
    let want_bytes = max_tasks.checked_mul(stride)?;
    let cpu_shadow = buf_id.and_then(|buf_id| {
        let len = sa.cpu_shadow_len(buf_id)?;
        let off = host_addr.checked_sub(sa.host_buffer_address(buf_id)?)?;
        let avail = len.checked_sub(off)?.min(bound_size);
        let tasks = (avail / stride).min(max_tasks);
        if tasks == 0 {
            return None;
        }
        let bytes = sa.read_cpu_shadow_bytes(buf_id, off, tasks.checked_mul(stride)?)?;
        Some(TaskBytes::Copied {
            source: LateWriteSource::CpuShadow {
                id: buf_id,
                offset: off,
            },
            bytes,
            tasks,
            buf_id,
        })
    });
    if cpu_shadow.is_some() {
        return cpu_shadow;
    }
    let mut guest_pin_denied = false;
    if let Some(query) = va_query {
        for cand in [primary_va, buffer.fallback_va(sa)].into_iter().flatten() {
            let prefix =
                crate::resource::committed_readable_prefix_len(query, cand, want_bytes) as u64;
            let tasks = (prefix / stride).min(max_tasks);
            if tasks == 0 {
                continue;
            }
            let scan_bytes = tasks * stride;
            let (Ok(cand_ptr), Ok(scan_len)) = (usize::try_from(cand), usize::try_from(scan_bytes))
            else {
                continue;
            };
            // Pin before re-verifying committed readability when a `GuestMemoryPinner` is wired
            // so a concurrent guest `VirtualFree` cannot unmap the task buffer mid-read.
            let pin = if let Some(pinner) = memory_pinner {
                match pinner.pin_readable(cand_ptr, scan_len) {
                    Some(p) => Some(p),
                    None => {
                        guest_pin_denied = true;
                        continue;
                    }
                }
            } else {
                None
            };
            if crate::resource::is_committed_readable_guest_range(query, cand, scan_bytes) {
                return Some(TaskBytes::GuestRam {
                    base_ptr: cand_ptr,
                    tasks,
                    scan_len,
                    guest_base_va: cand,
                    _pin: pin,
                });
            }
        }
    }
    let inline = inline_block.and_then(|block| {
        let buf_id = block.buf_id;
        let off = host_addr.checked_sub(sa.host_buffer_address(buf_id)?)?;
        let avail = block.usable_size.checked_sub(off)?.min(bound_size);
        let tasks = (avail / stride).min(max_tasks);
        if tasks == 0 {
            return None;
        }
        let bytes = block.copy_cpu_bytes(off, tasks.checked_mul(stride)?)?;
        Some(TaskBytes::Copied {
            source: LateWriteSource::InlineCpu {
                id: buf_id,
                offset: off,
            },
            bytes,
            tasks,
            buf_id,
        })
    });
    if inline.is_some() {
        return inline;
    }
    let buf_id = buf_id?;
    if guest_pin_denied
        && sa
            .buffer_addrs()
            .lookup_backing_by_id(buf_id)
            .is_some_and(|raw| raw.is_uma_slab)
    {
        return None;
    }
    let off = host_addr.checked_sub(sa.host_buffer_address(buf_id)?)?;
    let avail = sa
        .host_buffer_size(buf_id)?
        .checked_sub(off)?
        .min(bound_size);
    let tasks = (avail / stride).min(max_tasks);
    if tasks == 0 {
        return None;
    }
    let bytes = sa.read_host_visible_buffer_bytes(buf_id, off, tasks.checked_mul(stride)?)?;
    Some(TaskBytes::Copied {
        source: LateWriteSource::HostBuf {
            id: buf_id,
            offset: off,
        },
        bytes,
        tasks,
        buf_id,
    })
}

/// Resolve the tightest trustworthy logical extent for a VA-translated write target
/// (`candidate_va`) strictly from [`BufferAddressRegistry`] without calling external HLE
/// callbacks under `Recording` (`#1062`, `#1064`, `#1066`): `resolve_placed_remaining`
/// (intersected with `resolve_sparse_alias_remaining` if sparse) ->
/// `resolve_sparse_alias_remaining`.
#[inline]
pub(in crate::cmdlist) fn resolve_va_write_logical_extent(
    buffer_addrs: &BufferAddressRegistry,
    candidate_va: u64,
) -> Option<u64> {
    let placed_rem = buffer_addrs
        .resolve_placed_remaining(candidate_va)
        .filter(|&r| r > 0);
    let sparse_rem = buffer_addrs
        .resolve_sparse_alias_remaining(candidate_va)
        .filter(|&r| r > 0);
    match (placed_rem, sparse_rem) {
        (Some(p), Some(s)) => Some(p.min(s)),
        (Some(p), None) => Some(p),
        (None, Some(s)) => Some(s),
        (None, None) => None,
    }
}

/// Task cap implied by the dispatch dimensions. A single-arg `ExecuteIndirect(Dispatch)` carries
/// `(max_command_count, 0, 0)` because the GPU-written grid is unknown at record time.
pub(in crate::cmdlist) fn thread_task_cap(
    grid: [u32; 3],
    workgroup_size: [u32; 3],
    is_indirect_dispatch: bool,
) -> u64 {
    if is_indirect_dispatch {
        return MAX_INDIRECT_VA_TASKS;
    }
    grid.iter()
        .copied()
        .chain(workgroup_size.iter().map(|&w| w.max(1)))
        .fold(1u64, |acc, n| acc.saturating_mul(u64::from(n)))
        .min(MAX_INDIRECT_VA_TASKS)
}

/// Runs of descriptors that share one root parameter and stride.
pub(in crate::cmdlist) fn descriptor_groups(
    descs: &[IndirectVaRootDesc],
) -> impl Iterator<Item = &[IndirectVaRootDesc]> {
    descs.chunk_by(|a, b| a.desc_param == b.desc_param && a.stride_bytes == b.stride_bytes)
}

/// What the submit-time scan needs to read one dispatch's task buffer again.
#[derive(Clone, Debug)]
pub(in crate::cmdlist) struct Loop3Scan {
    pub(in crate::cmdlist) buffer: TaskBufferRef,
    pub(in crate::cmdlist) stride: u32,
    pub(in crate::cmdlist) field_offsets: Vec<u32>,
    pub(in crate::cmdlist) task_cap: u64,
    /// `ShadowArenaOwner::generation()` before the dispatch synced its VA table.
    pub(in crate::cmdlist) shadow_generation: u64,
}

impl Loop3Scan {
    fn same_request(&self, other: &Self) -> bool {
        self.buffer == other.buffer
            && self.stride == other.stride
            && self.task_cap == other.task_cap
            && self.field_offsets == other.field_offsets
    }
}

/// Scan records for one dispatch.
pub(in crate::cmdlist) fn scans_for_dispatch(
    descs: &[IndirectVaRootDesc],
    root: &PhaseRootState,
    task_cap: u64,
    shadow_generation: u64,
) -> Vec<Loop3Scan> {
    descriptor_groups(descs)
        .filter_map(|group| {
            let first = group.first()?;
            let stride = u64::from(first.stride_bytes);
            if stride < 8 {
                return None;
            }
            let buffer = TaskBufferRef::from_root(root, first.desc_param)?;
            let task_cap = task_cap.min(buffer.bound_size / stride);
            (task_cap > 0).then(|| Loop3Scan {
                buffer,
                stride: first.stride_bytes,
                field_offsets: group.iter().map(|d| d.va_field_offset).collect(),
                task_cap,
                shadow_generation,
            })
        })
        .collect()
}

/// Bounded scan records of one command list. While non-empty, the list is counted in the arena so
/// `ExecuteCommandLists` can skip the submit-time scan with one atomic load.
#[derive(Default)]
pub(in crate::cmdlist) struct Loop3ScanLog {
    scans: Vec<Loop3Scan>,
    registration: Option<Arc<AtomicUsize>>,
}

impl Loop3ScanLog {
    /// Record `scan` unless an equal request is held (the older record keeps the older
    /// generation). Returns `false` when the per-list bound dropped it.
    pub(in crate::cmdlist) fn push(
        &mut self,
        scan: Loop3Scan,
        lists_with_scans: &Arc<AtomicUsize>,
    ) -> bool {
        if self.scans.iter().any(|s| s.same_request(&scan)) {
            return true;
        }
        if self.scans.len() >= MAX_SUBMIT_SCANS_PER_LIST {
            return false;
        }
        if self.registration.is_none() {
            lists_with_scans.fetch_add(1, Ordering::AcqRel);
            self.registration = Some(Arc::clone(lists_with_scans));
        }
        self.scans.push(scan);
        true
    }

    pub(in crate::cmdlist) fn scans(&self) -> &[Loop3Scan] {
        &self.scans
    }

    pub(in crate::cmdlist) fn clear(&mut self) {
        self.scans.clear();
        if let Some(count) = self.registration.take() {
            count.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for Loop3ScanLog {
    fn drop(&mut self) {
        self.clear();
    }
}
