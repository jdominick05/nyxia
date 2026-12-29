//! The miss record the VA translate helpers keep in the write sink
//! (`rt_control::telemetry_layout`): zeroed once when the sink is created, then copied out every
//! [`SUBMISSIONS_PER_SAMPLE`] submissions and logged when it changed. It carries counts and
//! region numbers; only counts are logged. Nothing here waits on the GPU outside device teardown.

use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, CommandListKind, SubmitDesc};
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::{BufferId, CommandListId, FenceId, GpuResult, HostGpu};

use crate::resource::DeferredBufferReaper;
use crate::rt_control::{
    VA_MISS_READ_SLOTS_OFFSET, VA_MISS_RECORD_BYTES, VA_MISS_RECORD_OFFSET, VA_MISS_SLOTS,
    VA_MISS_WRITE_COUNT_OFFSET, VA_MISS_WRITE_SLOTS_OFFSET,
};

/// Submissions from one sample of the record to the next.
pub(crate) const SUBMISSIONS_PER_SAMPLE: u64 = 64;
/// Longest teardown wait for a copy still in flight.
const TEARDOWN_TIMEOUT_NS: u64 = 1_000_000_000;

const SHADING: SyncStages = SyncStages::COMPUTE_SHADING
    .union(SyncStages::VERTEX_SHADING)
    .union(SyncStages::PIXEL_SHADING);

/// What the record held at one sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MissTotals {
    /// Loads of a non-null address that did not translate (wraps at `u32::MAX`).
    pub reads: u32,
    /// Stores and atomics that did not translate or hit a write-protected range (wraps).
    pub writes: u32,
    /// Slots of the read array in use: a lower bound on the 64 KiB regions missed by loads.
    pub read_regions: u32,
    /// The same for stores and atomics.
    pub write_regions: u32,
}

impl MissTotals {
    fn from_record(record: &[u8]) -> Self {
        let word = |offset: u32| {
            let at = offset as usize;
            record
                .get(at..at + 4)
                .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let used = |base: u32| {
            (0..VA_MISS_SLOTS)
                .filter(|slot| word(base + 4 * slot) != 0)
                .count() as u32
        };
        Self {
            reads: word(0),
            writes: word(VA_MISS_WRITE_COUNT_OFFSET),
            read_regions: used(VA_MISS_READ_SLOTS_OFFSET),
            write_regions: used(VA_MISS_WRITE_SLOTS_OFFSET),
        }
    }

    fn line(self, before: Self) -> String {
        format!(
            "[nyxia-d3d12] va_miss reads={} (+{}) writes={} (+{}) read_regions={} write_regions={}",
            self.reads,
            self.reads.wrapping_sub(before.reads),
            self.writes,
            self.writes.wrapping_sub(before.writes),
            self.read_regions,
            self.write_regions,
        )
    }
}

/// Record one command list, submit it and release it. The host keeps it until the GPU is done.
fn submit_once(
    host: &dyn HostGpu,
    signal: Option<(FenceId, u64)>,
    record: impl FnOnce(CommandListId) -> GpuResult<()>,
) -> GpuResult<()> {
    let list = host.create_command_list(CommandListKind::Graphics)?;
    let result = host
        .begin_command_list(list)
        .and_then(|()| record(list))
        .and_then(|()| host.end_command_list(list))
        .and_then(|()| {
            let lists = [list];
            let mut desc = SubmitDesc::new(&lists);
            if let Some((fence, value)) = signal {
                desc = desc.signalling(fence, value);
            }
            host.submit(&desc)
        });
    host.destroy_command_list(list);
    result
}

fn barrier(
    host: &dyn HostGpu,
    list: CommandListId,
    global: GlobalBarrier,
    buffer: (BufferId, ResourceState, ResourceState),
) -> GpuResult<()> {
    if host.features().global_barriers {
        host.global_barriers(list, &[global])
    } else {
        host.barriers(list, &[Barrier::buffer(buffer.0, buffer.1, buffer.2)])
    }
}

/// The record of one sink and the buffer it is copied to.
pub(crate) struct MissRecord {
    sink: BufferId,
    /// The readback buffer and the fence of the copies, made at the first sample.
    readback: Option<(BufferId, FenceId)>,
    /// Value the last copy signals.
    value: u64,
    /// The last copy has not been read yet.
    in_flight: bool,
    seen: MissTotals,
}

impl MissRecord {
    /// Zero the record of a new `sink` from the zero-filled buffer `zeros`, ahead of any work
    /// that can use the sink.
    pub(crate) fn new(host: &dyn HostGpu, zeros: BufferId, sink: BufferId) -> GpuResult<Self> {
        submit_once(host, None, |list| {
            host.copy_buffer(
                list,
                &BufferCopy::new(
                    BufferRange::new(zeros, 0, VA_MISS_RECORD_BYTES),
                    sink,
                    u64::from(VA_MISS_RECORD_OFFSET),
                ),
            )?;
            barrier(
                host,
                list,
                GlobalBarrier {
                    before: SyncStages::COPY,
                    before_access: MemoryAccess::COPY_WRITE,
                    after: SHADING,
                    after_access: MemoryAccess::SHADER_READ.union(MemoryAccess::SHADER_WRITE),
                },
                (
                    sink,
                    ResourceState::CopyDest,
                    ResourceState::UnorderedAccess,
                ),
            )
        })?;
        Ok(Self {
            sink,
            readback: None,
            value: 0,
            in_flight: false,
            seen: MissTotals::default(),
        })
    }

    fn create_readback(host: &dyn HostGpu) -> GpuResult<(BufferId, FenceId)> {
        let desc = BufferDesc::new(
            VA_MISS_RECORD_BYTES,
            BufferUsage {
                copy_dest: true,
                ..BufferUsage::default()
            },
        )
        .in_memory(MemoryClass::Readback);
        let staging = host.create_buffer(&desc)?;
        match host.create_fence(0) {
            Ok(fence) => Ok((staging, fence)),
            Err(error) => {
                host.destroy_buffer(staging);
                Err(error)
            }
        }
    }

    /// Read the last copy if the GPU has finished it, then start the next one. Returns the log
    /// line when the record changed. Never waits: an unfinished copy is read at a later sample.
    pub(crate) fn sample(&mut self, host: &dyn HostGpu) -> Option<String> {
        if self.readback.is_none() {
            self.readback = Self::create_readback(host).ok();
        }
        let (staging, fence) = self.readback?;
        let mut line = None;
        if self.in_flight {
            if host.fence_value(fence).ok()? < self.value {
                return None;
            }
            let mut record = vec![0u8; VA_MISS_RECORD_BYTES as usize];
            let mut mapped = host.map_buffer(staging, 0, VA_MISS_RECORD_BYTES).ok()?;
            let read = mapped.read(0, &mut record);
            host.unmap_buffer(mapped);
            read.ok()?;
            self.in_flight = false;
            let now = MissTotals::from_record(&record);
            if now != self.seen {
                line = Some(now.line(self.seen));
                self.seen = now;
            }
        }
        let value = self.value + 1;
        let copied = submit_once(host, Some((fence, value)), |list| {
            barrier(
                host,
                list,
                GlobalBarrier {
                    before: SHADING,
                    before_access: MemoryAccess::SHADER_WRITE,
                    after: SyncStages::COPY,
                    after_access: MemoryAccess::COPY_READ,
                },
                (
                    self.sink,
                    ResourceState::UnorderedAccess,
                    ResourceState::CopySource,
                ),
            )?;
            host.copy_buffer(
                list,
                &BufferCopy::new(
                    BufferRange::new(
                        self.sink,
                        u64::from(VA_MISS_RECORD_OFFSET),
                        VA_MISS_RECORD_BYTES,
                    ),
                    staging,
                    0,
                ),
            )?;
            barrier(
                host,
                list,
                GlobalBarrier {
                    before: SyncStages::COPY,
                    before_access: MemoryAccess::COPY_READ,
                    after: SHADING,
                    after_access: MemoryAccess::SHADER_WRITE,
                },
                (
                    self.sink,
                    ResourceState::CopySource,
                    ResourceState::UnorderedAccess,
                ),
            )
        });
        if copied.is_ok() {
            self.value = value;
            self.in_flight = true;
        }
        line
    }

    /// Release the staging buffer and fence at device teardown.
    pub(crate) fn retire(self, host: &dyn HostGpu, reaper: &DeferredBufferReaper) {
        let Some((staging, fence)) = self.readback else {
            return;
        };
        if self.in_flight {
            let _ = host.wait_fence(fence, self.value, Some(TEARDOWN_TIMEOUT_NS));
        }
        host.destroy_fence(fence);
        reaper.retire_buffer(host, staging, VA_MISS_RECORD_BYTES);
    }
}
