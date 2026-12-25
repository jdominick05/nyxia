//! Device-owned GPU VA->BDA table ring owner, dedicated separate zero/sink sentinel buffers,
//! transfer -> shader-read visibility barrier, and timeline-deferred buffer retirement via
//! [`DeferredBufferReaper`] (`#932`).

use std::sync::{Arc, Mutex};

use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, CommandListKind};
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::{BufferId, CommandListId, GpuError, GpuResult, HostGpu};

use super::snapshot::{VaTableBuildStats, VaTableSnapshot, build_va_table_snapshot};
use super::{VA_SENTINEL_ALLOC_BYTES, VaTableBinding, VaTableHeader};
use crate::cmdlist::uma::BufferAddressRegistry;
use crate::enhanced_barriers::adapt_global_barrier_for_kind;
use crate::resource::DeferredBufferReaper;

/// Canonical transfer -> shader-read [`GlobalBarrier`] making newly uploaded GPU VA->BDA table
/// bytes visible to all shader stages (`Compute`, `Vertex`, `Pixel`) before dependent dispatches
/// or draws read the table via `PhysicalStorageBuffer` (`#931`).
#[must_use]
pub const fn va_table_upload_visibility_barrier() -> GlobalBarrier {
    GlobalBarrier {
        before: SyncStages::COPY,
        before_access: MemoryAccess::COPY_WRITE,
        after: SyncStages::COMPUTE_SHADING
            .union(SyncStages::VERTEX_SHADING)
            .union(SyncStages::PIXEL_SHADING),
        after_access: MemoryAccess::SHADER_READ,
    }
}

/// Queue-kind-tightened variant of [`va_table_upload_visibility_barrier`]: narrows `after` to
/// [`SyncStages::COMPUTE_SHADING`] on compute lists and delegates to
/// [`adapt_global_barrier_for_kind`] for other list kinds.
#[must_use]
pub const fn va_table_upload_visibility_barrier_for_kind(
    cmd_kind: CommandListKind,
) -> GlobalBarrier {
    match cmd_kind {
        CommandListKind::Compute => GlobalBarrier {
            before: SyncStages::COPY,
            before_access: MemoryAccess::COPY_WRITE,
            after: SyncStages::COMPUTE_SHADING,
            after_access: MemoryAccess::SHADER_READ,
        },
        _ => adapt_global_barrier_for_kind(va_table_upload_visibility_barrier(), cmd_kind),
    }
}

#[derive(Clone, Copy, Debug)]
struct SentinelBuffers {
    zero_buf: BufferId,
    zero_bda: u64,
    sink_buf: BufferId,
    sink_bda: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TableStorageKind {
    HostUpload,
    DeviceLocal,
}

#[derive(Default)]
struct GpuVaTableOwnerState {
    sentinels: Option<SentinelBuffers>,
    active_binding: Option<VaTableBinding>,
    active_storage: Option<TableStorageKind>,
    latest_snapshot: Option<Arc<VaTableSnapshot>>,
    next_version: u64,
    retired_for_drop: bool,
}

/// RAII upload handle returned by [`GpuVaTableOwner::sync_snapshot_with_copy`].
///
/// Retains the transient `MemoryClass::Upload` staging buffer used by the recorded GPU copy until
/// the caller submits the command list and calls [`Self::retire`] (or drops this guard), at which
/// point the staging buffer retires non-blockingly through [`DeferredBufferReaper`].
pub struct VaTableUpload {
    /// Active immutable GPU VA->BDA table binding ready to bind into shader root constants.
    pub binding: VaTableBinding,
    /// `true` when this call recorded a fresh GPU copy + visibility barrier; `false` when the
    /// previously uploaded device-local snapshot was still up to date.
    pub uploaded_new_version: bool,
    host: Arc<dyn HostGpu>,
    reaper: Arc<DeferredBufferReaper>,
    staging: Option<(BufferId, u64)>,
}

impl VaTableUpload {
    /// Explicitly retire any transient upload staging buffer through [`DeferredBufferReaper`]
    /// after the command list containing the copy has been submitted.
    pub fn retire(mut self) {
        if let Some((buf_id, size)) = self.staging.take() {
            self.reaper.retire_buffer(&*self.host, buf_id, size);
        }
    }
}

impl Drop for VaTableUpload {
    fn drop(&mut self) {
        if let Some((buf_id, size)) = self.staging.take() {
            self.reaper.retire_buffer(&*self.host, buf_id, size);
        }
    }
}

/// Device-scoped GPU owner for versioned immutable Guest-VA -> Host-BDA translation tables and
/// dedicated read-only zero / writable scratch-sink OOB sentinel buffers.
///
/// - **Dedicated separate sentinels:** `zero_sentinel` (`68 KiB`, read-only zero-filled) and
///   `sink_sentinel` (`68 KiB`, separate writable device-local scratch sink) are allocated lazily
///   on first sync so unused devices incur zero overhead, and are never aliased.
/// - **Immutable per-submission table versions:** Each dirty sync allocates a fresh immutable
///   GPU table buffer and retires the superseded buffer via [`DeferredBufferReaper`] (backed by
///   `DeviceTimeline` epochs and submission tickets — never mutating or freeing a buffer still
///   referenced by an open or in-flight submission).
pub struct GpuVaTableOwner {
    host: Arc<dyn HostGpu>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    state: Mutex<GpuVaTableOwnerState>,
}

impl GpuVaTableOwner {
    /// Construct a new lazily-initialized [`GpuVaTableOwner`] wired to the device's
    /// [`BufferAddressRegistry`] and [`DeferredBufferReaper`].
    #[must_use]
    pub fn new(
        host: Arc<dyn HostGpu>,
        buffer_addrs: Arc<BufferAddressRegistry>,
        deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    ) -> Self {
        Self {
            host,
            buffer_addrs,
            deferred_buffer_reaper,
            state: Mutex::new(GpuVaTableOwnerState::default()),
        }
    }

    /// Return the latest published read-only [`VaTableBinding`] for `#934`/`#935` private root
    /// constant binding without mutating GPU state, or `None` if no snapshot has been published.
    #[must_use]
    pub fn current_va_table_binding(&self) -> Option<VaTableBinding> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .active_binding
    }

    /// Return the latest snapshot build and fragmentation telemetry, if any snapshot was built.
    #[must_use]
    pub fn latest_stats(&self) -> Option<VaTableBuildStats> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .latest_snapshot
            .as_ref()
            .map(|s| s.stats)
    }

    /// Return the latest immutable CPU [`VaTableSnapshot`], if any snapshot was built.
    #[must_use]
    pub fn latest_snapshot(&self) -> Option<Arc<VaTableSnapshot>> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .latest_snapshot
            .clone()
    }

    /// Ensure both dedicated separate sentinel buffers exist (allocating them lazily on first use).
    fn ensure_sentinels_locked(
        &self,
        state: &mut GpuVaTableOwnerState,
    ) -> GpuResult<SentinelBuffers> {
        if let Some(sentinels) = state.sentinels {
            return Ok(sentinels);
        }
        // 1. Dedicated read-only 68 KiB (64 KiB + 4 KiB tail slack) zero-filled OOB load sentinel.
        //    `unordered_access` and `copy_dest` are deliberately omitted.
        let zero_desc = BufferDesc::new(
            VA_SENTINEL_ALLOC_BYTES,
            BufferUsage {
                shader_read: true,
                copy_source: true,
                ..BufferUsage::default()
            },
        )
        .in_memory(MemoryClass::Upload);
        let zero_buf = self.host.create_buffer(&zero_desc)?;
        let zero_fill_res = self
            .host
            .map_buffer(zero_buf, 0, VA_SENTINEL_ALLOC_BYTES)
            .and_then(|mut mapped| {
                let zeros = vec![0u8; VA_SENTINEL_ALLOC_BYTES as usize];
                let r = mapped.write(0, &zeros);
                self.host.unmap_buffer(mapped);
                r
            });
        if let Err(err) = zero_fill_res {
            self.host.destroy_buffer(zero_buf);
            return Err(err);
        }
        let zero_bda = match self.host.buffer_address(zero_buf) {
            Ok(bda) if bda != 0 => bda,
            Ok(_) => {
                self.host.destroy_buffer(zero_buf);
                return Err(GpuError::Unsupported("zero sentinel missing BDA"));
            }
            Err(err) => {
                self.host.destroy_buffer(zero_buf);
                return Err(err);
            }
        };

        // 2. Dedicated separate 68 KiB (64 KiB + 4 KiB tail slack) writable scratch-sink buffer
        //    for discarded OOB stores and atomics (device-local VRAM; never aliased with zero).
        let sink_desc = BufferDesc::new(
            VA_SENTINEL_ALLOC_BYTES,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                copy_dest: true,
                ..BufferUsage::default()
            },
        )
        .in_memory(MemoryClass::Device);
        let sink_buf = match self.host.create_buffer(&sink_desc) {
            Ok(id) => id,
            Err(err) => {
                self.host.destroy_buffer(zero_buf);
                return Err(err);
            }
        };
        let sink_bda = match self.host.buffer_address(sink_buf) {
            Ok(bda) if bda != 0 => bda,
            Ok(_) => {
                self.host.destroy_buffer(sink_buf);
                self.host.destroy_buffer(zero_buf);
                return Err(GpuError::Unsupported("sink sentinel missing BDA"));
            }
            Err(err) => {
                self.host.destroy_buffer(sink_buf);
                self.host.destroy_buffer(zero_buf);
                return Err(err);
            }
        };

        debug_assert_ne!(zero_buf, sink_buf);
        debug_assert_ne!(zero_bda, sink_bda);
        let sentinels = SentinelBuffers {
            zero_buf,
            zero_bda,
            sink_buf,
            sink_bda,
        };
        state.sentinels = Some(sentinels);
        Ok(sentinels)
    }

    /// Synchronize the GPU VA->BDA table from [`BufferAddressRegistry`] using a fresh immutable
    /// host-visible `MemoryClass::Upload` buffer whenever the registry mutation generation has
    /// advanced (or no snapshot has been published yet).
    ///
    /// Superseded table buffers are retired non-blockingly through [`DeferredBufferReaper`] so
    /// in-flight submissions continue reading their exact immutable version with zero races.
    pub fn sync_snapshot(&self) -> GpuResult<VaTableBinding> {
        self.sync_upload_impl(false)
    }

    /// Force-build and upload a fresh immutable versioned table buffer even if the registry
    /// mutation generation has not changed.
    pub fn force_rebuild_snapshot(&self) -> GpuResult<VaTableBinding> {
        self.sync_upload_impl(true)
    }

    fn sync_upload_impl(&self, force: bool) -> GpuResult<VaTableBinding> {
        let current_gen = self.buffer_addrs.mutation_generation();
        {
            let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if !force
                && let Some(binding) = state.active_binding
                && binding.mutation_generation == current_gen
            {
                return Ok(binding);
            }
        }

        let mut retired_prev: Option<(BufferId, u64)> = None;
        let binding = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let sentinels = self.ensure_sentinels_locked(&mut state)?;
            let gen_now = self.buffer_addrs.mutation_generation();
            if !force
                && let Some(binding) = state.active_binding
                && binding.mutation_generation == gen_now
            {
                return Ok(binding);
            }
            let version = state.next_version.saturating_add(1);
            let snapshot = build_va_table_snapshot(&self.buffer_addrs, &*self.host, version);
            let payload = snapshot.to_gpu_bytes();
            let byte_size = payload.len() as u64;

            let desc = BufferDesc::new(
                byte_size,
                BufferUsage {
                    shader_read: true,
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::default()
                },
            )
            .in_memory(MemoryClass::Upload);
            let table_buf = self.host.create_buffer(&desc)?;
            let write_res = self
                .host
                .map_buffer(table_buf, 0, byte_size)
                .and_then(|mut mapped| {
                    let r = mapped.write(0, &payload);
                    self.host.unmap_buffer(mapped);
                    r
                });
            if let Err(err) = write_res {
                self.host.destroy_buffer(table_buf);
                return Err(err);
            }
            let table_bda = match self.host.buffer_address(table_buf) {
                Ok(bda) if bda != 0 => bda,
                Ok(_) => {
                    self.host.destroy_buffer(table_buf);
                    return Err(GpuError::Unsupported("va table buffer missing BDA"));
                }
                Err(err) => {
                    self.host.destroy_buffer(table_buf);
                    return Err(err);
                }
            };

            let entry_count = u32::try_from(snapshot.entries.len()).unwrap_or(u32::MAX);
            let binding = VaTableBinding {
                header: VaTableHeader {
                    table_bda,
                    entry_count,
                    flags: 0,
                    zero_sentinel_bda: sentinels.zero_bda,
                    sink_sentinel_bda: sentinels.sink_bda,
                    version,
                },
                table_buffer: table_buf,
                table_byte_size: byte_size,
                zero_sentinel_buffer: sentinels.zero_buf,
                sink_sentinel_buffer: sentinels.sink_buf,
                mutation_generation: snapshot.mutation_generation,
            };
            if let Some(prev) = state.active_binding.replace(binding) {
                retired_prev = Some((prev.table_buffer, prev.table_byte_size));
            }
            state.active_storage = Some(TableStorageKind::HostUpload);
            state.latest_snapshot = Some(Arc::new(snapshot));
            state.next_version = version;
            binding
        };

        if let Some((prev_id, prev_bytes)) = retired_prev {
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, prev_id, prev_bytes);
        }
        Ok(binding)
    }

    /// Synchronize the GPU VA->BDA table into a fresh immutable `MemoryClass::Device` buffer by
    /// recording a staging `copy_buffer` + transfer-to-shader-read visibility barrier onto `cmd`.
    ///
    /// - Emits a [`GlobalBarrier`] (`COPY / COPY_WRITE -> SHADING / SHADER_READ`, adapted via
    ///   [`adapt_global_barrier_for_kind`] for `cmd_kind`) when `host.features().global_barriers`
    ///   is available (`#931`), falling back to a `Barrier::Buffer` (`CopyDest -> ShaderResource`)
    ///   on minimal hosts.
    /// - Retires the superseded previous table buffer via [`DeferredBufferReaper`] (`#932`).
    /// - Returns a [`VaTableUpload`] retaining the transient staging buffer until the caller
    ///   submits `cmd` and calls [`VaTableUpload::retire`] (or drops the handle).
    pub fn sync_snapshot_with_copy(
        &self,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
    ) -> GpuResult<VaTableUpload> {
        let current_gen = self.buffer_addrs.mutation_generation();
        {
            let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.active_storage == Some(TableStorageKind::DeviceLocal)
                && let Some(binding) = state.active_binding
                && binding.mutation_generation == current_gen
            {
                return Ok(VaTableUpload {
                    binding,
                    uploaded_new_version: false,
                    host: Arc::clone(&self.host),
                    reaper: Arc::clone(&self.deferred_buffer_reaper),
                    staging: None,
                });
            }
        }

        let mut retired_prev: Option<(BufferId, u64)> = None;
        let (binding, staging_buf, byte_size) = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let sentinels = self.ensure_sentinels_locked(&mut state)?;
            let gen_now = self.buffer_addrs.mutation_generation();
            if state.active_storage == Some(TableStorageKind::DeviceLocal)
                && let Some(binding) = state.active_binding
                && binding.mutation_generation == gen_now
            {
                return Ok(VaTableUpload {
                    binding,
                    uploaded_new_version: false,
                    host: Arc::clone(&self.host),
                    reaper: Arc::clone(&self.deferred_buffer_reaper),
                    staging: None,
                });
            }
            let version = state.next_version.saturating_add(1);
            let snapshot = build_va_table_snapshot(&self.buffer_addrs, &*self.host, version);
            let payload = snapshot.to_gpu_bytes();
            let byte_size = payload.len() as u64;

            let staging_desc = BufferDesc::new(
                byte_size,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::default()
                },
            )
            .in_memory(MemoryClass::Upload);
            let staging_buf = self.host.create_buffer(&staging_desc)?;
            let write_res =
                self.host
                    .map_buffer(staging_buf, 0, byte_size)
                    .and_then(|mut mapped| {
                        let r = mapped.write(0, &payload);
                        self.host.unmap_buffer(mapped);
                        r
                    });
            if let Err(err) = write_res {
                self.host.destroy_buffer(staging_buf);
                return Err(err);
            }

            let device_desc = BufferDesc::new(
                byte_size,
                BufferUsage {
                    shader_read: true,
                    copy_dest: true,
                    copy_source: true,
                    ..BufferUsage::default()
                },
            )
            .in_memory(MemoryClass::Device);
            let table_buf = match self.host.create_buffer(&device_desc) {
                Ok(id) => id,
                Err(err) => {
                    self.host.destroy_buffer(staging_buf);
                    return Err(err);
                }
            };
            let table_bda = match self.host.buffer_address(table_buf) {
                Ok(bda) if bda != 0 => bda,
                Ok(_) => {
                    self.host.destroy_buffer(table_buf);
                    self.host.destroy_buffer(staging_buf);
                    return Err(GpuError::Unsupported("va table buffer missing BDA"));
                }
                Err(err) => {
                    self.host.destroy_buffer(table_buf);
                    self.host.destroy_buffer(staging_buf);
                    return Err(err);
                }
            };

            let copy_res = self.host.copy_buffer(
                cmd,
                &BufferCopy::new(BufferRange::new(staging_buf, 0, byte_size), table_buf, 0),
            );
            if let Err(err) = copy_res {
                self.host.destroy_buffer(table_buf);
                self.host.destroy_buffer(staging_buf);
                return Err(err);
            }

            let barrier_res = if self.host.features().global_barriers {
                let gb = va_table_upload_visibility_barrier_for_kind(cmd_kind);
                self.host.global_barriers(cmd, &[gb])
            } else {
                self.host.barriers(
                    cmd,
                    &[Barrier::buffer(
                        table_buf,
                        ResourceState::CopyDest,
                        ResourceState::ShaderResource,
                    )],
                )
            };
            if let Err(err) = barrier_res {
                self.host.destroy_buffer(table_buf);
                self.host.destroy_buffer(staging_buf);
                return Err(err);
            }

            let entry_count = u32::try_from(snapshot.entries.len()).unwrap_or(u32::MAX);
            let binding = VaTableBinding {
                header: VaTableHeader {
                    table_bda,
                    entry_count,
                    flags: 0,
                    zero_sentinel_bda: sentinels.zero_bda,
                    sink_sentinel_bda: sentinels.sink_bda,
                    version,
                },
                table_buffer: table_buf,
                table_byte_size: byte_size,
                zero_sentinel_buffer: sentinels.zero_buf,
                sink_sentinel_buffer: sentinels.sink_buf,
                mutation_generation: snapshot.mutation_generation,
            };
            if let Some(prev) = state.active_binding.replace(binding) {
                retired_prev = Some((prev.table_buffer, prev.table_byte_size));
            }
            state.active_storage = Some(TableStorageKind::DeviceLocal);
            state.latest_snapshot = Some(Arc::new(snapshot));
            state.next_version = version;
            (binding, staging_buf, byte_size)
        };

        if let Some((prev_id, prev_bytes)) = retired_prev {
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, prev_id, prev_bytes);
        }

        Ok(VaTableUpload {
            binding,
            uploaded_new_version: true,
            host: Arc::clone(&self.host),
            reaper: Arc::clone(&self.deferred_buffer_reaper),
            staging: Some((staging_buf, byte_size)),
        })
    }

    /// Retire all currently owned GPU buffers (active table + both sentinels) into
    /// [`DeferredBufferReaper`] so `DeviceState::drop` drains them under its single quiesce pass.
    pub(crate) fn retire_all_for_device_drop(&self) {
        let mut to_retire = Vec::new();
        {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.retired_for_drop {
                return;
            }
            state.retired_for_drop = true;
            if let Some(binding) = state.active_binding.take() {
                to_retire.push((binding.table_buffer, binding.table_byte_size));
            }
            if let Some(sentinels) = state.sentinels.take() {
                to_retire.push((sentinels.zero_buf, VA_SENTINEL_ALLOC_BYTES));
                to_retire.push((sentinels.sink_buf, VA_SENTINEL_ALLOC_BYTES));
            }
            state.active_storage = None;
        }
        for (buf_id, bytes) in to_retire {
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, buf_id, bytes);
        }
    }
}

impl Drop for GpuVaTableOwner {
    fn drop(&mut self) {
        self.retire_all_for_device_drop();
    }
}
