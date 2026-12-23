//! Device-owned deferred destruction queue for host textures and associated companion/guest
//! resources.

use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, Mutex};

use gantry_host_api::{BufferId, HostGpu, TextureId};

use super::{GuestAllocation, XboxTextureGuestBacking};

/// Host texture handles and backing allocations retired for quiescent teardown.
pub(crate) struct RetiredTexture {
    pub(crate) id: TextureId,
    pub(crate) companion_textures: [Option<TextureId>; 2],
    pub(crate) staging_buffer: Option<BufferId>,
    pub(crate) xbox_texture_backing: Option<Arc<XboxTextureGuestBacking>>,
    pub(crate) guest_allocation: Option<GuestAllocation>,
}

/// Destroy a single retired texture and its associated companion/staging/guest resources.
///
/// Must be called only after the host GPU is quiescent (or for an unexposed/detached texture
/// that was never shared with device descriptor heaps or command lists). If an attached
/// [`XboxTextureGuestBacking`] fails its upload-fence wait, fails closed by skipping
/// `destroy_texture` and leaking any associated [`GuestAllocation`].
pub(crate) fn destroy_retired_texture(host: &dyn HostGpu, mut entry: RetiredTexture) {
    let can_destroy_texture = entry
        .xbox_texture_backing
        .take()
        .is_none_or(|backing| backing.destroy_host_resources(host));
    if !can_destroy_texture {
        if let Some(allocation) = entry.guest_allocation.take() {
            std::mem::forget(allocation);
        }
        return;
    }
    for companion_id in entry.companion_textures.into_iter().flatten() {
        host.destroy_texture(companion_id);
    }
    if let Some(staging_id) = entry.staging_buffer.take() {
        host.destroy_buffer(staging_id);
    }
    host.destroy_texture(entry.id);
    if let Some(allocation) = entry.guest_allocation.take() {
        allocation.free();
    }
}

/// Fail closed on a retired texture when host quiescence (`wait_idle`) failed.
///
/// Marks any [`XboxTextureGuestBacking`] destroyed so upload tracking stops touching it,
/// intentionally leaks any [`GuestAllocation`] via [`std::mem::forget`] rather than freeing
/// potentially live GPU memory, and skips all host `destroy_texture` / `destroy_buffer` calls.
pub(crate) fn fail_closed_retired_texture(mut entry: RetiredTexture) {
    if let Some(backing) = entry.xbox_texture_backing.take() {
        backing.mark_destroyed();
    }
    if let Some(allocation) = entry.guest_allocation.take() {
        std::mem::forget(allocation);
    }
}

struct DeferredTextureReaperInner {
    retired: Vec<RetiredTexture>,
    seen: HashSet<TextureId>,
    closed: bool,
    detached: bool,
    quiesce_failed: bool,
}

/// Device-owned deferral queue for host [`TextureId`] handles released while shader-visible
/// bindless descriptor heaps or open command lists may still reference child views.
///
/// In D3D12, titles using bindless descriptor tables are not required to zero out freed slots
/// in shader-visible descriptor heaps before releasing an `ID3D12Resource`. Because Gantry's
/// `VkHost::destroy_texture` synchronously removes all child `TextureViewId`s and increments
/// `destroy_epoch`, destroying a texture mid-frame on `ResourceInner::drop` poisons open and
/// subsequent command lists whose bound descriptor table ranges cover a stale view with
/// `GpuError::InvalidHandle`.
///
/// Textures retired here remain live until `DeviceState::drop` quiesces the host via a single
/// [`HostGpu::wait_idle`] shared with [`crate::heap::DeferredTextureViewReaper`], destroying
/// retired views first, then textures/companions/staging buffers, and freeing any owned
/// guest allocations last (failing closed without destroying handles or freeing guest memory
/// if `wait_idle` fails). If a device-owned `ID3D12Resource` outlives its `DeviceState`, its
/// drop observes the closed reaper and quiesces before destroying its handles once (or fails
/// closed if `wait_idle` fails or previously failed).
pub struct DeferredTextureReaper {
    inner: Mutex<DeferredTextureReaperInner>,
}

impl fmt::Debug for DeferredTextureReaper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        f.debug_struct("DeferredTextureReaper")
            .field("pending_count", &inner.retired.len())
            .field("closed", &inner.closed)
            .field("detached", &inner.detached)
            .field("quiesce_failed", &inner.quiesce_failed)
            .finish()
    }
}

impl Default for DeferredTextureReaper {
    fn default() -> Self {
        Self::new()
    }
}

impl DeferredTextureReaper {
    /// Create a new device-scoped deferred texture reaper.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(DeferredTextureReaperInner {
                retired: Vec::new(),
                seen: HashSet::new(),
                closed: false,
                detached: false,
                quiesce_failed: false,
            }),
        }
    }

    /// Create an already-closed detached reaper for standalone resources constructed without a
    /// parent `DeviceState` (such as swapchain backbuffers or isolated unit-test resources).
    #[must_use]
    pub(crate) fn new_detached() -> Self {
        Self {
            inner: Mutex::new(DeferredTextureReaperInner {
                retired: Vec::new(),
                seen: HashSet::new(),
                closed: true,
                detached: true,
                quiesce_failed: false,
            }),
        }
    }

    /// Number of retired textures currently awaiting quiescent destruction.
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retired
            .len()
    }

    /// Take all pending retired textures for device teardown and mark this reaper closed.
    ///
    /// The caller must quiesce the host via [`HostGpu::wait_idle`] before destroying the
    /// returned entries via [`destroy_retired_texture`], and call [`Self::mark_quiesce_failed`]
    /// plus [`fail_closed_retired_texture`] for each returned entry if `wait_idle` fails.
    pub(crate) fn take_for_device_drop(&self) -> Vec<RetiredTexture> {
        let (abandoned, entries) = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner.closed = true;
            if inner.quiesce_failed {
                (std::mem::take(&mut inner.retired), Vec::new())
            } else {
                (Vec::new(), std::mem::take(&mut inner.retired))
            }
        };
        for entry in abandoned {
            fail_closed_retired_texture(entry);
        }
        entries
    }

    /// Record that [`HostGpu::wait_idle`] failed during teardown so any surviving resources
    /// fail closed rather than destroying potentially in-flight textures or freeing guest memory.
    pub(crate) fn mark_quiesce_failed(&self) {
        let abandoned = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner.quiesce_failed = true;
            std::mem::take(&mut inner.retired)
        };
        for entry in abandoned {
            fail_closed_retired_texture(entry);
        }
    }

    /// Quiesce `host` via [`HostGpu::wait_idle`] and destroy all pending retired textures,
    /// marking this reaper closed. Fails closed without destroying textures or freeing guest
    /// allocations if `wait_idle` returns an error.
    pub fn drain_after_quiesce(&self, host: &dyn HostGpu) {
        let entries = self.take_for_device_drop();
        if entries.is_empty() {
            return;
        }
        if host.wait_idle().is_ok() {
            for entry in entries {
                destroy_retired_texture(host, entry);
            }
        } else {
            self.mark_quiesce_failed();
            for entry in entries {
                fail_closed_retired_texture(entry);
            }
        }
    }

    /// Retire a dropping texture while its parent device is live, destroy it immediately for a
    /// detached standalone resource, or quiesce-and-destroy it if the parent device has already
    /// dropped.
    pub(crate) fn retire_or_drain_on_resource_drop(
        &self,
        host: &dyn HostGpu,
        entry: RetiredTexture,
    ) {
        enum Action {
            Retired,
            DestroyImmediate(RetiredTexture),
            QuiesceAndDestroy(Vec<RetiredTexture>),
            FailClosed {
                abandoned: Vec<RetiredTexture>,
                entry: RetiredTexture,
            },
        }
        let action = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.quiesce_failed {
                Action::FailClosed {
                    abandoned: std::mem::take(&mut inner.retired),
                    entry,
                }
            } else if inner.detached {
                if inner.seen.insert(entry.id) {
                    Action::DestroyImmediate(entry)
                } else {
                    Action::Retired
                }
            } else if !inner.closed {
                if inner.seen.insert(entry.id) {
                    inner.retired.push(entry);
                }
                Action::Retired
            } else {
                let mut out = std::mem::take(&mut inner.retired);
                if inner.seen.insert(entry.id) {
                    out.push(entry);
                }
                Action::QuiesceAndDestroy(out)
            }
        };
        match action {
            Action::Retired => {}
            Action::DestroyImmediate(item) => destroy_retired_texture(host, item),
            Action::FailClosed { abandoned, entry } => {
                for item in abandoned {
                    fail_closed_retired_texture(item);
                }
                fail_closed_retired_texture(entry);
            }
            Action::QuiesceAndDestroy(entries) => {
                if entries.is_empty() {
                    return;
                }
                if host.wait_idle().is_ok() {
                    for item in entries {
                        destroy_retired_texture(host, item);
                    }
                } else {
                    self.mark_quiesce_failed();
                    for item in entries {
                        fail_closed_retired_texture(item);
                    }
                }
            }
        }
    }
}
