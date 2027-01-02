//! Deferred `B4G4R4A4_UNORM` readback staging, tracking, and repacking helpers.

use crate::resource::{BufferSubrangeResolution, ResourceInner};
use crate::types::pack_b8g8r8a8_to_b4g4r4a4;
use gantry_host_api::command::Extent3;
use gantry_host_api::{BufferId, FenceId, GpuError, GpuResult, HostGpu};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Clone)]
pub(crate) struct PendingB4g4r4a4Readback {
    pub(super) staging_id: BufferId,
    pub(super) staging_row_pitch: u32,
    pub(super) staging_slice_pitch: u32,
    pub(super) dst_res: Arc<ResourceInner>,
    pub(super) dst_buf_id: BufferId,
    pub(super) dst_base_off: u64,
    pub(super) dst_row_pitch: u32,
    pub(super) dst_slice_pitch: u64,
    pub(super) extent: Extent3,
}
struct PendingB4g4r4a4Submission {
    host: Arc<dyn HostGpu>,
    fence: FenceId,
    value: u64,
    readbacks: Vec<PendingB4g4r4a4Readback>,
}

static PENDING_B4G4R4A4_COUNT: AtomicUsize = AtomicUsize::new(0);
static PENDING_B4G4R4A4_SUBMISSIONS: OnceLock<Mutex<Vec<PendingB4g4r4a4Submission>>> =
    OnceLock::new();
/// Serializes draining+repacking `B4G4R4A4` readbacks against destroying retired staging buffers
/// so a concurrent `Map()` repack can never read a destroyed staging buffer.
///
/// Lock order: `B4G4R4A4_REPACK_LOCK` -> `PENDING_B4G4R4A4_SUBMISSIONS`. Never hold either lock
/// while calling `HostGpu::wait_fence`.
static B4G4R4A4_REPACK_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn pending_b4g4r4a4_submissions() -> &'static Mutex<Vec<PendingB4g4r4a4Submission>> {
    PENDING_B4G4R4A4_SUBMISSIONS.get_or_init(|| Mutex::new(Vec::new()))
}

fn b4g4r4a4_repack_lock() -> &'static Mutex<()> {
    B4G4R4A4_REPACK_LOCK.get_or_init(|| Mutex::new(()))
}

fn repack_b4g4r4a4_readbacks(
    host: &dyn HostGpu,
    readbacks: &[PendingB4g4r4a4Readback],
) -> GpuResult<()> {
    for rb in readbacks {
        let src_row_bytes = rb.extent.width.checked_mul(4).ok_or(GpuError::OutOfRange)?;
        let dst_row_bytes = rb.extent.width.checked_mul(2).ok_or(GpuError::OutOfRange)?;
        let staging_span = u64::from(rb.extent.depth - 1)
            .checked_mul(u64::from(rb.staging_slice_pitch))
            .and_then(|v| {
                v.checked_add(
                    u64::from(rb.extent.height - 1).checked_mul(u64::from(rb.staging_row_pitch))?,
                )
            })
            .and_then(|v| v.checked_add(u64::from(src_row_bytes)))
            .filter(|&n| usize::try_from(n).is_ok())
            .ok_or(GpuError::OutOfRange)?;
        let mut src_bytes = vec![0u8; staging_span as usize];
        let mut mapped = host.map_buffer(rb.staging_id, 0, staging_span)?;
        let read_res = mapped.read(0, &mut src_bytes);
        host.unmap_buffer(mapped);
        read_res?;
        let _epoch = rb.dst_res.pin_dynamic_timeline_epoch();
        let dst_span = u64::from(rb.extent.depth - 1)
            .checked_mul(rb.dst_slice_pitch)
            .and_then(|v| {
                v.checked_add(
                    u64::from(rb.extent.height - 1).checked_mul(u64::from(rb.dst_row_pitch))?,
                )
            })
            .and_then(|v| v.checked_add(u64::from(dst_row_bytes)))
            .ok_or(GpuError::OutOfRange)?;
        let BufferSubrangeResolution::Ready(live) =
            rb.dst_res
                .resolve_buffer_subrange(rb.dst_base_off, dst_span, "B4g4r4a4Readback")
        else {
            continue;
        };
        let dst_host_base_off = live.host_offset;
        let mut packed_row = vec![0u8; dst_row_bytes as usize];
        for z in 0..u64::from(rb.extent.depth) {
            for y in 0..u64::from(rb.extent.height) {
                let src_off = (z * u64::from(rb.staging_slice_pitch)
                    + y * u64::from(rb.staging_row_pitch)) as usize;
                let src_end = src_off + src_row_bytes as usize;
                pack_b8g8r8a8_to_b4g4r4a4(&src_bytes[src_off..src_end], &mut packed_row);
                let dst_off = dst_host_base_off
                    .checked_add(
                        z.checked_mul(rb.dst_slice_pitch)
                            .ok_or(GpuError::OutOfRange)?,
                    )
                    .and_then(|v| v.checked_add(y.checked_mul(u64::from(rb.dst_row_pitch))?))
                    .ok_or(GpuError::OutOfRange)?;
                rb.dst_res
                    .write_readback_bytes(live.buf_id, dst_off, &packed_row)?;
            }
        }
    }
    Ok(())
}

/// Return whether any deferred `DXGI_FORMAT_B4G4R4A4_UNORM` readback repacks are currently
/// pending or actively repacking.
pub(crate) fn has_pending_b4g4r4a4_readbacks() -> bool {
    PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) != 0
}

/// Register a submitted batch of `DXGI_FORMAT_B4G4R4A4_UNORM` readbacks bound to a queue-owned
/// shared timeline fence that must not be destroyed when the readback entry drains.
pub(crate) fn enqueue_b4g4r4a4_readbacks_shared(
    host: Arc<dyn HostGpu>,
    fence: FenceId,
    value: u64,
    readbacks: Vec<PendingB4g4r4a4Readback>,
) {
    if readbacks.is_empty() {
        return;
    }
    let mut guard = pending_b4g4r4a4_submissions()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    guard.push(PendingB4g4r4a4Submission {
        host,
        fence,
        value,
        readbacks,
    });
    PENDING_B4G4R4A4_COUNT.fetch_add(1, Ordering::Release);
}

fn flush_b4g4r4a4_readbacks_for_fence_locked(
    host: &Arc<dyn HostGpu>,
    fence: FenceId,
    completed_value: u64,
) {
    let ready: Vec<PendingB4g4r4a4Submission> = {
        let mut guard = pending_b4g4r4a4_submissions()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut i = 0;
        let mut drained = Vec::new();
        while i < guard.len() {
            let hits = Arc::ptr_eq(&guard[i].host, host)
                && guard[i].fence == fence
                && guard[i].value <= completed_value;
            if hits {
                drained.push(guard.remove(i));
            } else {
                i += 1;
            }
        }
        drained
    };
    if ready.is_empty() {
        return;
    }
    for sub in &ready {
        let _ = repack_b4g4r4a4_readbacks(sub.host.as_ref(), &sub.readbacks);
    }
    PENDING_B4G4R4A4_COUNT.fetch_sub(ready.len(), Ordering::Release);
}

/// Drain and repack any pending `B4G4R4A4` readbacks bound to `(host, fence)` with
/// `sub.value <= completed_value` after the caller has already confirmed fence completion.
pub(crate) fn flush_b4g4r4a4_readbacks_for_fence(
    host: &Arc<dyn HostGpu>,
    fence: FenceId,
    completed_value: u64,
) {
    if PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let _repack_guard = b4g4r4a4_repack_lock()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    flush_b4g4r4a4_readbacks_for_fence_locked(host, fence, completed_value);
}

/// Ensure any pending `B4G4R4A4` readbacks bound to `(host, fence)` with
/// `sub.value <= completed_value` finish repacking before destroying retired scratch/staging
/// buffers.
pub(crate) fn destroy_retired_buffers_after_b4g4r4a4(
    host: &Arc<dyn HostGpu>,
    fence: FenceId,
    completed_value: u64,
    buffers: &[BufferId],
) {
    if buffers.is_empty() {
        return;
    }
    if PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) == 0 {
        for &buf_id in buffers {
            host.destroy_buffer(buf_id);
        }
        return;
    }
    let _repack_guard = b4g4r4a4_repack_lock()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    flush_b4g4r4a4_readbacks_for_fence_locked(host, fence, completed_value);
    for &buf_id in buffers {
        host.destroy_buffer(buf_id);
    }
}

/// Discard any pending `B4G4R4A4` readbacks bound to `(host, fence)` when a queue completion
/// worker aborts due to device loss or shutdown before fence completion is confirmed.
pub(crate) fn drop_b4g4r4a4_readbacks_for_fence(host: &Arc<dyn HostGpu>, fence: FenceId) {
    if PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = pending_b4g4r4a4_submissions()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let before = guard.len();
    guard.retain(|sub| !(Arc::ptr_eq(&sub.host, host) && sub.fence == fence));
    let removed = before - guard.len();
    if removed > 0 {
        PENDING_B4G4R4A4_COUNT.fetch_sub(removed, Ordering::Release);
    }
}

/// Non-blockingly repack and retire any pending `B4G4R4A4` readbacks on `host` whose submission
/// fence has reached completion.
pub(crate) fn flush_ready_b4g4r4a4_readbacks(host: &Arc<dyn HostGpu>) {
    if PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let _repack_guard = b4g4r4a4_repack_lock()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let ready: Vec<PendingB4g4r4a4Submission> = {
        let mut guard = pending_b4g4r4a4_submissions()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut i = 0;
        let mut drained = Vec::new();
        while i < guard.len() {
            let is_ready = Arc::ptr_eq(&guard[i].host, host)
                && guard[i]
                    .host
                    .fence_value(guard[i].fence)
                    .is_ok_and(|v| v >= guard[i].value);
            if is_ready {
                drained.push(guard.remove(i));
            } else {
                i += 1;
            }
        }
        drained
    };
    if ready.is_empty() {
        return;
    }
    for sub in &ready {
        let _ = repack_b4g4r4a4_readbacks(sub.host.as_ref(), &sub.readbacks);
    }
    PENDING_B4G4R4A4_COUNT.fetch_sub(ready.len(), Ordering::Release);
}

/// Wait only on the submission fences of pending `B4G4R4A4` readbacks targeting `buf_id` and
/// repack them before the caller reads the mapped buffer.
pub(crate) fn flush_b4g4r4a4_readbacks_for_buffer(
    host: &Arc<dyn HostGpu>,
    buf_id: BufferId,
) -> GpuResult<()> {
    if PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) == 0 {
        return Ok(());
    }
    let targets: Vec<(FenceId, u64)> = {
        let guard = pending_b4g4r4a4_submissions()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut out: Vec<(FenceId, u64)> = Vec::new();
        for sub in guard.iter() {
            if Arc::ptr_eq(&sub.host, host)
                && sub.readbacks.iter().any(|rb| rb.dst_buf_id == buf_id)
            {
                if let Some((_, val)) = out.iter_mut().find(|(f, _)| *f == sub.fence) {
                    *val = (*val).max(sub.value);
                } else {
                    out.push((sub.fence, sub.value));
                }
            }
        }
        out
    };
    if targets.is_empty() {
        // Wait for any in-flight repack that already drained a matching entry to finish writing.
        if PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) != 0 {
            let _repack_guard = b4g4r4a4_repack_lock()
                .lock()
                .unwrap_or_else(|p| p.into_inner());
        }
        return Ok(());
    }
    let mut first_err = None;
    let mut confirmed: Vec<(FenceId, u64)> = Vec::new();
    for (fence, value) in targets {
        match host.wait_fence(fence, value, None) {
            Ok(()) => confirmed.push((fence, value)),
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    if !confirmed.is_empty() {
        let _repack_guard = b4g4r4a4_repack_lock()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let matching: Vec<PendingB4g4r4a4Submission> = {
            let mut guard = pending_b4g4r4a4_submissions()
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let mut i = 0;
            let mut drained = Vec::new();
            while i < guard.len() {
                let hits = Arc::ptr_eq(&guard[i].host, host)
                    && guard[i].readbacks.iter().any(|rb| rb.dst_buf_id == buf_id)
                    && confirmed
                        .iter()
                        .any(|&(f, v)| guard[i].fence == f && guard[i].value <= v);
                if hits {
                    drained.push(guard.remove(i));
                } else {
                    i += 1;
                }
            }
            drained
        };
        if !matching.is_empty() {
            for sub in &matching {
                if let Err(e) = repack_b4g4r4a4_readbacks(sub.host.as_ref(), &sub.readbacks)
                    && first_err.is_none()
                {
                    first_err = Some(e);
                }
            }
            PENDING_B4G4R4A4_COUNT.fetch_sub(matching.len(), Ordering::Release);
        }
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Drain and repack any pending `B4G4R4A4` readbacks referencing `staging_ids` after GPU
/// quiescence (`wait_idle`) has been confirmed, prior to destroying those staging buffers.
pub(super) fn flush_b4g4r4a4_readbacks_for_staging(
    host: &Arc<dyn HostGpu>,
    staging_ids: &[BufferId],
) {
    if staging_ids.is_empty() || PENDING_B4G4R4A4_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let _repack_guard = b4g4r4a4_repack_lock()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let matching: Vec<PendingB4g4r4a4Submission> = {
        let mut guard = pending_b4g4r4a4_submissions()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut i = 0;
        let mut drained = Vec::new();
        while i < guard.len() {
            let hits = Arc::ptr_eq(&guard[i].host, host)
                && guard[i]
                    .readbacks
                    .iter()
                    .any(|rb| staging_ids.contains(&rb.staging_id));
            if hits {
                drained.push(guard.remove(i));
            } else {
                i += 1;
            }
        }
        drained
    };
    if matching.is_empty() {
        return;
    }
    for sub in &matching {
        let _ = repack_b4g4r4a4_readbacks(sub.host.as_ref(), &sub.readbacks);
    }
    PENDING_B4G4R4A4_COUNT.fetch_sub(matching.len(), Ordering::Release);
}
