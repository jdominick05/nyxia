//! `ID3D12Fence` / `ID3D12Fence1` COM object backed by Gantry timeline fences.
//!
//! Layout:
//! - Slots `0..=10`: public `ID3D12Fence` (`IUnknown`, `ID3D12Object`, `ID3D12DeviceChild`,
//!   `GetCompletedValue`, `SetEventOnCompletion`, `Signal`).
//! - Slot `11` (`+0x58`): `ID3D12Fence1::GetCreationFlags`.
//! - Slot `12` (`+0x60`): Xbox `GetCompletedValuePointer` returning a stable, 64-byte-aligned
//!   `*const u64` live mirror kept in sync across CPU signals and GPU timeline completions.
//! - Slots `13..=15` (`+0x68..+0x78`): bounded Xbox discovery stubs returning `E_NOTIMPL`.

use crate::device_child::{DeviceChild, DeviceLink};
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

use gantry_host_api::{FenceId, GpuError, HostGpu};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, GUID, HRESULT,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12FENCE, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IUnknownVtbl,
    S_OK, unknown_vtbl,
};
use crate::exports::refused_by_quiet_exit;
use crate::queue::WritesAhead;
use holds::Holds;

mod holds;

/// `IID_ID3D12Fence1` (`{433685fe-e22b-4ca0-a8db-b5b4f4dd0e4a}`).
const IID_ID3D12FENCE1: GUID = GUID::new(
    0x4336_85fe,
    0xe22b,
    0x4ca0,
    [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
);

/// Win64 ABI signature for trailing Xbox `ID3D12Fence` discovery slots (`13..=15`).
///
/// Arguments are never dereferenced by the `E_NOTIMPL` stubs.
pub type XboxFenceExtFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT);

/// `ID3D12Fence` / `ID3D12Fence1` Win64 COM vtable (16 slots, 128 bytes).
#[repr(C)]
pub struct ID3D12FenceVtbl {
    /// `IUnknown` base (slots `0..=2`).
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData` (slot `3`).
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData` (slot `4`).
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface` (slot `5`).
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName` (slot `6`).
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice` (slot `7`).
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12Fence::GetCompletedValue` (slot `8`, `+0x40`).
    pub get_completed_value: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64),
    /// `ID3D12Fence::SetEventOnCompletion` (slot `9`, `+0x48`).
    pub set_event_on_completion:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64, *mut c_void) -> HRESULT),
    /// `ID3D12Fence::Signal` (slot `10`, `+0x50`).
    pub signal: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64) -> HRESULT),
    /// `ID3D12Fence1::GetCreationFlags` (slot `11`, `+0x58`).
    pub get_creation_flags: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Xbox `ID3D12Fence::GetCompletedValuePointer` (slot `12`, `+0x60`).
    pub get_completed_value_pointer:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> *const u64),
    /// Trailing Xbox discovery tail (slots `13..=15`, `+0x68..+0x78`).
    pub xbox_discovery: [XboxFenceExtFn; 3],
}

const _: () = {
    assert!(size_of::<ID3D12FenceVtbl>() == 128);
    assert!(align_of::<ID3D12FenceVtbl>() == 8);
    assert!(offset_of!(ID3D12FenceVtbl, get_completed_value) == 0x40);
    assert!(offset_of!(ID3D12FenceVtbl, set_event_on_completion) == 0x48);
    assert!(offset_of!(ID3D12FenceVtbl, signal) == 0x50);
    assert!(offset_of!(ID3D12FenceVtbl, get_creation_flags) == 0x58);
    assert!(offset_of!(ID3D12FenceVtbl, get_completed_value_pointer) == 0x60);
    assert!(offset_of!(ID3D12FenceVtbl, xbox_discovery) == 0x68);
};

/// High-bit threshold for suspicious fence signal values (`1 << 56`, including `u64::MAX`).
pub const FENCE_SIGNAL_HIGH_VALUE_THRESHOLD: u64 = 1u64 << 56;

/// Process-wide per-category cap for `NYXIA_TRACE_D3D12` fence-sentinel diagnostic lines.
pub const FENCE_DIAG_TRACE_CAP: u32 = 64;

/// Pack an opaque host [`FenceId`] into a privacy-safe `u64` token.
///
/// Combines the generational counter (high 32 bits) and slot index (low 32 bits). Never encodes
/// a guest pointer or virtual address.
#[must_use]
#[inline]
pub const fn opaque_fence_id(id: FenceId) -> u64 {
    ((id.generation() as u64) << 32) | (id.index() as u64)
}

/// Return `true` when `value` is `u64::MAX` (`DEVICE_REMOVED` sentinel) or has any high bit
/// at or above `1 << 56` set.
#[must_use]
#[inline]
pub const fn is_suspicious_fence_signal_value(value: u64) -> bool {
    value == u64::MAX || value >= FENCE_SIGNAL_HIGH_VALUE_THRESHOLD
}

fn format_fence_gpu_error(err: &GpuError) -> String {
    let sanitize = |msg: &str| -> String {
        msg.chars()
            .take(80)
            .map(|c| match c {
                '\r' | '\n' | '\t' => ' ',
                '"' => '\'',
                c if c.is_control() => ' ',
                c => c,
            })
            .collect()
    };
    match err {
        GpuError::OutOfMemory => "OutOfMemory".to_string(),
        GpuError::DeviceLost => "DeviceLost".to_string(),
        GpuError::InvalidHandle => "InvalidHandle".to_string(),
        GpuError::OutOfRange => "OutOfRange".to_string(),
        GpuError::Timeout => "Timeout".to_string(),
        GpuError::SurfaceLost => "SurfaceLost".to_string(),
        GpuError::OutOfDate => "OutOfDate".to_string(),
        GpuError::InvalidArgument(msg) => format!("InvalidArgument(\"{}\")", sanitize(msg)),
        GpuError::Unsupported(msg) => format!("Unsupported(\"{}\")", sanitize(msg)),
        other => format!("Other(\"{}\")", sanitize(other.message())),
    }
}

/// Format an address-free diagnostic line for a suspicious `ID3D12Fence::Signal` or
/// `ID3D12CommandQueue::Signal` value (`u64::MAX` or `>= 1 << 56`).
///
/// Returns `None` for normal signal values below [`FENCE_SIGNAL_HIGH_VALUE_THRESHOLD`].
#[must_use]
pub fn format_fence_sentinel_signal_diag(
    source: &'static str,
    fence_token: u64,
    value: u64,
    mirror_exposed: bool,
) -> Option<String> {
    if !is_suspicious_fence_signal_value(value) {
        return None;
    }
    let kind = if value == u64::MAX {
        "u64_max"
    } else {
        "high_bit"
    };
    Some(format!(
        "[nyxia-d3d12] fence_sentinel_signal source={source} fence={fence_token:#x} kind={kind} value={value:#018x} mirror_exposed={mirror_exposed}"
    ))
}

/// Format an address-free diagnostic line when `host.fence_value(id)` returns `Ok(u64::MAX)`
/// or `Err(err)`.
///
/// Returns `None` for normal `Ok(val)` results where `val != u64::MAX`.
#[must_use]
pub fn format_fence_value_anomaly_diag(
    site: &'static str,
    fence_token: u64,
    result: Result<u64, &GpuError>,
    mirror_exposed: bool,
) -> Option<String> {
    match result {
        Ok(u64::MAX) => Some(format!(
            "[nyxia-d3d12] fence_value_anomaly site={site} fence={fence_token:#x} kind=u64_max value=0xffffffffffffffff mirror_exposed={mirror_exposed}"
        )),
        Ok(_) => None,
        Err(err) => Some(format!(
            "[nyxia-d3d12] fence_value_anomaly site={site} fence={fence_token:#x} kind=host_error err={} mirror_exposed={mirror_exposed}",
            format_fence_gpu_error(err)
        )),
    }
}

/// Format an address-free diagnostic line when `ID3D12Fence::GetCompletedValue` returns the
/// `u64::MAX` sentinel directly (for example, on a null/invalid COM `this` pointer).
#[must_use]
pub fn format_fence_completed_value_sentinel_diag(
    site: &'static str,
    reason: &'static str,
) -> String {
    format!(
        "[nyxia-d3d12] fence_completed_sentinel site={site} reason={reason} returned=0xffffffffffffffff"
    )
}

/// Format an address-free diagnostic line when `FenceState::drop` runs while its live
/// `GetCompletedValuePointer()` mirror was previously exposed to the guest.
#[must_use]
pub fn format_fence_drop_mirror_exposed_diag(
    fence_token: u64,
    completed: u64,
    pending_gpu_target: u64,
    cpu_value: u64,
) -> String {
    format!(
        "[nyxia-d3d12] fence_drop_mirror_exposed fence={fence_token:#x} completed={completed:#x} pending_gpu_target={pending_gpu_target:#x} cpu_value={cpu_value:#x}"
    )
}

fn emit_fence_sentinel_signal_with(
    counter: &AtomicU32,
    cap: u32,
    source: &'static str,
    fence_token: u64,
    value: u64,
    mirror_exposed: bool,
    mut sink: impl FnMut(&str),
) {
    let Some(line) = format_fence_sentinel_signal_diag(source, fence_token, value, mirror_exposed)
    else {
        return;
    };
    if crate::trace::take_saturating_trace_budget(counter, cap) {
        sink(&line);
    }
}

fn emit_fence_value_anomaly_with(
    counter: &AtomicU32,
    cap: u32,
    site: &'static str,
    fence_token: u64,
    result: Result<u64, &GpuError>,
    mirror_exposed: bool,
    mut sink: impl FnMut(&str),
) {
    let Some(line) = format_fence_value_anomaly_diag(site, fence_token, result, mirror_exposed)
    else {
        return;
    };
    if crate::trace::take_saturating_trace_budget(counter, cap) {
        sink(&line);
    }
}

fn emit_fence_completed_value_sentinel_with(
    counter: &AtomicU32,
    cap: u32,
    site: &'static str,
    reason: &'static str,
    mut sink: impl FnMut(&str),
) {
    if crate::trace::take_saturating_trace_budget(counter, cap) {
        let line = format_fence_completed_value_sentinel_diag(site, reason);
        sink(&line);
    }
}

fn emit_fence_drop_mirror_exposed_with(
    counter: &AtomicU32,
    cap: u32,
    fence_token: u64,
    completed: u64,
    pending_gpu_target: u64,
    cpu_value: u64,
    mut sink: impl FnMut(&str),
) {
    if crate::trace::take_saturating_trace_budget(counter, cap) {
        let line = format_fence_drop_mirror_exposed_diag(
            fence_token,
            completed,
            pending_gpu_target,
            cpu_value,
        );
        sink(&line);
    }
}

/// Emit a bounded, address-free `NYXIA_TRACE_D3D12` diagnostic when a fence signal receives
/// `u64::MAX` or any high-bit value `>= 1 << 56`.
pub(crate) fn trace_fence_sentinel_signal(
    source: &'static str,
    id: FenceId,
    value: u64,
    mirror_exposed: bool,
) {
    if !is_suspicious_fence_signal_value(value) || !crate::trace::d3d12_trace_enabled() {
        return;
    }
    static COUNT: AtomicU32 = AtomicU32::new(0);
    emit_fence_sentinel_signal_with(
        &COUNT,
        FENCE_DIAG_TRACE_CAP,
        source,
        opaque_fence_id(id),
        value,
        mirror_exposed,
        |line| eprintln!("{line}"),
    );
}

fn trace_fence_value_anomaly(
    site: &'static str,
    id: FenceId,
    result: Result<u64, &GpuError>,
    mirror_exposed: bool,
) {
    if matches!(result, Ok(val) if val != u64::MAX) || !crate::trace::d3d12_trace_enabled() {
        return;
    }
    static COUNT: AtomicU32 = AtomicU32::new(0);
    emit_fence_value_anomaly_with(
        &COUNT,
        FENCE_DIAG_TRACE_CAP,
        site,
        opaque_fence_id(id),
        result,
        mirror_exposed,
        |line| eprintln!("{line}"),
    );
}

fn trace_fence_completed_value_sentinel(site: &'static str, reason: &'static str) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    static COUNT: AtomicU32 = AtomicU32::new(0);
    emit_fence_completed_value_sentinel_with(&COUNT, FENCE_DIAG_TRACE_CAP, site, reason, |line| {
        eprintln!("{line}")
    });
}

fn trace_fence_drop_mirror_exposed(
    id: FenceId,
    completed: u64,
    pending_gpu_target: u64,
    cpu_value: u64,
) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    static COUNT: AtomicU32 = AtomicU32::new(0);
    emit_fence_drop_mirror_exposed_with(
        &COUNT,
        FENCE_DIAG_TRACE_CAP,
        opaque_fence_id(id),
        completed,
        pending_gpu_target,
        cpu_value,
        |line| eprintln!("{line}"),
    );
}

fn poll_host_fence_value(
    host: &dyn HostGpu,
    id: FenceId,
    site: &'static str,
    mirror_exposed: bool,
) -> Result<u64, GpuError> {
    let res = host.fence_value(id);
    match &res {
        Ok(val) if *val != u64::MAX => {}
        Ok(val) => trace_fence_value_anomaly(site, id, Ok(*val), mirror_exposed),
        Err(err) => trace_fence_value_anomaly(site, id, Err(err), mirror_exposed),
    }
    res
}

/// Optional host event callback invoked after `SetEventOnCompletion` finishes waiting.
pub type FenceEventSignaler = Arc<dyn Fn(*mut c_void) + Send + Sync>;

/// Cache-line-aligned atomic backing exposed by slot 12 (`GetCompletedValuePointer`).
#[repr(C, align(64))]
struct AlignedCompletedValue(AtomicU64);

const _: () = {
    assert!(align_of::<AlignedCompletedValue>() == 64);
};

/// Shared mirror state accessed by both `FenceState` and its optional GPU watcher thread.
struct FenceLiveMirror {
    completed: AlignedCompletedValue,
    pending_gpu_target: AtomicU64,
    mirror_exposed: AtomicBool,
    watcher_started: AtomicBool,
    shutdown: AtomicBool,
    wake_lock: Mutex<()>,
    wake_cv: Condvar,
    /// Signalled values that wait for CPU writes; every read of the host value goes through it.
    holds: Holds,
}

const _: () = {
    assert!(align_of::<FenceLiveMirror>() >= 64);
};

struct PendingFenceWait {
    host: Arc<dyn HostGpu>,
    id: FenceId,
    value: u64,
    event_addr: usize,
    signaler: FenceEventSignaler,
    mirror: Option<Arc<FenceLiveMirror>>,
}

struct FenceWaiterState {
    entries: Vec<PendingFenceWait>,
    shutdown: bool,
}

/// Persistent single-thread waiter servicing `ID3D12Fence::SetEventOnCompletion`
/// without spawning an OS thread per wait and without head-of-line blocking.
pub(crate) struct FenceWaiter {
    state: Arc<Mutex<FenceWaiterState>>,
    cv: Arc<Condvar>,
    spawned_threads: Arc<AtomicUsize>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl FenceWaiter {
    fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(FenceWaiterState {
                entries: Vec::new(),
                shutdown: false,
            })),
            cv: Arc::new(Condvar::new()),
            spawned_threads: Arc::new(AtomicUsize::new(0)),
            worker: Mutex::new(None),
        }
    }

    fn enqueue(&self, entry: PendingFenceWait) {
        self.ensure_started();
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.shutdown {
                return;
            }
            guard.entries.push(entry);
        }
        self.cv.notify_all();
    }

    fn notify(&self) {
        let _guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
    }

    fn ensure_started(&self) {
        if self.spawned_threads.load(Ordering::Acquire) > 0 {
            return;
        }
        let mut slot = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some() {
            return;
        }
        let state = Arc::clone(&self.state);
        let cv = Arc::clone(&self.cv);
        if let Ok(handle) = std::thread::Builder::new()
            .name("nyxia-fence-waiter".to_string())
            .spawn(move || fence_waiter_loop(state, cv))
        {
            self.spawned_threads.fetch_add(1, Ordering::Release);
            *slot = Some(handle);
        }
    }

    #[cfg(test)]
    fn spawned_thread_count(&self) -> usize {
        self.spawned_threads.load(Ordering::Acquire)
    }

    #[cfg(test)]
    fn pending_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .len()
    }
}

impl Drop for FenceWaiter {
    fn drop(&mut self) {
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            self.cv.notify_all();
        }
        if let Some(handle) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

fn fence_waiter_loop(state: Arc<Mutex<FenceWaiterState>>, cv: Arc<Condvar>) {
    crate::frame_cost::mark_background_thread();
    const POLL_INTERVAL: Duration = Duration::from_micros(500);
    let mut batch = Vec::new();
    let mut still_pending = Vec::new();
    let mut ready = Vec::new();

    loop {
        {
            let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
            while guard.entries.is_empty() && !guard.shutdown {
                guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            if guard.shutdown {
                break;
            }
            std::mem::swap(&mut batch, &mut guard.entries);
        }

        still_pending.clear();
        ready.clear();

        for entry in batch.drain(..) {
            if entry
                .mirror
                .as_ref()
                .is_some_and(|m| m.shutdown.load(Ordering::Acquire))
            {
                continue;
            }
            let cached = entry
                .mirror
                .as_ref()
                .map_or(0, |m| m.completed.0.load(Ordering::Acquire));
            if cached >= entry.value {
                ready.push(entry);
                continue;
            }
            match entry.host.fence_value(entry.id) {
                Ok(reached) => {
                    let gpu = entry
                        .mirror
                        .as_ref()
                        .map_or(reached, |m| m.holds.visible(reached));
                    if let Some(m) = &entry.mirror {
                        m.completed.0.fetch_max(gpu, Ordering::Release);
                    }
                    if gpu >= entry.value {
                        ready.push(entry);
                    } else {
                        still_pending.push(entry);
                    }
                }
                Err(GpuError::InvalidHandle | GpuError::DeviceLost) => {
                    // Drop entries for destroyed/lost fences so they cannot stall other waiters.
                }
                Err(_) => {
                    still_pending.push(entry);
                }
            }
        }

        for entry in ready.drain(..) {
            crate::cmdlist::flush_ready_b4g4r4a4_readbacks(&entry.host);
            (entry.signaler)(entry.event_addr as *mut c_void);
        }

        let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
        if !still_pending.is_empty() {
            guard.entries.append(&mut still_pending);
        }
        if guard.shutdown {
            break;
        }
        if !guard.entries.is_empty() {
            let _ = cv
                .wait_timeout(guard, POLL_INTERVAL)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
}

fn default_fence_waiter() -> &'static FenceWaiter {
    static WAITER: OnceLock<FenceWaiter> = OnceLock::new();
    WAITER.get_or_init(FenceWaiter::new)
}

/// Inner state of `ID3D12Fence` / `ID3D12Fence1`.
pub struct FenceState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Underlying Gantry fence ID.
    pub id: FenceId,
    /// Creation flags passed to `ID3D12Device::CreateFence`.
    pub creation_flags: u32,
    /// CPU-signaled high-water mark (combined with GPU `host.fence_value(id)`).
    pub cpu_value: AtomicU64,
    /// Optional event signaler callback.
    pub event_signaler: Option<FenceEventSignaler>,
    /// Cache-line-aligned completed-value mirror for slot 12.
    mirror: Arc<FenceLiveMirror>,
    /// Lazily spawned per-fence GPU completion watcher thread handle.
    watcher_handle: Mutex<Option<JoinHandle<()>>>,
    /// Optional weak reference to the owning device's cross-queue value-sync scheduler so
    /// polling `GetCompletedValue()` can opportunistically wake CPU-written waits.
    value_sync_scheduler: std::sync::OnceLock<std::sync::Weak<crate::queue::ValueSyncScheduler>>,
    /// The device that made the object, for `GetDevice`.
    pub(crate) device: DeviceLink,
}

impl DeviceChild for FenceState {
    fn device_link(&self) -> &DeviceLink {
        &self.device
    }
}

impl FenceState {
    /// Attach the owning device's cross-queue value-sync scheduler (weak, cycle-free).
    pub(crate) fn set_value_sync_scheduler(
        &self,
        scheduler: std::sync::Weak<crate::queue::ValueSyncScheduler>,
    ) {
        let _ = self.value_sync_scheduler.set(scheduler);
    }

    /// Return whether `GetCompletedValuePointer()` has ever exposed this fence's live mirror.
    #[must_use]
    pub(crate) fn is_mirror_exposed(&self) -> bool {
        self.mirror.mirror_exposed.load(Ordering::Acquire)
    }

    /// Advance the CPU-side high-water mark and the live completed-value mirror.
    pub fn record_cpu_signal(&self, value: u64) {
        self.cpu_value.fetch_max(value, Ordering::AcqRel);
        self.mirror.completed.0.fetch_max(value, Ordering::Release);
        default_fence_waiter().notify();
    }

    /// Record a GPU timeline signal target and wake the watcher thread if the mirror is exposed.
    pub fn notify_gpu_signal(&self, value: u64) {
        self.mirror
            .pending_gpu_target
            .fetch_max(value, Ordering::AcqRel);
        let mirror_exposed = self.mirror.mirror_exposed.load(Ordering::Acquire);
        if let Ok(gpu) = poll_host_fence_value(
            self.host.as_ref(),
            self.id,
            "notify_gpu_signal",
            mirror_exposed,
        ) {
            let seen = self.mirror.holds.visible(gpu);
            self.mirror.completed.0.fetch_max(seen, Ordering::Release);
        }
        if mirror_exposed {
            let _guard = self
                .mirror
                .wake_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.mirror.wake_cv.notify_all();
        }
        default_fence_waiter().notify();
    }

    /// A queue is about to signal `value` while `writes` of its earlier work are outstanding:
    /// the guest must not see the value before they are done.
    pub(crate) fn hold_until(&self, value: u64, writes: Vec<WritesAhead>) {
        let signalled = self
            .cpu_value
            .load(Ordering::Acquire)
            .max(self.mirror.completed.0.load(Ordering::Acquire))
            .max(self.mirror.pending_gpu_target.load(Ordering::Acquire));
        self.mirror.holds.add(value, writes.clone(), signalled);
        for ahead in writes {
            let mirror = Arc::downgrade(&self.mirror);
            let host = Arc::clone(&self.host);
            let id = self.id;
            ahead.when_done(move || publish_released(host.as_ref(), id, &mirror));
        }
    }

    /// The outstanding CPU writes that stand between the guest and `value`.
    pub(crate) fn writes_before(&self, value: u64) -> Vec<WritesAhead> {
        self.mirror.holds.writes_before(value)
    }

    fn ensure_watcher_started(&self) {
        if self.mirror.watcher_started.load(Ordering::Acquire) {
            return;
        }
        let mut guard = self
            .watcher_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.mirror.watcher_started.load(Ordering::Acquire)
            || self.mirror.shutdown.load(Ordering::Acquire)
        {
            return;
        }
        let host = Arc::clone(&self.host);
        let id = self.id;
        let mirror = Arc::clone(&self.mirror);
        if let Ok(handle) = std::thread::Builder::new()
            .name("nyxia-fence-watch".to_string())
            .spawn(move || fence_watcher_loop(host, id, mirror))
        {
            *guard = Some(handle);
            self.mirror.watcher_started.store(true, Ordering::Release);
        }
    }
}

/// The writes a held value waited for are done: show it now to whoever is waiting.
fn publish_released(host: &dyn HostGpu, id: FenceId, mirror: &Weak<FenceLiveMirror>) {
    let Some(mirror) = mirror.upgrade() else {
        return;
    };
    if mirror.shutdown.load(Ordering::Acquire) {
        return;
    }
    if let Ok(reached) = host.fence_value(id) {
        let seen = mirror.holds.visible(reached);
        mirror.completed.0.fetch_max(seen, Ordering::Release);
    }
    {
        let _guard = mirror.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
        mirror.wake_cv.notify_all();
    }
    default_fence_waiter().notify();
}

fn fence_watcher_loop(host: Arc<dyn HostGpu>, id: FenceId, mirror: Arc<FenceLiveMirror>) {
    crate::frame_cost::mark_background_thread();
    const WAIT_TIMEOUT_NS: u64 = 2_000_000;
    while !mirror.shutdown.load(Ordering::Acquire) {
        let target = mirror.pending_gpu_target.load(Ordering::Acquire);
        let cur = mirror.completed.0.load(Ordering::Acquire);
        if target <= cur {
            let mut guard = mirror.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            while !mirror.shutdown.load(Ordering::Acquire)
                && mirror.pending_gpu_target.load(Ordering::Acquire)
                    <= mirror.completed.0.load(Ordering::Acquire)
            {
                guard = mirror
                    .wake_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
            continue;
        }
        let wait_res = host.wait_fence(id, target, Some(WAIT_TIMEOUT_NS));
        crate::cmdlist::flush_ready_b4g4r4a4_readbacks(&host);
        let mirror_exposed = mirror.mirror_exposed.load(Ordering::Acquire);
        if let Ok(gpu) =
            poll_host_fence_value(host.as_ref(), id, "fence_watcher_loop", mirror_exposed)
        {
            let seen = mirror.holds.visible(gpu);
            mirror.completed.0.fetch_max(seen, Ordering::Release);
        }
        match wait_res {
            Ok(()) => {
                let seen = mirror.holds.visible(target);
                mirror.completed.0.fetch_max(seen, Ordering::Release);
                if seen < target {
                    // Reached by the GPU and held: the wait above no longer blocks.
                    let guard = mirror.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
                    if !mirror.shutdown.load(Ordering::Acquire) {
                        let _ = mirror
                            .wake_cv
                            .wait_timeout(guard, Duration::from_millis(1))
                            .unwrap_or_else(|e| e.into_inner());
                    }
                }
            }
            Err(GpuError::Timeout) => {}
            Err(_) => {
                let guard = mirror.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
                if !mirror.shutdown.load(Ordering::Acquire) {
                    let _ = mirror
                        .wake_cv
                        .wait_timeout(guard, Duration::from_millis(2))
                        .unwrap_or_else(|e| e.into_inner());
                }
            }
        }
    }
}

impl Drop for FenceState {
    fn drop(&mut self) {
        // If `GetCompletedValuePointer()` was previously called, the guest received a raw
        // pointer into `self.mirror.completed`. Emit a bounded, address-free diagnostic so
        // releasing a fence whose mirror pointer was exposed can be correlated with any
        // subsequent guest sentinel poll (such as reading `u64::MAX` from freed memory).
        if self.mirror.mirror_exposed.load(Ordering::Acquire) {
            trace_fence_drop_mirror_exposed(
                self.id,
                self.mirror.completed.0.load(Ordering::Acquire),
                self.mirror.pending_gpu_target.load(Ordering::Acquire),
                self.cpu_value.load(Ordering::Acquire),
            );
        }
        self.mirror.shutdown.store(true, Ordering::Release);
        default_fence_waiter().notify();
        {
            let _guard = self
                .mirror
                .wake_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.mirror.wake_cv.notify_all();
        }
        let handle = self
            .watcher_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
        self.host.destroy_fence(self.id);
    }
}

impl ComImpl for FenceState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12FENCE,
        IID_ID3D12FENCE1,
    ];
}

/// `ID3D12Fence` COM object type.
pub type ID3D12Fence = ComObject<ID3D12FenceVtbl, FenceState>;

static FENCE_VTBL: ID3D12FenceVtbl = ID3D12FenceVtbl {
    unknown: unknown_vtbl::<ID3D12FenceVtbl, FenceState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: ID3D12Fence::get_device,
    get_completed_value: fence_get_completed_value,
    set_event_on_completion: fence_set_event_on_completion,
    signal: fence_signal,
    get_creation_flags: fence_get_creation_flags,
    get_completed_value_pointer: fence_get_completed_value_pointer,
    xbox_discovery: [
        fence_xbox_ext_slot_13,
        fence_xbox_ext_slot_14,
        fence_xbox_ext_slot_15,
    ],
};

/// Create an `ID3D12Fence` / `ID3D12Fence1` COM object with explicit creation flags.
pub fn new_fence_with_flags(
    host: Arc<dyn HostGpu>,
    id: FenceId,
    initial_value: u64,
    creation_flags: u32,
    event_signaler: Option<FenceEventSignaler>,
) -> ComPtr<ID3D12Fence> {
    let mirror = Arc::new(FenceLiveMirror {
        completed: AlignedCompletedValue(AtomicU64::new(initial_value)),
        pending_gpu_target: AtomicU64::new(initial_value),
        mirror_exposed: AtomicBool::new(false),
        watcher_started: AtomicBool::new(false),
        shutdown: AtomicBool::new(false),
        wake_lock: Mutex::new(()),
        wake_cv: Condvar::new(),
        holds: Holds::default(),
    });
    ComObject::new(
        &FENCE_VTBL,
        FenceState {
            host,
            id,
            creation_flags,
            cpu_value: AtomicU64::new(initial_value),
            event_signaler,
            mirror,
            watcher_handle: Mutex::new(None),
            value_sync_scheduler: std::sync::OnceLock::new(),
            device: Default::default(),
        },
    )
}

/// Create an `ID3D12Fence` COM object with `creation_flags = 0`.
pub fn new_fence(
    host: Arc<dyn HostGpu>,
    id: FenceId,
    initial_value: u64,
    event_signaler: Option<FenceEventSignaler>,
) -> ComPtr<ID3D12Fence> {
    new_fence_with_flags(host, id, initial_value, 0, event_signaler)
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_get_completed_value(this: *mut c_void) -> u64 {
    // SAFETY: Caller passes a valid `ID3D12Fence`.
    let Some(obj) = (unsafe { ID3D12Fence::from_raw(this) }) else {
        trace_fence_completed_value_sentinel("fence_get_completed_value", "null_this");
        return u64::MAX;
    };
    if let Some(scheduler) = obj.state.value_sync_scheduler.get().and_then(|w| w.upgrade()) {
        scheduler.try_drain_ready();
    }
    let gpu = poll_host_fence_value(
        obj.state.host.as_ref(),
        obj.state.id,
        "fence_get_completed_value",
        obj.state.is_mirror_exposed(),
    )
    .unwrap_or_else(|error| {
        // A closed session must not make the value go backwards for a guest that keeps polling.
        if refused_by_quiet_exit(obj.state.host.as_ref(), &error) {
            obj.state.mirror.completed.0.load(Ordering::Acquire)
        } else {
            0
        }
    });
    let cpu = obj.state.cpu_value.load(Ordering::Acquire);
    let v = obj.state.mirror.holds.visible(gpu).max(cpu);
    crate::cmdlist::flush_ready_b4g4r4a4_readbacks(&obj.state.host);
    obj.state.mirror.completed.0.fetch_max(v, Ordering::Release);
    v
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_set_event_on_completion(
    this: *mut c_void,
    value: u64,
    h_event: *mut c_void,
) -> HRESULT {
    // SAFETY: Caller passes a valid `ID3D12Fence`.
    let Some(obj) = (unsafe { ID3D12Fence::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let cpu = obj.state.cpu_value.load(Ordering::Acquire);
    let gpu = poll_host_fence_value(
        obj.state.host.as_ref(),
        obj.state.id,
        "fence_set_event_on_completion",
        obj.state.is_mirror_exposed(),
    )
    .unwrap_or(0);
    if cpu.max(obj.state.mirror.holds.visible(gpu)) >= value {
        crate::cmdlist::flush_ready_b4g4r4a4_readbacks(&obj.state.host);
        if let Some(signaler) = &obj.state.event_signaler {
            signaler(h_event);
        }
        return S_OK;
    }
    if !h_event.is_null() {
        if let Some(signaler) = obj.state.event_signaler.clone() {
            crate::frame_cost::note_fence_event(h_event as u64);
            default_fence_waiter().enqueue(PendingFenceWait {
                host: Arc::clone(&obj.state.host),
                id: obj.state.id,
                value,
                event_addr: h_event as usize,
                signaler,
                mirror: Some(Arc::clone(&obj.state.mirror)),
            });
            return S_OK;
        }
    }
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::GuestWaitGpu);
    if obj
        .state
        .host
        .wait_fence(obj.state.id, value, None)
        .is_err()
    {
        return E_FAIL;
    }
    // Reached by the GPU; the CPU writes ahead of the value may still be running.
    for writes in obj.state.writes_before(value) {
        writes.wait(|| false);
    }
    crate::cmdlist::flush_ready_b4g4r4a4_readbacks(&obj.state.host);
    if let Some(signaler) = &obj.state.event_signaler {
        signaler(h_event);
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_signal(this: *mut c_void, value: u64) -> HRESULT {
    // SAFETY: Caller passes a valid `ID3D12Fence`.
    let Some(obj) = (unsafe { ID3D12Fence::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    trace_fence_sentinel_signal(
        "ID3D12Fence::Signal",
        obj.state.id,
        value,
        obj.state.is_mirror_exposed(),
    );
    obj.state.record_cpu_signal(value);
    if is_suspicious_fence_signal_value(value) {
        return S_OK;
    }
    match obj.state.host.signal_fence(obj.state.id, value) {
        Ok(()) | Err(GpuError::Unsupported(_)) => S_OK,
        Err(error) if refused_by_quiet_exit(obj.state.host.as_ref(), &error) => S_OK,
        Err(_) => E_FAIL,
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_get_creation_flags(this: *mut c_void) -> u32 {
    // SAFETY: Caller passes a valid `ID3D12Fence` (or null).
    let Some(obj) = (unsafe { ID3D12Fence::from_raw(this) }) else {
        return 0;
    };
    obj.state.creation_flags
}
}

fn trace_fence_get_completed_value_pointer(this: *mut c_void, value: u64) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    static COUNT: AtomicU32 = AtomicU32::new(0);
    if COUNT.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "[nyxia-d3d12] ID3D12Fence.GetCompletedValuePointer (this={this:p}) -> value={value}"
    );
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_get_completed_value_pointer(this: *mut c_void) -> *const u64 {
    // SAFETY: Caller passes a valid `ID3D12Fence` (or null).
    let Some(obj) = (unsafe { ID3D12Fence::from_raw(this) }) else {
        return std::ptr::null();
    };
    let gpu = poll_host_fence_value(
        obj.state.host.as_ref(),
        obj.state.id,
        "fence_get_completed_value_pointer",
        true,
    )
    .unwrap_or(0);
    let cpu = obj.state.cpu_value.load(Ordering::Acquire);
    let val = obj.state.mirror.holds.visible(gpu).max(cpu);
    let synced = obj
        .state
        .mirror
        .completed
        .0
        .fetch_max(val, Ordering::Release)
        .max(val);
    obj.state
        .mirror
        .mirror_exposed
        .store(true, Ordering::Release);
    obj.state.ensure_watcher_started();
    trace_fence_get_completed_value_pointer(this, synced);
    (&obj.state.mirror.completed.0 as *const AtomicU64).cast::<u64>()
}
}

fn trace_fence_ext_slot(slot: u32, this: *mut c_void, arg1: usize, arg2: usize, arg3: usize) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    let index = slot.saturating_sub(13);
    if index >= 3 {
        return;
    }
    static HIT_MASK: AtomicU32 = AtomicU32::new(0);
    let bit = 1u32 << index;
    if HIT_MASK.fetch_or(bit, Ordering::Relaxed) & bit != 0 {
        return;
    }
    eprintln!(
        "[nyxia-d3d12] ID3D12Fence.ext_slot[{slot}] (this={this:p}, a1={arg1:#x}, a2={arg2:#x}, a3={arg3:#x}) -> hr={}",
        crate::trace::format_hr(E_NOTIMPL)
    );
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_xbox_ext_slot_13(
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) -> HRESULT {
    trace_fence_ext_slot(13, this, arg1, arg2, arg3);
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_xbox_ext_slot_14(
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) -> HRESULT {
    trace_fence_ext_slot(14, this, arg1, arg2, arg3);
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn fence_xbox_ext_slot_15(
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) -> HRESULT {
    trace_fence_ext_slot(15, this, arg1, arg2, arg3);
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentinel_signal_formatter_classifies_u64_max_and_high_bit_without_addresses() {
        let token = opaque_fence_id(FenceId::new(7, 2));
        assert_eq!(token, (2u64 << 32) | 7);

        // Normal values below 1 << 56 produce no diagnostic line.
        assert!(!is_suspicious_fence_signal_value(0));
        assert!(!is_suspicious_fence_signal_value(
            FENCE_SIGNAL_HIGH_VALUE_THRESHOLD - 1
        ));
        assert_eq!(
            format_fence_sentinel_signal_diag(
                "ID3D12Fence::Signal",
                token,
                FENCE_SIGNAL_HIGH_VALUE_THRESHOLD - 1,
                false,
            ),
            None
        );

        // Exact threshold 1 << 56 formats as high_bit without any raw pointer text.
        let high_line = format_fence_sentinel_signal_diag(
            "ID3D12CommandQueue::Signal",
            token,
            FENCE_SIGNAL_HIGH_VALUE_THRESHOLD,
            true,
        )
        .expect("1 << 56 must trigger high_bit diagnostic");
        assert!(high_line.starts_with("[nyxia-d3d12] fence_sentinel_signal "));
        assert!(high_line.contains("source=ID3D12CommandQueue::Signal"));
        assert!(high_line.contains("fence=0x200000007"));
        assert!(high_line.contains("kind=high_bit"));
        assert!(high_line.contains("value=0x0100000000000000"));
        assert!(high_line.contains("mirror_exposed=true"));
        assert!(!high_line.contains("this="));
        assert!(!high_line.contains("ptr="));

        // u64::MAX formats as u64_max.
        let max_line =
            format_fence_sentinel_signal_diag("ID3D12Fence::Signal", token, u64::MAX, false)
                .expect("u64::MAX must trigger u64_max diagnostic");
        assert!(max_line.contains("source=ID3D12Fence::Signal"));
        assert!(max_line.contains("kind=u64_max"));
        assert!(max_line.contains("value=0xffffffffffffffff"));
        assert!(max_line.contains("mirror_exposed=false"));
        assert!(!max_line.contains("this="));
    }

    #[test]
    fn fence_value_anomaly_formatter_covers_u64_max_and_host_errors() {
        let token = opaque_fence_id(FenceId::new(3, 1));
        assert_eq!(
            format_fence_value_anomaly_diag("fence_watcher_loop", token, Ok(42), true),
            None
        );

        let max_line =
            format_fence_value_anomaly_diag("fence_watcher_loop", token, Ok(u64::MAX), true)
                .expect("Ok(u64::MAX) must format anomaly");
        assert!(max_line.starts_with("[nyxia-d3d12] fence_value_anomaly "));
        assert!(max_line.contains("site=fence_watcher_loop"));
        assert!(max_line.contains("fence=0x100000003"));
        assert!(max_line.contains("kind=u64_max"));
        assert!(max_line.contains("value=0xffffffffffffffff"));
        assert!(max_line.contains("mirror_exposed=true"));
        assert!(!max_line.contains("this="));

        let lost = GpuError::DeviceLost;
        let err_line =
            format_fence_value_anomaly_diag("fence_get_completed_value", token, Err(&lost), false)
                .expect("Err(DeviceLost) must format anomaly");
        assert!(err_line.contains("site=fence_get_completed_value"));
        assert!(err_line.contains("kind=host_error"));
        assert!(err_line.contains("err=DeviceLost"));
        assert!(err_line.contains("mirror_exposed=false"));
        assert!(!err_line.contains("this="));

        let invalid = GpuError::InvalidArgument("bad\n\"fence\"\targ");
        let sanitized = format_fence_value_anomaly_diag(
            "fence_get_completed_value_pointer",
            token,
            Err(&invalid),
            true,
        )
        .expect("Err(InvalidArgument) must format sanitized");
        assert!(!sanitized.contains('\n'));
        assert!(!sanitized.contains('\t'));
        assert!(sanitized.contains("err=InvalidArgument(\"bad 'fence' arg\")"));
    }

    #[test]
    fn completed_value_sentinel_and_mirror_drop_formatters_are_address_free() {
        let sentinel =
            format_fence_completed_value_sentinel_diag("fence_get_completed_value", "null_this");
        assert_eq!(
            sentinel,
            "[nyxia-d3d12] fence_completed_sentinel site=fence_get_completed_value reason=null_this returned=0xffffffffffffffff"
        );
        assert!(!sentinel.contains("this="));

        let token = opaque_fence_id(FenceId::new(11, 5));
        let drop_line = format_fence_drop_mirror_exposed_diag(token, 0x10, 0x12, 0x9);
        assert_eq!(
            drop_line,
            "[nyxia-d3d12] fence_drop_mirror_exposed fence=0x50000000b completed=0x10 pending_gpu_target=0x12 cpu_value=0x9"
        );
        assert!(!drop_line.contains("this="));
        assert!(!drop_line.contains("ptr="));
    }

    #[test]
    fn fence_diagnostic_emitters_enforce_strict_caps() {
        let token = opaque_fence_id(FenceId::new(1, 1));

        let sig_counter = AtomicU32::new(0);
        let mut sig_lines = Vec::new();
        for _ in 0..5 {
            emit_fence_sentinel_signal_with(
                &sig_counter,
                2,
                "ID3D12Fence::Signal",
                token,
                u64::MAX,
                false,
                |line| sig_lines.push(line.to_string()),
            );
        }
        assert_eq!(sig_lines.len(), 2);

        let val_counter = AtomicU32::new(0);
        let mut val_lines = Vec::new();
        for _ in 0..5 {
            emit_fence_value_anomaly_with(
                &val_counter,
                3,
                "notify_gpu_signal",
                token,
                Err(&GpuError::InvalidHandle),
                true,
                |line| val_lines.push(line.to_string()),
            );
        }
        assert_eq!(val_lines.len(), 3);

        let comp_counter = AtomicU32::new(0);
        let mut comp_lines = Vec::new();
        for _ in 0..4 {
            emit_fence_completed_value_sentinel_with(
                &comp_counter,
                1,
                "fence_get_completed_value",
                "null_this",
                |line| comp_lines.push(line.to_string()),
            );
        }
        assert_eq!(comp_lines.len(), 1);

        let drop_counter = AtomicU32::new(0);
        let mut drop_lines = Vec::new();
        for _ in 0..4 {
            emit_fence_drop_mirror_exposed_with(&drop_counter, 2, token, 1, 2, 1, |line| {
                drop_lines.push(line.to_string());
            });
        }
        assert_eq!(drop_lines.len(), 2);
    }

    fn signal_mock_fence(host: &Arc<dyn HostGpu>, fence: FenceId, value: u64) {
        let cmd = host
            .create_command_list(gantry_host_api::command::CommandListKind::Copy)
            .expect("create empty copy cmdlist");
        host.begin_command_list(cmd).expect("begin");
        host.end_command_list(cmd).expect("end");
        host.submit(&gantry_host_api::command::SubmitDesc::new(&[cmd]).signalling(fence, value))
            .expect("signal mock fence");
        host.destroy_command_list(cmd);
    }

    #[test]
    fn persistent_fence_waiter_reuses_single_thread_across_1000_waits() {
        use gantry_host_api::mock::MockHost;

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let fence = host.create_fence(0).expect("create mock fence");
        let waiter = FenceWaiter::new();
        let signaled = Arc::new(AtomicUsize::new(0));
        let sig_c = Arc::clone(&signaled);
        let signaler: FenceEventSignaler = Arc::new(move |_| {
            sig_c.fetch_add(1, Ordering::AcqRel);
        });

        for i in 1..=1_000u64 {
            waiter.enqueue(PendingFenceWait {
                host: Arc::clone(&host),
                id: fence,
                value: i,
                event_addr: i as usize,
                signaler: Arc::clone(&signaler),
                mirror: None,
            });
        }
        assert!(waiter.spawned_thread_count() <= 1);
        signal_mock_fence(&host, fence, 1_000);
        waiter.notify();

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while signaled.load(Ordering::Acquire) < 1_000 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(signaled.load(Ordering::Acquire), 1_000);
        assert_eq!(waiter.spawned_thread_count(), 1);
        assert_eq!(waiter.pending_count(), 0);

        drop(waiter);
        host.destroy_fence(fence);
    }

    #[test]
    fn persistent_fence_waiter_out_of_order_completion_never_starves() {
        use gantry_host_api::mock::MockHost;

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let slow_fence = host.create_fence(0).expect("slow fence");
        let fast_fence = host.create_fence(0).expect("fast fence");
        let waiter = FenceWaiter::new();
        let events = Arc::new(Mutex::new(Vec::<usize>::new()));
        let ev_c = Arc::clone(&events);
        let signaler: FenceEventSignaler = Arc::new(move |h| {
            ev_c.lock().unwrap().push(h as usize);
        });
        let slow_mirror = Arc::new(FenceLiveMirror {
            completed: AlignedCompletedValue(AtomicU64::new(0)),
            pending_gpu_target: AtomicU64::new(0),
            mirror_exposed: AtomicBool::new(false),
            watcher_started: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            wake_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
            holds: Holds::default(),
        });

        // Enqueue early uncompleted wait first, then fast wait second.
        waiter.enqueue(PendingFenceWait {
            host: Arc::clone(&host),
            id: slow_fence,
            value: 999,
            event_addr: 0x1001,
            signaler: Arc::clone(&signaler),
            mirror: Some(Arc::clone(&slow_mirror)),
        });
        waiter.enqueue(PendingFenceWait {
            host: Arc::clone(&host),
            id: fast_fence,
            value: 1,
            event_addr: 0x2002,
            signaler: Arc::clone(&signaler),
            mirror: None,
        });

        signal_mock_fence(&host, fast_fence, 1);
        waiter.notify();

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while events.lock().unwrap().is_empty() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(*events.lock().unwrap(), vec![0x2002]);

        // Destroying slow fence's mirror drops its queued wait cleanly.
        slow_mirror.shutdown.store(true, Ordering::Release);
        waiter.notify();
        let drop_deadline = std::time::Instant::now() + Duration::from_secs(2);
        while waiter.pending_count() > 0 && std::time::Instant::now() < drop_deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(waiter.pending_count(), 0);
        assert_eq!(waiter.spawned_thread_count(), 1);

        drop(waiter);
        host.destroy_fence(fast_fence);
        host.destroy_fence(slow_fence);
    }
}
