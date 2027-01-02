//! The background sampler thread and the weak handles it reads through.

use std::io::Write as _;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gantry_host_api::HostGpu;
use nyxia_d3d12::SessionHostGpu;
use nyxia_hle::{GuestMemoryLedger, KernelContext};

use crate::boot_summary::MemoryLedgerSummary;

use super::fields::{LedgerInputs, Sample, build_sample};

const ENV_VAR: &str = "NYXIA_MEM_LEDGER";
const INTERVAL: Duration = Duration::from_secs(2);
/// How long `stop` waits for the final sample. A walk can block on a lock held by a hung guest
/// thread, and the ledger must never keep a timed-out session from ending.
const STOP_WAIT: Duration = Duration::from_secs(5);

#[derive(Default)]
struct State {
    stop: bool,
    host: Option<Weak<SessionHostGpu>>,
    /// Plain counters; holds nothing of the kernel context.
    guest: Option<Arc<GuestMemoryLedger>>,
    /// Weak handle for periodic allocation-origin classification during `[nyxia-mem]` ticks.
    kernel: Option<Weak<KernelContext>>,
    samples: u64,
    last: Option<Sample>,
    peak_private: Option<Sample>,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    wake: Condvar,
}

impl Shared {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// Stops a [`MemLedger`] when dropped.
pub(crate) struct StopOnDrop(Arc<MemLedger>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.stop();
    }
}

/// Per-session memory ledger. The default value is disabled: no thread and no walks.
#[derive(Default)]
pub(crate) struct MemLedger {
    shared: Arc<Shared>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl MemLedger {
    /// Start sampling when `NYXIA_MEM_LEDGER=1`; `t_ms` counts from `session_started_at`.
    pub(crate) fn from_env(session_started_at: Instant) -> Arc<Self> {
        let enabled = std::env::var(ENV_VAR).is_ok_and(|v| v == "1");
        Arc::new(if enabled {
            Self::start(session_started_at, INTERVAL, |line| {
                let mut err = std::io::stderr().lock();
                let _ = writeln!(err, "{line}");
                let _ = err.flush();
            })
        } else {
            Self::default()
        })
    }

    pub(super) fn start(
        session_started_at: Instant,
        interval: Duration,
        emit: impl Fn(&str) + Send + 'static,
    ) -> Self {
        let shared = Arc::new(Shared::default());
        let worker = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("nyxia-mem-ledger".to_string())
            .spawn(move || run(&worker, session_started_at, interval, &emit))
            .ok();
        Self {
            shared,
            thread: Mutex::new(thread),
        }
    }

    pub(crate) fn attach_host(&self, host: &Arc<SessionHostGpu>) {
        self.shared.state().host = Some(Arc::downgrade(host));
    }

    pub(crate) fn attach_guest(&self, kernel: &Arc<KernelContext>) {
        let mut state = self.shared.state();
        state.guest = Some(kernel.guest_memory_ledger());
        state.kernel = Some(Arc::downgrade(kernel));
    }

    /// Take a final sample and join the thread. Call before the session is torn down; later
    /// calls do nothing. A sample still blocked after [`STOP_WAIT`] is abandoned.
    pub(crate) fn stop(&self) {
        let thread = self.thread.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(thread) = thread {
            self.shared.state().stop = true;
            self.shared.wake.notify_all();
            let deadline = Instant::now() + STOP_WAIT;
            while !thread.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(2));
            }
            // An unfinished thread is detached rather than joined.
            if thread.is_finished() {
                let _ = thread.join();
            }
        }
    }

    /// [`Self::stop`] when the returned guard is dropped.
    pub(crate) fn stop_on_drop(self: &Arc<Self>) -> StopOnDrop {
        StopOnDrop(Arc::clone(self))
    }

    #[cfg(test)]
    pub(super) fn is_running(&self) -> bool {
        self.thread
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some()
    }

    /// The `summary.json` section, or `None` when disabled or nothing was sampled.
    pub(crate) fn summary(&self) -> Option<MemoryLedgerSummary> {
        let state = self.shared.state();
        let last = state.last.as_ref()?;
        Some(MemoryLedgerSummary {
            samples: state.samples,
            final_sample: last.to_summary(),
            peak_private: state.peak_private.as_ref().unwrap_or(last).to_summary(),
        })
    }
}

impl std::fmt::Debug for MemLedger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemLedger").finish_non_exhaustive()
    }
}

impl Drop for MemLedger {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run(shared: &Shared, started: Instant, interval: Duration, emit: &dyn Fn(&str)) {
    loop {
        // A stop requested before this sample makes it the final one.
        let (stopping, host, guest, kernel) = {
            let state = shared.state();
            (
                state.stop,
                state.host.clone(),
                state.guest.clone(),
                state.kernel.clone(),
            )
        };
        let t_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let began = Instant::now();
        // The heaps are walked for the final sample only; see `query_process_extras`.
        let mut inputs = gather(host.as_ref(), guest.as_deref(), kernel.as_ref(), stopping);
        inputs.sample_us = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
        let sample = build_sample(t_ms, &inputs);
        emit(&sample.line());
        let mut state = shared.state();
        state.samples += 1;
        if state
            .peak_private
            .as_ref()
            .is_none_or(|peak| sample.private_bytes >= peak.private_bytes)
        {
            state.peak_private = Some(sample.clone());
        }
        state.last = Some(sample);
        if stopping {
            break;
        }
        let _unused = shared
            .wake
            .wait_timeout_while(state, interval, |state| !state.stop)
            .unwrap_or_else(|p| p.into_inner());
    }
}

/// Take one on-demand memory ledger sample without walking OS heaps (`walk_heaps = false`).
///
/// Works even when `NYXIA_MEM_LEDGER=1` is not set.
#[allow(dead_code)]
pub(crate) fn snapshot_once(
    session_started_at: Instant,
    host: Option<&Weak<SessionHostGpu>>,
    guest: Option<&GuestMemoryLedger>,
) -> crate::boot_summary::MemoryLedgerSample {
    let t_ms = u64::try_from(session_started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
    let began = Instant::now();
    let mut inputs = gather(host, guest, None, false);
    inputs.sample_us = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
    build_sample(t_ms, &inputs).to_summary()
}

/// Non-blocking on-demand memory ledger sample without walking OS heaps (`walk_heaps = false`).
///
/// Uses `try_lock`/`try_read` on every D3D12, host-resource, and kernel virtual-memory lock,
/// returning `Err(reason)` immediately instead of waiting when a lock is held.
pub(crate) fn try_snapshot_once(
    session_started_at: Instant,
    host: Option<&Weak<SessionHostGpu>>,
    guest: Option<&GuestMemoryLedger>,
    kernel: Option<&KernelContext>,
) -> Result<crate::boot_summary::MemoryLedgerSample, &'static str> {
    let t_ms = u64::try_from(session_started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
    let began = Instant::now();
    let mut inputs = try_gather(host, guest, kernel)?;
    inputs.sample_us = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
    Ok(build_sample(t_ms, &inputs).to_summary())
}

fn try_gather(
    host: Option<&Weak<SessionHostGpu>>,
    guest: Option<&GuestMemoryLedger>,
    kernel: Option<&KernelContext>,
) -> Result<LedgerInputs, &'static str> {
    let host = host.and_then(Weak::upgrade);
    let host_resources = match host.as_ref() {
        Some(h) => h
            .try_resource_stats()
            .ok_or("session_host resources lock held")?,
        None => Default::default(),
    };
    let try_query_fn = kernel.map(|k| {
        move |addr: usize| {
            k.try_query_virtual_allocation(addr)
                .map(|opt| {
                    opt.map(|info| nyxia_d3d12::GuestVirtualAllocation {
                        allocation_base: info.allocation_base,
                        allocation_size: info.allocation_size,
                        region_base: info.region_base,
                        region_size: info.region_size,
                        committed: info.committed,
                        protection: info.protection,
                        is_physical: info.is_physical,
                    })
                })
                .map_err(|_| nyxia_d3d12::mem_ledger::MemoryLedgerBusy {
                    reason: "kernel virtual_memory lock held",
                })
        }
    });
    let try_query_ref: Option<&nyxia_d3d12::mem_ledger::TryVirtualAllocationQuery<'_>> =
        try_query_fn
            .as_ref()
            .map(|f| f as &nyxia_d3d12::mem_ledger::TryVirtualAllocationQuery<'_>);
    let try_origin_fn = kernel.map(|k| {
        move |addr: usize| {
            k.try_query_virtual_allocation(addr)
                .map(|opt| opt.map(|info| map_origin(info.origin)))
                .map_err(|_| nyxia_d3d12::mem_ledger::MemoryLedgerBusy {
                    reason: "kernel virtual_memory lock held",
                })
        }
    });
    let try_origin_ref: Option<&nyxia_d3d12::mem_ledger::TryAllocationOriginQuery<'_>> =
        try_origin_fn
            .as_ref()
            .map(|f| f as &nyxia_d3d12::mem_ledger::TryAllocationOriginQuery<'_>);
    let d3d12 = nyxia_d3d12::mem_ledger::try_snapshot_memory_ledger_with_origin(
        try_query_ref,
        try_origin_ref,
    )
    .map_err(|busy| busy.reason)?;
    let detached = nyxia_hle::detached_guest_memory_snapshot();
    Ok(LedgerInputs {
        process: crate::perf_hud::query_process_memory_detail(),
        extras: crate::perf_hud::query_process_extras(false),
        sample_us: 0,
        vram: host.as_ref().and_then(|h| h.memory_budget_usage()),
        gpu: host.as_ref().and_then(|h| h.memory_stats()),
        host: host_resources,
        d3d12,
        guest: guest.map_or(detached, |g| g.snapshot().saturating_add(detached)),
        sections: nyxia_os::section_ledger_snapshot(),
        buffer_cpu_shadow_bytes: nyxia_d3d12::trace::resource_memory_profile_snapshot()
            .buffer_cpu_shadow_bytes,
        rust_heap: crate::alloc_stats::PROCESS.snapshot(),
    })
}

fn map_origin(
    origin: nyxia_hle::VirtualAllocationOrigin,
) -> nyxia_d3d12::exports::GuestAllocationOrigin {
    match origin {
        nyxia_hle::VirtualAllocationOrigin::XMemGraphics => {
            nyxia_d3d12::exports::GuestAllocationOrigin::XMemGraphics
        }
        nyxia_hle::VirtualAllocationOrigin::XMemVirtualAlloc => {
            nyxia_d3d12::exports::GuestAllocationOrigin::XMemVirtualAlloc
        }
        nyxia_hle::VirtualAllocationOrigin::VirtualAlloc => {
            nyxia_d3d12::exports::GuestAllocationOrigin::VirtualAlloc
        }
        nyxia_hle::VirtualAllocationOrigin::XMemAllocDefault => {
            nyxia_d3d12::exports::GuestAllocationOrigin::XMemAllocDefault
        }
        nyxia_hle::VirtualAllocationOrigin::MemPhysical => {
            nyxia_d3d12::exports::GuestAllocationOrigin::MemPhysical
        }
    }
}

/// Read every source. No lock of this module is held, and the host is only upgraded here.
fn gather(
    host: Option<&Weak<SessionHostGpu>>,
    guest: Option<&GuestMemoryLedger>,
    kernel: Option<&Weak<KernelContext>>,
    walk_heaps: bool,
) -> LedgerInputs {
    let host = host.and_then(Weak::upgrade);
    let kernel = kernel.and_then(Weak::upgrade);
    let origin_fn = kernel.as_ref().map(|k| {
        move |addr: usize| {
            k.query_virtual_allocation(addr)
                .map(|info| map_origin(info.origin))
        }
    });
    let origin_ref = origin_fn
        .as_ref()
        .map(|f| f as &dyn Fn(usize) -> Option<nyxia_d3d12::exports::GuestAllocationOrigin>);
    let detached = nyxia_hle::detached_guest_memory_snapshot();
    LedgerInputs {
        process: crate::perf_hud::query_process_memory_detail(),
        extras: crate::perf_hud::query_process_extras(walk_heaps),
        sample_us: 0,
        vram: host.as_ref().and_then(|h| h.memory_budget_usage()),
        gpu: host.as_ref().and_then(|h| h.memory_stats()),
        host: host
            .as_ref()
            .map_or_else(Default::default, |h| h.resource_stats()),
        d3d12: nyxia_d3d12::mem_ledger::snapshot_memory_ledger_with_origin(origin_ref),
        guest: guest.map_or(detached, |g| g.snapshot().saturating_add(detached)),
        sections: nyxia_os::section_ledger_snapshot(),
        buffer_cpu_shadow_bytes: nyxia_d3d12::trace::resource_memory_profile_snapshot()
            .buffer_cpu_shadow_bytes,
        rust_heap: crate::alloc_stats::PROCESS.snapshot(),
    }
}
