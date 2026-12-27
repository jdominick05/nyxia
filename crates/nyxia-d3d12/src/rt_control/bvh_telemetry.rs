//! Opt-in device-scoped `u32[20]` (`80` B) GPU counter buffer for Gantry software BVH
//! telemetry (`BvhTelemetry::CountersAt`, `u32[16]` at `[0..16]`) plus Nyxia `F_va` VA-table
//! translation miss/write-protect telemetry (`[16..20]`, `NYXIA_RT_BVH_TELEMETRY=1`, `#1019`,
//! `#1067`).
//!
//! Counters are **cumulative `u32` device-scope relaxed atomics since device creation** (they may
//! wrap on very long runs). Zero host buffers are allocated unless `bvh_telemetry_enabled` is true.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, CommandListKind, SubmitDesc};
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::{BufferId, HostGpu};

/// Number of `u32` counter slots written by upstream Gantry `BvhTelemetry::CountersAt` (`[0..16]`).
pub const GANTRY_BVH_TELEMETRY_COUNTER_COUNT: usize = 16;
/// Byte size of upstream Gantry's `u32[16]` counter prefix (`64` bytes, offsets `{0..=60}` step 4).
pub const GANTRY_BVH_TELEMETRY_BUFFER_BYTES: u64 = (GANTRY_BVH_TELEMETRY_COUNTER_COUNT * 4) as u64;
/// Total number of `u32` counter slots in Nyxia's telemetry buffer (`16` Gantry + `4` Nyxia `F_va`).
pub const BVH_TELEMETRY_COUNTER_COUNT: usize = 20;
/// Byte size of the `u32[20]` counter buffer (`80` bytes).
pub const BVH_TELEMETRY_BUFFER_BYTES: u64 = (BVH_TELEMETRY_COUNTER_COUNT * 4) as u64;
/// Number of 32-bit root-constant dwords holding the 64-bit counter-buffer BDA (`[lo, hi]`).
pub const BVH_TELEMETRY_BINDING_DWORDS: u32 = 2;

/// Byte offset (`+64`, slot `[16]`) for `F_va` total read misses (`is_write == false`).
pub const FVA_TELEMETRY_OFFSET_ALL_READ_MISSES: u64 = 64;
/// Byte offset (`+68`, slot `[17]`) for `F_va` writes dropped by `VA_ENTRY_FLAG_WRITE_PROTECTED`.
pub const FVA_TELEMETRY_OFFSET_WP_DROPPED_WRITES: u64 = 68;
/// Byte offset (`+72`, slot `[18]`) for `F_va` unmapped write misses (`is_write == true`).
pub const FVA_TELEMETRY_OFFSET_WRITE_MISSES_UNMAPPED: u64 = 72;

/// Maximum canonical 48-bit GPU virtual address allowed by Gantry.
const MAX_BDA_EXCLUSIVE: u64 = 1u64 << 48;

/// Decoded `u32[20]` (`80` B) software BVH + `F_va` telemetry counter block (`#1019`, `#1067`).
///
/// Slots `[0..16]` match upstream `gfx10-spv` `BvhTelemetry::CountersAt` (`gantry#236`);
/// slots `[16..20]` hold Nyxia's `F_va` translation counters (`[19]` reserved `0`).
/// Per-device counters are cumulative `u32` device-scope atomics since device creation and may wrap
/// on very long runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BvhTelemetrySnapshot {
    /// Non-empty `box16` child slab tests (empty `u32::MAX` slots skipped, slot `[0]`, `+0`).
    pub box16_tests: u32,
    /// Non-empty `box32` child slab tests (empty `u32::MAX` slots skipped, slot `[1]`, `+4`).
    pub box32_tests: u32,
    /// Triangle node tests entered (including bad-ray entries, slot `[2]`, `+8`).
    pub tri_tests: u32,
    /// Triangle node tests where `hit` is true (slot `[3]`, `+12`).
    pub tri_hits: u32,
    /// Non-empty box child slab tests that hit (slot `[4]`, `+16`).
    pub box_hits: u32,
    /// Active lanes reaching `invalid_blk` or `GuestVaHook` returning `0` (slot `[5]`, `+20`).
    pub invalid_nodes: u32,
    /// Active lanes in `tri_tests` where T1/T2 input guards failed or `t_denom == 0.0` (slot `[6]`, `+24`).
    pub tri_bad_or_degenerate: u32,
    /// Active lanes where `BvhAddressMode::GuestVaHook` returned `0`, a subset of `invalid_nodes` (slot `[7]`, `+28`).
    pub translate_invalid_nodes: u32,
    /// Non-empty box child tests with valid ray and non-NaN bounds where canonical `min > max` on
    /// at least one axis (slot `[8]`, `+32`).
    pub box_inverted_bounds_rejected: u32,
    /// `box_hits` whose child pointer tag matches `box16` or `box32` (slot `[9]`, `+36`).
    pub box_hit_child_box: u32,
    /// `box_hits` whose child pointer tag lies in triangle tags `0..=3` (slot `[10]`, `+40`).
    pub box_hit_child_tri: u32,
    /// `box_hits` whose child pointer tag is `6` (`InstanceNode`, slot `[11]`, `+44`).
    pub box_hit_child_instance: u32,
    /// `box_hits` with any other child pointer tag (e.g. tag `7`, slot `[12]`, `+48`).
    pub box_hit_child_other: u32,
    /// Non-empty box child tests with valid ray where at least one bound is NaN (slot `[13]`, `+52`).
    pub box_nan_bounds_rejected: u32,
    /// Non-empty box child tests where the ray failed R1 input guards (slot `[14]`, `+56`).
    pub box_ray_bad_rejected: u32,
    /// Non-empty box child tests with valid ray and valid non-inverted bounds that missed the slab
    /// test (slot `[15]`, `+60`).
    pub box_miss_slab: u32,
    /// Total `F_va(..., is_write = false)` unmapped read misses across BVH and non-BVH shaders
    /// (slot `[16]`, `+64`).
    pub fva_all_read_misses: u32,
    /// `F_va(..., is_write = true)` hits on mapped entries with `VA_ENTRY_FLAG_WRITE_PROTECTED`
    /// set (dropped to `sink_sentinel`, slot `[17]`, `+68`).
    pub fva_wp_dropped_writes: u32,
    /// `F_va(..., is_write = true)` unmapped write misses (slot `[18]`, `+72`).
    pub fva_write_misses_unmapped: u32,
}

impl BvhTelemetrySnapshot {
    /// Derived non-BVH `F_va` read misses (`fva_all_read_misses.saturating_sub(translate_invalid_nodes)`).
    #[inline]
    #[must_use]
    pub const fn fva_read_misses_non_bvh(self) -> u32 {
        self.fva_all_read_misses
            .saturating_sub(self.translate_invalid_nodes)
    }

    /// Decode from 20 `u32` words in fixed Gantry (`[0..16]`) + Nyxia `F_va` (`[16..20]`) order.
    #[inline]
    #[must_use]
    pub const fn from_words(words: [u32; BVH_TELEMETRY_COUNTER_COUNT]) -> Self {
        Self {
            box16_tests: words[0],
            box32_tests: words[1],
            tri_tests: words[2],
            tri_hits: words[3],
            box_hits: words[4],
            invalid_nodes: words[5],
            tri_bad_or_degenerate: words[6],
            translate_invalid_nodes: words[7],
            box_inverted_bounds_rejected: words[8],
            box_hit_child_box: words[9],
            box_hit_child_tri: words[10],
            box_hit_child_instance: words[11],
            box_hit_child_other: words[12],
            box_nan_bounds_rejected: words[13],
            box_ray_bad_rejected: words[14],
            box_miss_slab: words[15],
            fva_all_read_misses: words[16],
            fva_wp_dropped_writes: words[17],
            fva_write_misses_unmapped: words[18],
        }
    }

    /// Decode from 80 little-endian bytes read back from the GPU counter buffer.
    #[inline]
    #[must_use]
    pub fn from_le_bytes(bytes: &[u8; BVH_TELEMETRY_BUFFER_BYTES as usize]) -> Self {
        let mut words = [0u32; BVH_TELEMETRY_COUNTER_COUNT];
        for (i, word) in words.iter_mut().enumerate() {
            let off = i * 4;
            *word =
                u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        }
        Self::from_words(words)
    }

    /// Encode back to 20 `u32` words in fixed counter order (slot `[19]` reserved `0`).
    #[inline]
    #[must_use]
    pub const fn to_words(self) -> [u32; BVH_TELEMETRY_COUNTER_COUNT] {
        [
            self.box16_tests,
            self.box32_tests,
            self.tri_tests,
            self.tri_hits,
            self.box_hits,
            self.invalid_nodes,
            self.tri_bad_or_degenerate,
            self.translate_invalid_nodes,
            self.box_inverted_bounds_rejected,
            self.box_hit_child_box,
            self.box_hit_child_tri,
            self.box_hit_child_instance,
            self.box_hit_child_other,
            self.box_nan_bounds_rejected,
            self.box_ray_bad_rejected,
            self.box_miss_slab,
            self.fva_all_read_misses,
            self.fva_wp_dropped_writes,
            self.fva_write_misses_unmapped,
            0,
        ]
    }

    /// Accumulate two snapshots with saturating `u32` addition (for multi-device aggregation).
    #[inline]
    #[must_use]
    pub const fn saturating_add(self, other: Self) -> Self {
        Self {
            box16_tests: self.box16_tests.saturating_add(other.box16_tests),
            box32_tests: self.box32_tests.saturating_add(other.box32_tests),
            tri_tests: self.tri_tests.saturating_add(other.tri_tests),
            tri_hits: self.tri_hits.saturating_add(other.tri_hits),
            box_hits: self.box_hits.saturating_add(other.box_hits),
            invalid_nodes: self.invalid_nodes.saturating_add(other.invalid_nodes),
            tri_bad_or_degenerate: self
                .tri_bad_or_degenerate
                .saturating_add(other.tri_bad_or_degenerate),
            translate_invalid_nodes: self
                .translate_invalid_nodes
                .saturating_add(other.translate_invalid_nodes),
            box_inverted_bounds_rejected: self
                .box_inverted_bounds_rejected
                .saturating_add(other.box_inverted_bounds_rejected),
            box_hit_child_box: self
                .box_hit_child_box
                .saturating_add(other.box_hit_child_box),
            box_hit_child_tri: self
                .box_hit_child_tri
                .saturating_add(other.box_hit_child_tri),
            box_hit_child_instance: self
                .box_hit_child_instance
                .saturating_add(other.box_hit_child_instance),
            box_hit_child_other: self
                .box_hit_child_other
                .saturating_add(other.box_hit_child_other),
            box_nan_bounds_rejected: self
                .box_nan_bounds_rejected
                .saturating_add(other.box_nan_bounds_rejected),
            box_ray_bad_rejected: self
                .box_ray_bad_rejected
                .saturating_add(other.box_ray_bad_rejected),
            box_miss_slab: self.box_miss_slab.saturating_add(other.box_miss_slab),
            fva_all_read_misses: self
                .fva_all_read_misses
                .saturating_add(other.fva_all_read_misses),
            fva_wp_dropped_writes: self
                .fva_wp_dropped_writes
                .saturating_add(other.fva_wp_dropped_writes),
            fva_write_misses_unmapped: self
                .fva_write_misses_unmapped
                .saturating_add(other.fva_write_misses_unmapped),
        }
    }

    /// Return `true` when every counter slot is zero.
    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.box16_tests == 0
            && self.box32_tests == 0
            && self.tri_tests == 0
            && self.tri_hits == 0
            && self.box_hits == 0
            && self.invalid_nodes == 0
            && self.tri_bad_or_degenerate == 0
            && self.translate_invalid_nodes == 0
            && self.box_inverted_bounds_rejected == 0
            && self.box_hit_child_box == 0
            && self.box_hit_child_tri == 0
            && self.box_hit_child_instance == 0
            && self.box_hit_child_other == 0
            && self.box_nan_bounds_rejected == 0
            && self.box_ray_bad_rejected == 0
            && self.box_miss_slab == 0
            && self.fva_all_read_misses == 0
            && self.fva_wp_dropped_writes == 0
            && self.fva_write_misses_unmapped == 0
    }
}

struct AllocatedBuffers {
    counter_buf: BufferId,
    staging_buf: BufferId,
    bda: u64,
}

struct BufferInner {
    buffers: Option<AllocatedBuffers>,
    init_failed: bool,
    readback_wait_failed: bool,
    destroyed: bool,
    session_epoch: u64,
}

struct ReadbackOutcome {
    snapshot: Option<BvhTelemetrySnapshot>,
    fence_wait_failed: bool,
}

/// Global session tracking state (mirrors `GLOBAL_RT_TIMESTAMPS`).
#[derive(Default)]
struct GlobalBvhTelemetryState {
    epoch: u64,
    /// Cumulative snapshot folded from devices already torn down during the current session.
    retired: Option<BvhTelemetrySnapshot>,
}

static BVH_TELEMETRY_SESSION_EPOCH: AtomicU64 = AtomicU64::new(0);
static GLOBAL_BVH_TELEMETRY: OnceLock<Mutex<GlobalBvhTelemetryState>> = OnceLock::new();
static LIVE_BVH_TELEMETRY: OnceLock<Mutex<Vec<Weak<BvhTelemetryBuffer>>>> = OnceLock::new();

fn global_bvh_telemetry() -> &'static Mutex<GlobalBvhTelemetryState> {
    GLOBAL_BVH_TELEMETRY.get_or_init(|| Mutex::new(GlobalBvhTelemetryState::default()))
}

fn live_bvh_telemetry() -> &'static Mutex<Vec<Weak<BvhTelemetryBuffer>>> {
    LIVE_BVH_TELEMETRY.get_or_init(|| Mutex::new(Vec::new()))
}

fn register_live_buffer(buf: &Arc<BvhTelemetryBuffer>) {
    let mut reg = live_bvh_telemetry()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    reg.retain(|w| w.strong_count() > 0);
    reg.push(Arc::downgrade(buf));
}

/// Reset the process-global BVH telemetry accumulator and advance the session epoch at the start
/// of a boot-probe session so snapshots from prior sessions cannot leak across boundaries.
pub fn begin_bvh_telemetry_session() {
    let mut global = global_bvh_telemetry()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    global.epoch = global.epoch.wrapping_add(1).max(1);
    BVH_TELEMETRY_SESSION_EPOCH.store(global.epoch, Ordering::Release);
    global.retired = None;
}

/// Read back and aggregate cumulative BVH telemetry counters across all live allocated device
/// buffers plus any devices already quiesced during the current session.
///
/// Returns `None` when no counter buffer was allocated (or all readbacks failed). Never panics or
/// fails the probe.
#[must_use]
pub fn snapshot_global_bvh_telemetry() -> Option<BvhTelemetrySnapshot> {
    let live: Vec<Arc<BvhTelemetryBuffer>> = {
        let mut reg = live_bvh_telemetry()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut out = Vec::with_capacity(reg.len());
        reg.retain(|w| match w.upgrade() {
            Some(arc) => {
                out.push(arc);
                true
            }
            None => false,
        });
        out
    };
    let mut combined: Option<BvhTelemetrySnapshot> = global_bvh_telemetry()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .retired;
    for buf in live {
        if let Some(snap) = buf.readback() {
            combined = Some(match combined {
                Some(cur) => cur.saturating_add(snap),
                None => snap,
            });
        }
    }
    combined
}

/// Device-scoped lazy owner for the 80-byte (`u32[20]`) software BVH + `F_va` telemetry counter buffer.
///
/// Allocates **zero** host buffers when `bvh_telemetry_enabled` is false (default).
pub struct BvhTelemetryBuffer {
    host: Arc<dyn HostGpu>,
    has_buffers: AtomicBool,
    cached_bda: AtomicU64,
    inner: Mutex<BufferInner>,
}

impl BvhTelemetryBuffer {
    /// Construct a lazy, zero-allocation telemetry buffer owner registered for global snapshots.
    #[must_use]
    pub fn new(host: Arc<dyn HostGpu>) -> Arc<Self> {
        let arc = Self::new_with_registration(host, true);
        arc
    }

    /// Construct a standalone telemetry buffer owner (for unit tests without global registry noise).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn new_isolated(host: Arc<dyn HostGpu>) -> Arc<Self> {
        Self::new_with_registration(host, false)
    }

    fn new_with_registration(host: Arc<dyn HostGpu>, register: bool) -> Arc<Self> {
        let arc = Arc::new(Self {
            host,
            has_buffers: AtomicBool::new(false),
            cached_bda: AtomicU64::new(0),
            inner: Mutex::new(BufferInner {
                buffers: None,
                init_failed: false,
                readback_wait_failed: false,
                destroyed: false,
                session_epoch: BVH_TELEMETRY_SESSION_EPOCH.load(Ordering::Acquire),
            }),
        });
        if register {
            register_live_buffer(&arc);
        }
        arc
    }

    /// Return `true` if host counter + staging buffers have been allocated.
    #[inline]
    #[must_use]
    pub fn has_allocated_host_resources(&self) -> bool {
        self.has_buffers.load(Ordering::Acquire)
    }

    /// Fast lock-free read of the counter-buffer BDA (`0` if unallocated, disabled, or destroyed).
    #[inline]
    #[must_use]
    pub fn bda_if_allocated(&self) -> u64 {
        self.cached_bda.load(Ordering::Acquire)
    }

    /// Ensure the zero-initialized `u32[20]` counter buffer is allocated and return its canonical
    /// non-zero 48-bit BDA. Returns `None` (zero allocation) when `enabled` is `false`, or when
    /// the host lacks `buffer_device_address` or initialization fails.
    pub fn ensure_bda(&self, enabled: bool) -> Option<u64> {
        if !enabled {
            return None;
        }
        let fast = self.cached_bda.load(Ordering::Acquire);
        if fast != 0 {
            return Some(fast);
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(ref b) = inner.buffers {
            return Some(b.bda);
        }
        if inner.init_failed || inner.destroyed {
            return None;
        }
        match allocate_zeroed_buffers(&*self.host) {
            Some(bufs) => {
                let bda = bufs.bda;
                inner.buffers = Some(bufs);
                inner.session_epoch = BVH_TELEMETRY_SESSION_EPOCH.load(Ordering::Acquire);
                self.cached_bda.store(bda, Ordering::Release);
                self.has_buffers.store(true, Ordering::Release);
                Some(bda)
            }
            None => {
                inner.init_failed = true;
                None
            }
        }
    }

    /// Read back the cumulative `u32[20]` counter block via a staging copy and fence wait.
    ///
    /// Returns `None` if unallocated, destroyed, or any host operation fails (never fails a probe
    /// or `frame_inspect` capture).
    #[must_use]
    pub fn readback(&self) -> Option<BvhTelemetrySnapshot> {
        if !self.has_allocated_host_resources() {
            return None;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.destroyed || inner.readback_wait_failed {
            return None;
        }
        let bufs = inner.buffers.as_ref()?;
        let outcome = readback_buffers(&*self.host, bufs);
        if outcome.fence_wait_failed {
            inner.readback_wait_failed = true;
        }
        outcome.snapshot
    }

    /// Capture the final cumulative snapshot (when matching the current session epoch) and destroy
    /// host buffers after the owning device has quiesced via `wait_idle()`.
    pub fn destroy_after_quiesce(&self) {
        let (final_snap, epoch, to_destroy) = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed {
                return;
            }
            inner.destroyed = true;
            self.cached_bda.store(0, Ordering::Release);
            let outcome = if inner.readback_wait_failed {
                ReadbackOutcome {
                    snapshot: None,
                    fence_wait_failed: true,
                }
            } else {
                inner.buffers.as_ref().map_or(
                    ReadbackOutcome {
                        snapshot: None,
                        fence_wait_failed: false,
                    },
                    |bufs| readback_buffers(&*self.host, bufs),
                )
            };
            if outcome.fence_wait_failed {
                inner.readback_wait_failed = true;
            }
            let bufs = inner.buffers.take();
            self.has_buffers.store(false, Ordering::Release);
            if outcome.fence_wait_failed {
                // Fail closed: readback submission did not confirm completion; do not destroy
                // `counter_buf` or `staging_buf` while the GPU may still touch them.
                (None, inner.session_epoch, None)
            } else {
                (outcome.snapshot, inner.session_epoch, bufs)
            }
        };
        if let Some(snap) = final_snap {
            let mut global = global_bvh_telemetry()
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if global.epoch == epoch {
                global.retired = Some(match global.retired {
                    Some(cur) => cur.saturating_add(snap),
                    None => snap,
                });
            }
        }
        if let Some(bufs) = to_destroy {
            self.host.destroy_buffer(bufs.counter_buf);
            self.host.destroy_buffer(bufs.staging_buf);
        }
    }

    /// Mark host buffers leaked/unusable when device `wait_idle()` failed during teardown.
    pub fn fail_closed_on_quiesce_failure(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.destroyed = true;
        inner.buffers = None;
        self.cached_bda.store(0, Ordering::Release);
        self.has_buffers.store(false, Ordering::Release);
    }
}

impl Drop for BvhTelemetryBuffer {
    fn drop(&mut self) {
        if !self.has_allocated_host_resources() {
            return;
        }
        if self.host.wait_idle().is_ok() {
            self.destroy_after_quiesce();
        } else {
            self.fail_closed_on_quiesce_failure();
        }
    }
}

fn allocate_zeroed_buffers(host: &dyn HostGpu) -> Option<AllocatedBuffers> {
    let counter_desc = BufferDesc::new(
        BVH_TELEMETRY_BUFFER_BYTES,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            copy_dest: true,
            ..BufferUsage::default()
        },
    )
    .in_memory(MemoryClass::Device);
    let counter_buf = host.create_buffer(&counter_desc).ok()?;
    let bda = match host.buffer_address(counter_buf) {
        Ok(addr) if addr != 0 && addr < MAX_BDA_EXCLUSIVE => addr,
        _ => {
            host.destroy_buffer(counter_buf);
            return None;
        }
    };

    let staging_desc = BufferDesc::new(
        BVH_TELEMETRY_BUFFER_BYTES,
        BufferUsage {
            copy_dest: true,
            ..BufferUsage::default()
        },
    )
    .in_memory(MemoryClass::Readback);
    let staging_buf = match host.create_buffer(&staging_desc) {
        Ok(id) => id,
        Err(_) => {
            host.destroy_buffer(counter_buf);
            return None;
        }
    };

    // Zero-initialize via an Upload staging copy + fence wait so both `VkHost` and `MockHost`
    // start from `[0u32; 20]` regardless of `transfer_clears_and_resolve`.
    let zero_desc = BufferDesc::new(
        BVH_TELEMETRY_BUFFER_BYTES,
        BufferUsage {
            copy_source: true,
            ..BufferUsage::default()
        },
    )
    .in_memory(MemoryClass::Upload);
    let zero_buf = match host.create_buffer(&zero_desc) {
        Ok(id) => id,
        Err(_) => {
            host.destroy_buffer(staging_buf);
            host.destroy_buffer(counter_buf);
            return None;
        }
    };
    let zero_written = host
        .map_buffer(zero_buf, 0, BVH_TELEMETRY_BUFFER_BYTES)
        .and_then(|mut mapped| {
            let zeros = [0u8; BVH_TELEMETRY_BUFFER_BYTES as usize];
            let r = mapped.write(0, &zeros);
            host.unmap_buffer(mapped);
            r
        })
        .is_ok();

    let mut submitted_ok = false;
    let mut wait_ok = false;
    let init_ok = zero_written && {
        match (
            host.create_command_list(CommandListKind::Compute),
            host.create_fence(0),
        ) {
            (Ok(cmd), Ok(fence)) => {
                let copy = BufferCopy {
                    src: BufferRange::new(zero_buf, 0, BVH_TELEMETRY_BUFFER_BYTES),
                    dst_buffer: counter_buf,
                    dst_offset: 0,
                };
                let recorded = host.begin_command_list(cmd).is_ok()
                    && host.copy_buffer(cmd, &copy).is_ok()
                    && if host.features().global_barriers {
                        let barrier = [GlobalBarrier::new(
                            SyncStages::COPY,
                            MemoryAccess::COPY_WRITE,
                            SyncStages::COMPUTE_SHADING,
                            MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
                        )];
                        host.global_barriers(cmd, &barrier).is_ok()
                    } else {
                        let barrier = [Barrier::buffer(
                            counter_buf,
                            ResourceState::CopyDest,
                            ResourceState::UnorderedAccess,
                        )];
                        host.barriers(cmd, &barrier).is_ok()
                    }
                    && host.end_command_list(cmd).is_ok();
                if recorded {
                    let cmds = [cmd];
                    let submit = SubmitDesc::new(&cmds).signalling(fence, 1);
                    if host.submit(&submit).is_ok() {
                        submitted_ok = true;
                        wait_ok = host.wait_fence(fence, 1, None).is_ok();
                    }
                }
                if submitted_ok && !wait_ok {
                    // Fail closed: copy may still be in flight; do not destroy cmd or fence.
                    false
                } else {
                    host.destroy_command_list(cmd);
                    host.destroy_fence(fence);
                    submitted_ok && wait_ok
                }
            }
            (cmd_res, fence_res) => {
                if let Ok(cmd) = cmd_res {
                    host.destroy_command_list(cmd);
                }
                if let Ok(fence) = fence_res {
                    host.destroy_fence(fence);
                }
                false
            }
        }
    };
    if submitted_ok && !wait_ok {
        // Fail closed: do NOT destroy zero_buf, staging_buf, or counter_buf while the
        // submitted init copy may still be in flight on the GPU.
        return None;
    }
    host.destroy_buffer(zero_buf);

    if !init_ok {
        host.destroy_buffer(staging_buf);
        host.destroy_buffer(counter_buf);
        return None;
    }

    Some(AllocatedBuffers {
        counter_buf,
        staging_buf,
        bda,
    })
}

fn readback_buffers(host: &dyn HostGpu, bufs: &AllocatedBuffers) -> ReadbackOutcome {
    let Ok(cmd) = host.create_command_list(CommandListKind::Compute) else {
        return ReadbackOutcome {
            snapshot: None,
            fence_wait_failed: false,
        };
    };
    let fence = match host.create_fence(0) {
        Ok(f) => f,
        Err(_) => {
            host.destroy_command_list(cmd);
            return ReadbackOutcome {
                snapshot: None,
                fence_wait_failed: false,
            };
        }
    };
    let copy = BufferCopy {
        src: BufferRange::new(bufs.counter_buf, 0, BVH_TELEMETRY_BUFFER_BYTES),
        dst_buffer: bufs.staging_buf,
        dst_offset: 0,
    };
    let recorded = host.begin_command_list(cmd).is_ok()
        && if host.features().global_barriers {
            let barrier = [GlobalBarrier::new(
                SyncStages::COMPUTE_SHADING,
                MemoryAccess::SHADER_WRITE,
                SyncStages::COPY,
                MemoryAccess::COPY_READ,
            )];
            host.global_barriers(cmd, &barrier).is_ok()
        } else {
            let barrier = [Barrier::buffer(
                bufs.counter_buf,
                ResourceState::UnorderedAccess,
                ResourceState::CopySource,
            )];
            host.barriers(cmd, &barrier).is_ok()
        }
        && host.copy_buffer(cmd, &copy).is_ok()
        && host.end_command_list(cmd).is_ok();
    let mut submitted_ok = false;
    let mut wait_ok = false;
    if recorded {
        let cmds = [cmd];
        let submit = SubmitDesc::new(&cmds).signalling(fence, 1);
        if host.submit(&submit).is_ok() {
            submitted_ok = true;
            wait_ok = host.wait_fence(fence, 1, None).is_ok();
        }
    }
    if submitted_ok && !wait_ok {
        // Fail closed: readback submission did not confirm completion; do not destroy cmd or fence.
        return ReadbackOutcome {
            snapshot: None,
            fence_wait_failed: true,
        };
    }
    host.destroy_command_list(cmd);
    host.destroy_fence(fence);
    if !submitted_ok {
        return ReadbackOutcome {
            snapshot: None,
            fence_wait_failed: false,
        };
    }
    let mut raw = [0u8; BVH_TELEMETRY_BUFFER_BYTES as usize];
    let read_ok = host
        .map_buffer(bufs.staging_buf, 0, BVH_TELEMETRY_BUFFER_BYTES)
        .and_then(|mut mapped| {
            let r = mapped.read(0, &mut raw);
            host.unmap_buffer(mapped);
            r
        })
        .is_ok();
    ReadbackOutcome {
        snapshot: read_ok.then(|| BvhTelemetrySnapshot::from_le_bytes(&raw)),
        fence_wait_failed: false,
    }
}
