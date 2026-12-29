//! The processor the guest is told about. Every Win32 call that reports processors,
//! affinity or the current processor answers from here.
//!
//! The console has 8 cores with simultaneous multithreading, so 16 logical processors in
//! one group (Microsoft Learn, "Xbox Retail and Development Kit Hardware
//! Specifications"). The public documentation does not say how many of them a title may
//! use, so all are reported. Caches are the public Zen 2 ones: 32 KB instruction, 32 KB
//! data and 512 KB second level per core, 64-byte lines, and 4 MB of last level cache
//! per four cores (Microsoft's Hot Chips 32 presentation of the console, as reported).
//!
//! The answers describe the guest only. No host affinity is set: a guest mask or ideal
//! processor is remembered and returned, and the host scheduler places the thread.
//!
//! `NYXIA_GUEST_CPU=previous` gives the answers of earlier builds, for one comparison
//! run.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

use crate::kernel::KernelContext;

/// Physical cores the guest sees.
pub const CORES: u32 = 8;
/// Logical processors the guest sees.
pub const LOGICAL_PROCESSORS: u32 = 16;
/// Mask of all guest logical processors.
pub(crate) const SYSTEM_MASK: usize = (1 << LOGICAL_PROCESSORS) - 1;

/// `LOGICAL_PROCESSOR_RELATIONSHIP` values.
pub(crate) const RELATION_CORE: u32 = 0;
pub(crate) const RELATION_NUMA_NODE: u32 = 1;
pub(crate) const RELATION_CACHE: u32 = 2;
pub(crate) const RELATION_PACKAGE: u32 = 3;
pub(crate) const RELATION_GROUP: u32 = 4;
pub(crate) const RELATION_DIE: u32 = 5;
pub(crate) const RELATION_NUMA_NODE_EX: u32 = 6;
pub(crate) const RELATION_ALL: u32 = 0xFFFF;

/// Bytes of one `SYSTEM_LOGICAL_PROCESSOR_INFORMATION`.
const INFO_BYTES: usize = 32;
/// `LTP_PC_SMT`: the core has more than one logical processor.
const CORE_IS_SMT: u8 = 1;

struct Cache {
    level: u8,
    ways: u8,
    bytes: u32,
    /// `PROCESSOR_CACHE_TYPE`: 0 unified, 1 instruction, 2 data.
    kind: u32,
    cores_sharing: u32,
}

const CACHE_LINE_BYTES: u16 = 64;
const CACHES: [Cache; 4] = [
    Cache {
        level: 1,
        ways: 8,
        bytes: 32 * 1024,
        kind: 2,
        cores_sharing: 1,
    },
    Cache {
        level: 1,
        ways: 8,
        bytes: 32 * 1024,
        kind: 1,
        cores_sharing: 1,
    },
    Cache {
        level: 2,
        ways: 8,
        bytes: 512 * 1024,
        kind: 0,
        cores_sharing: 1,
    },
    Cache {
        level: 3,
        ways: 16,
        bytes: 4 * 1024 * 1024,
        kind: 0,
        cores_sharing: 4,
    },
];

/// Whether the answers of earlier builds were asked for.
pub(crate) fn previous_answers() -> bool {
    static PREVIOUS: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("NYXIA_GUEST_CPU").is_some_and(|v| v == "previous"));
    *PREVIOUS
}

/// Mask of the logical processors of `count` cores starting at `first`.
fn cores_mask(first: u32, count: u32) -> usize {
    ((1usize << (count * 2)) - 1) << (first * 2)
}

/// One `SYSTEM_LOGICAL_PROCESSOR_INFORMATION`.
fn info(mask: usize, relationship: u32, union: [u8; 16]) -> [u8; INFO_BYTES] {
    let mut record = [0u8; INFO_BYTES];
    record[0..8].copy_from_slice(&(mask as u64).to_le_bytes());
    record[8..12].copy_from_slice(&relationship.to_le_bytes());
    record[16..32].copy_from_slice(&union);
    record
}

/// The answer of `GetLogicalProcessorInformation`.
pub(crate) fn processor_information(previous: bool) -> Vec<u8> {
    let mut core = [0u8; 16];
    core[0] = CORE_IS_SMT;
    if previous {
        return info(0xFF, RELATION_CORE, core).to_vec();
    }
    let mut out = Vec::new();
    for n in 0..CORES {
        out.extend(info(cores_mask(n, 1), RELATION_CORE, core));
    }
    for cache in &CACHES {
        for first in (0..CORES).step_by(cache.cores_sharing as usize) {
            // CACHE_DESCRIPTOR: level, associativity, line size, size, type.
            let mut union = [0u8; 16];
            union[0] = cache.level;
            union[1] = cache.ways;
            union[2..4].copy_from_slice(&CACHE_LINE_BYTES.to_le_bytes());
            union[4..8].copy_from_slice(&cache.bytes.to_le_bytes());
            union[8..12].copy_from_slice(&cache.kind.to_le_bytes());
            out.extend(info(
                cores_mask(first, cache.cores_sharing),
                RELATION_CACHE,
                union,
            ));
        }
    }
    out.extend(info(SYSTEM_MASK, RELATION_NUMA_NODE, [0; 16]));
    out.extend(info(SYSTEM_MASK, RELATION_PACKAGE, [0; 16]));
    out
}

/// Append one `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of `size` bytes and return its
/// body, which starts after `Relationship` and `Size`.
fn record_ex(out: &mut Vec<u8>, relationship: u32, size: usize) -> &mut [u8] {
    let start = out.len();
    out.resize(start + size, 0);
    out[start..start + 4].copy_from_slice(&relationship.to_le_bytes());
    out[start + 4..start + 8].copy_from_slice(&(size as u32).to_le_bytes());
    &mut out[start + 8..]
}

/// `GroupCount` at `at`, followed by the `GROUP_AFFINITY` of group 0.
fn group_mask(body: &mut [u8], at: usize, mask: usize) {
    body[at..at + 2].copy_from_slice(&1u16.to_le_bytes());
    body[at + 2..at + 10].copy_from_slice(&(mask as u64).to_le_bytes());
}

/// The answer of `GetLogicalProcessorInformationEx` for one relationship. Empty when
/// there is no record of that kind.
pub(crate) fn processor_information_ex(relationship: u32, previous: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let wanted = |kind: u32| relationship == kind || relationship == RELATION_ALL;
    if previous {
        if wanted(RELATION_CORE) {
            let body = record_ex(&mut out, RELATION_CORE, 48);
            body[0] = CORE_IS_SMT;
            group_mask(body, 22, 1);
        }
        return out;
    }
    if wanted(RELATION_CORE) {
        for n in 0..CORES {
            // PROCESSOR_RELATIONSHIP: Flags, EfficiencyClass, Reserved[20], GroupCount.
            let body = record_ex(&mut out, RELATION_CORE, 48);
            body[0] = CORE_IS_SMT;
            group_mask(body, 22, cores_mask(n, 1));
        }
    }
    if relationship == RELATION_DIE || relationship == RELATION_ALL {
        group_mask(record_ex(&mut out, RELATION_DIE, 48), 22, SYSTEM_MASK);
    }
    if wanted(RELATION_PACKAGE) {
        group_mask(record_ex(&mut out, RELATION_PACKAGE, 48), 22, SYSTEM_MASK);
    }
    if wanted(RELATION_CACHE) {
        for cache in &CACHES {
            for first in (0..CORES).step_by(cache.cores_sharing as usize) {
                // CACHE_RELATIONSHIP: Level, Associativity, LineSize, CacheSize, Type,
                // Reserved[18], GroupCount.
                let body = record_ex(&mut out, RELATION_CACHE, 56);
                body[0] = cache.level;
                body[1] = cache.ways;
                body[2..4].copy_from_slice(&CACHE_LINE_BYTES.to_le_bytes());
                body[4..8].copy_from_slice(&cache.bytes.to_le_bytes());
                body[8..12].copy_from_slice(&cache.kind.to_le_bytes());
                group_mask(body, 30, cores_mask(first, cache.cores_sharing));
            }
        }
    }
    if wanted(RELATION_NUMA_NODE) || relationship == RELATION_NUMA_NODE_EX {
        // NUMA_NODE_RELATIONSHIP: NodeNumber, Reserved[18], GroupCount.
        group_mask(record_ex(&mut out, RELATION_NUMA_NODE, 48), 22, SYSTEM_MASK);
    }
    if wanted(RELATION_GROUP) {
        // GROUP_RELATIONSHIP: two group counts, Reserved[20], then one
        // PROCESSOR_GROUP_INFO: two processor counts, Reserved[38], mask.
        let body = record_ex(&mut out, RELATION_GROUP, 80);
        body[0..2].copy_from_slice(&1u16.to_le_bytes());
        body[2..4].copy_from_slice(&1u16.to_le_bytes());
        body[24] = LOGICAL_PROCESSORS as u8;
        body[25] = LOGICAL_PROCESSORS as u8;
        body[64..72].copy_from_slice(&(SYSTEM_MASK as u64).to_le_bytes());
    }
    out
}

/// What a thread asked for. Nothing here reaches the host scheduler.
#[derive(Clone, Copy, Default)]
struct ThreadCpu {
    mask: Option<usize>,
    ideal: u8,
}

/// The masks and ideal processors of one guest session. Its `KernelContext` owns it, so
/// that the next title in the same window starts with the whole processor again.
pub(crate) struct Affinity {
    process_mask: AtomicUsize,
    threads: Mutex<HashMap<u64, ThreadCpu>>,
}

impl Default for Affinity {
    fn default() -> Self {
        Self {
            process_mask: AtomicUsize::new(SYSTEM_MASK),
            threads: Mutex::new(HashMap::new()),
        }
    }
}

impl Affinity {
    fn process_mask(&self) -> usize {
        self.process_mask.load(Ordering::Relaxed)
    }

    fn threads(&self) -> std::sync::MutexGuard<'_, HashMap<u64, ThreadCpu>> {
        self.threads.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Calls made outside a guest session share this one.
static DETACHED: LazyLock<Affinity> = LazyLock::new(Affinity::default);

fn session<T>(f: impl FnOnce(&Affinity) -> T) -> T {
    match KernelContext::current() {
        Some(ctx) => f(&ctx.guest_affinity),
        None => f(&DETACHED),
    }
}

/// The affinity mask of the guest process.
pub(crate) fn process_mask() -> usize {
    session(Affinity::process_mask)
}

/// Whether `mask` names at least one processor and none outside `within`.
pub(crate) fn mask_is_valid(mask: usize, within: usize) -> bool {
    mask != 0 && mask & !within == 0
}

pub(crate) fn set_process_mask(mask: usize) {
    session(|a| a.process_mask.store(mask, Ordering::Relaxed));
}

pub(crate) fn thread_mask(thread: u64) -> usize {
    session(|a| {
        let own = a.threads().get(&thread).and_then(|t| t.mask);
        own.unwrap_or_else(|| a.process_mask())
    })
}

/// Remember the mask of a thread and return the one it had.
pub(crate) fn set_thread_mask(thread: u64, mask: usize) -> usize {
    AFFINITY_SETS.fetch_add(1, Ordering::Relaxed);
    session(|a| {
        let had = a.threads().entry(thread).or_default().mask.replace(mask);
        had.unwrap_or_else(|| a.process_mask())
    })
}

pub(crate) fn ideal_processor(thread: u64) -> u8 {
    session(|a| a.threads().get(&thread).map_or(0, |t| t.ideal))
}

/// Remember the ideal processor of a thread and return the one it had.
pub(crate) fn set_ideal_processor(thread: u64, processor: u8) -> u8 {
    IDEAL_SETS.fetch_add(1, Ordering::Relaxed);
    session(|a| std::mem::replace(&mut a.threads().entry(thread).or_default().ideal, processor))
}

/// The processor a thread is told it runs on: its ideal one if its mask has it, else
/// one of its mask chosen by thread id, so that threads spread over the mask.
pub(crate) fn current_processor(thread: u64) -> u8 {
    let mask = thread_mask(thread);
    let ideal = ideal_processor(thread);
    if mask & (1 << ideal) != 0 {
        return ideal;
    }
    let pick = thread % u64::from(mask.count_ones().max(1));
    let mut rest = mask;
    for _ in 0..pick {
        rest &= rest - 1;
    }
    rest.trailing_zeros() as u8
}

/// Drop what a finished thread asked for, since the host reuses thread ids.
pub(crate) fn thread_exited(thread: u64) {
    session(|a| {
        a.threads().remove(&thread);
    });
}

static THREADS_CREATED: AtomicU64 = AtomicU64::new(0);
static LAYOUT_QUERIES: AtomicU64 = AtomicU64::new(0);
static AFFINITY_SETS: AtomicU64 = AtomicU64::new(0);
static IDEAL_SETS: AtomicU64 = AtomicU64::new(0);

/// Counters for the run summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestCpuReport {
    /// The answers of earlier builds were given.
    pub previous_answers: bool,
    /// Guest threads created, without the main thread.
    pub threads_created: u64,
    /// Calls that asked for the processor layout or count.
    pub layout_queries: u64,
    /// Affinity masks a thread asked for.
    pub affinity_sets: u64,
    /// Ideal processors a thread asked for.
    pub ideal_processor_sets: u64,
}

/// The counters since the process started.
pub fn report() -> GuestCpuReport {
    GuestCpuReport {
        previous_answers: previous_answers(),
        threads_created: THREADS_CREATED.load(Ordering::Relaxed),
        layout_queries: LAYOUT_QUERIES.load(Ordering::Relaxed),
        affinity_sets: AFFINITY_SETS.load(Ordering::Relaxed),
        ideal_processor_sets: IDEAL_SETS.load(Ordering::Relaxed),
    }
}

fn log_report() {
    let r = report();
    let answers = if r.previous_answers {
        "previous"
    } else {
        "console"
    };
    eprintln!(
        "[nyxia-cpu] answers={answers} threads_created={} layout_queries={} affinity_sets={} ideal_sets={}",
        r.threads_created, r.layout_queries, r.affinity_sets, r.ideal_processor_sets
    );
}

/// Count a layout query. The first ones are logged, then every power of two, so that a
/// run that is stopped still shows the counts.
pub(crate) fn note_layout_query() {
    let n = LAYOUT_QUERIES.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        log_report();
    }
}

/// Count a guest thread.
pub(crate) fn note_thread_created() {
    let n = THREADS_CREATED.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() || n.is_multiple_of(32) {
        log_report();
    }
}
