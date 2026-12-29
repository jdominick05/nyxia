//! Offline benchmark of the shadow arena's coherent CPU-write reconcile. No GPU; not run in CI.
//!
//! `cargo test --release -p nyxia-app -- --ignored --nocapture --test-threads=1 shadow_reconcile`
//!
//! It drives the real reconcile with the real kernel query and pinner over committed, touched
//! guest memory. `NYXIA_BENCH_MAX_MB` caps the largest tracked size.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use gantry_host_api::command::CommandListKind;
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{BufferDesc, BufferUsage};
use gantry_host_api::{BufferId, HostGpu};
use nyxia_d3d12::cmdlist::{BufferAddressRegistry, PromoteMode, ShadowArenaOwner};
use nyxia_d3d12::resource::{DeferredBufferReaper, DeviceTimeline};
use nyxia_d3d12::{
    GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, VirtualAllocationQueryCallback,
};
use nyxia_hle::KernelContext;
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::{LooseDirVfs, TitleVfs};

use super::context::{kernel_guest_memory_pinner, kernel_virtual_allocation_query};

const MIB: u64 = 1024 * 1024;
const PAGE: u64 = 4096;
const MEM_COMMIT_RESERVE: u32 = 0x3000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READWRITE: u32 = 0x04;
/// Import pins held for a session in the last real run.
const IMPORT_PINS: usize = 400;
/// Other live guest allocations.
const OTHER_ALLOCATIONS: usize = 4000;

/// Half-open `[start, start + len)` ranges to promote in one slab.
struct Slab {
    size: u64,
    ranges: Vec<(u64, u64)>,
}

struct Shape {
    name: &'static str,
    slabs: Vec<Slab>,
}

impl Shape {
    fn tracked_pages(&self) -> u64 {
        self.slabs
            .iter()
            .flat_map(|s| &s.ranges)
            .map(|&(_, len)| len / PAGE)
            .sum()
    }

    fn ranges(&self) -> usize {
        self.slabs.iter().map(|s| s.ranges.len()).sum()
    }

    fn bytes(&self) -> u64 {
        self.slabs.iter().map(|s| s.size).sum()
    }
}

/// `tracked` bytes in ranges of `range` bytes, each followed by a one-page gap, over as few slabs
/// as the per-slab range cap and the mock's 1 GiB buffer limit allow.
fn shape(name: &'static str, tracked: u64, range: u64) -> Shape {
    let stride = range + PAGE;
    let per_slab = ((1024 * MIB) / stride).clamp(1, 4096);
    let mut left = tracked / range;
    let mut slabs = Vec::new();
    while left > 0 {
        let n = left.min(per_slab);
        left -= n;
        slabs.push(Slab {
            size: n * stride,
            ranges: (0..n).map(|i| (i * stride, range)).collect(),
        });
    }
    Shape { name, slabs }
}

fn new_kernel(dir: &std::path::Path) -> Arc<KernelContext> {
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(dir).expect("vfs"));
    KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()))
}

/// Commit and touch one region per slab.
fn guest_memory(kernel: &KernelContext, shape: &Shape) -> Vec<usize> {
    shape
        .slabs
        .iter()
        .map(|slab| {
            let base =
                kernel.virtual_alloc(0, slab.size as usize, MEM_COMMIT_RESERVE, PAGE_READWRITE);
            assert_ne!(base, 0, "guest allocation of {} bytes", slab.size);
            // SAFETY: just committed read/write and owned by this benchmark.
            let words = unsafe {
                std::slice::from_raw_parts_mut(base as *mut u64, (slab.size / 8) as usize)
            };
            for (i, word) in words.iter_mut().enumerate() {
                *word = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
            base
        })
        .collect()
}

struct NoPin;
impl GuestMemoryPin for NoPin {}

struct NoPinner;
impl GuestMemoryPinner for NoPinner {
    fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        Some(Box::new(NoPin))
    }
}

/// A query that answers without looking anything up.
fn constant_query() -> VirtualAllocationQueryCallback {
    Arc::new(|_| {
        Some(GuestVirtualAllocation {
            allocation_base: 0,
            allocation_size: usize::MAX / 2,
            region_base: 0,
            region_size: usize::MAX / 2,
            committed: true,
            protection: PAGE_READWRITE,
            is_physical: false,
        })
    })
}

fn arena(
    shape: &Shape,
    guest: &[usize],
    query: VirtualAllocationQueryCallback,
    pinner: Arc<dyn GuestMemoryPinner>,
) -> Arc<ShadowArenaOwner> {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    arena_on(&host, shape, guest, query, pinner)
}

fn arena_on(
    host: &Arc<dyn HostGpu>,
    shape: &Shape,
    guest: &[usize],
    query: VirtualAllocationQueryCallback,
    pinner: Arc<dyn GuestMemoryPinner>,
) -> Arc<ShadowArenaOwner> {
    let addrs = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::new(
        DeviceTimeline::new(),
    )));
    let arena = Arc::new(
        ShadowArenaOwner::new(Arc::clone(host), Arc::clone(&addrs), reaper)
            .with_guest_memory_hooks(Some(query), Some(pinner)),
    );
    let list = host
        .create_command_list(CommandListKind::Compute)
        .expect("command list");
    for (slab, &base) in shape.slabs.iter().zip(guest) {
        let id: BufferId = host
            .create_buffer(&BufferDesc::new(
                slab.size,
                BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            ))
            .expect("slab buffer");
        addrs.insert_uma_slab(base as u64, slab.size, id);
        arena.ensure_shadow(id).expect("shadow");
        for &(start, len) in &slab.ranges {
            arena
                .promote_range_to_shadow(
                    &**host,
                    list,
                    CommandListKind::Compute,
                    id,
                    start,
                    len,
                    PromoteMode::FullOverwrite,
                )
                .expect("promote");
        }
    }
    arena
}

/// Median milliseconds of `runs` passes over unchanged memory, after one warm-up.
fn median_ms(arena: &ShadowArenaOwner, runs: usize) -> f64 {
    arena.reconcile_coherent_cpu_writes_force();
    let mut times: Vec<f64> = (0..runs)
        .map(|_| {
            let start = Instant::now();
            assert_eq!(arena.reconcile_coherent_cpu_writes_force(), 0);
            start.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// Slowest of `walkers` passes started together.
fn concurrent_ms(arena: &Arc<ShadowArenaOwner>, walkers: usize) -> f64 {
    let barrier = Barrier::new(walkers);
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..walkers)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    let start = Instant::now();
                    arena.reconcile_coherent_cpu_writes_force();
                    start.elapsed().as_secs_f64() * 1000.0
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|t| t.join().expect("walker"))
            .fold(0.0, f64::max)
    })
}

/// One pass while `guests` threads query and pin the same guest memory in a loop.
fn busy_guest_ms(
    arena: &Arc<ShadowArenaOwner>,
    kernel: &Arc<KernelContext>,
    addr: usize,
    guests: usize,
) -> f64 {
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        for _ in 0..guests {
            scope.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    std::hint::black_box(kernel.query_virtual_allocation(addr));
                    std::hint::black_box(kernel.pin_virtual_range(addr, 64));
                }
            });
        }
        let ms = median_ms(arena, 3);
        stop.store(true, Ordering::Relaxed);
        ms
    })
}

fn free_ram_mb() -> u64 {
    let s = crate::perf_hud::query_memory_snapshot();
    s.system_ram_total_bytes
        .zip(s.system_ram_used_bytes)
        .map_or(0, |(total, used)| total.saturating_sub(used) / MIB)
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn shadow_reconcile_cost() {
    let dir = std::env::temp_dir().join(format!("nyxia-shadow-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let max_mb: u64 = std::env::var("NYXIA_BENCH_MAX_MB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let shapes = [
        ("large", 64, 16 * MIB),
        ("scattered", 64, 64 * 1024),
        ("large", 256, 256 * MIB),
        ("scattered", 256, 64 * 1024),
        ("large", 1024, 256 * MIB),
        ("scattered", 1024, 64 * 1024),
        ("large", 2048, 256 * MIB),
        ("scattered", 2048, 64 * 1024),
        ("whole", 1024, 1024 * MIB - PAGE),
        ("whole", 2048, 1024 * MIB - PAGE),
    ];
    println!("free_ram_mb={}", free_ram_mb());
    for (name, mb, range) in shapes {
        if mb > max_mb || free_ram_mb() < mb + 6144 {
            println!("shape={name} tracked_mb={mb} skipped");
            continue;
        }
        let shape = shape(name, mb * MIB, range);
        let kernel = new_kernel(&dir);
        let others: Vec<usize> = (0..OTHER_ALLOCATIONS)
            .map(|_| kernel.virtual_alloc(0, 65_536, MEM_COMMIT_RESERVE, PAGE_READWRITE))
            .collect();
        let _imports: Vec<_> = others
            .iter()
            .take(IMPORT_PINS)
            .map(|&a| kernel.pin_virtual_range_for_import(a, 65_536).expect("pin"))
            .collect();
        let guest = guest_memory(&kernel, &shape);
        let runs = if mb >= 1024 { 3 } else { 7 };

        let real_query = kernel_virtual_allocation_query(&kernel);
        let real_pinner = kernel_guest_memory_pinner(&kernel);
        let real = arena(
            &shape,
            &guest,
            Arc::clone(&real_query),
            Arc::clone(&real_pinner),
        );
        let total = median_ms(&real, runs);
        let four_walkers = concurrent_ms(&real, 4);
        let busy = busy_guest_ms(&real, &kernel, others[IMPORT_PINS], 4);
        drop(real);
        let free_query = median_ms(&arena(&shape, &guest, constant_query(), real_pinner), runs);
        let free_pin = median_ms(&arena(&shape, &guest, real_query, Arc::new(NoPinner)), runs);
        let bare = median_ms(
            &arena(&shape, &guest, constant_query(), Arc::new(NoPinner)),
            runs,
        );

        let pages = shape.tracked_pages();
        let ns_page = |ms: f64| ms * 1e6 / pages as f64;
        println!(
            "shape={name} tracked_mb={mb} slabs={} ranges={} tracked_pages={pages} \
             slab_mb={} pass_ms={total:.1} ns_per_page={:.0} | queries_ms={:.1} pins_ms={:.1} \
             hash_and_rest_ms={bare:.1} | four_walkers_ms={four_walkers:.1} busy_guest_ms={busy:.1}",
            shape.slabs.len(),
            shape.ranges(),
            shape.bytes() / MIB,
            ns_page(total),
            (total - free_query).max(0.0),
            (total - free_pin).max(0.0),
        );
        for base in guest
            .into_iter()
            .chain(others.into_iter().skip(IMPORT_PINS))
        {
            let _ = kernel.virtual_free(base, 0, MEM_RELEASE);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// One frame as the ray tracing run had it: walks asked for again and again, by several threads
/// at once, over a slab split into ranges that are each read whole. `every_caller` is what
/// happens when each thread that asks walks for itself, `shared` the walk the threads now share.
#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn shadow_reconcile_frame_cost() {
    const ASKS: usize = 126;
    const THREADS: usize = 4;
    let dir = std::env::temp_dir().join(format!("nyxia-shadow-frame-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let kernel = new_kernel(&dir);
    let shape = shape("split", 512 * MIB, 128 * MIB);
    let guest = guest_memory(&kernel, &shape);
    let arena = arena(
        &shape,
        &guest,
        kernel_virtual_allocation_query(&kernel),
        kernel_guest_memory_pinner(&kernel),
    );
    arena.reconcile_coherent_cpu_writes_force();
    for (name, every_caller) in [("every_caller", true), ("shared", false)] {
        let barrier = Barrier::new(THREADS);
        let start = Instant::now();
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                let (arena, barrier) = (&arena, &barrier);
                scope.spawn(move || {
                    for _ in 0..ASKS {
                        barrier.wait();
                        if thread == 0 {
                            arena.advance_reconcile_epoch();
                        }
                        barrier.wait();
                        if every_caller {
                            arena.reconcile_coherent_cpu_writes_force();
                        } else {
                            arena.reconcile_coherent_cpu_writes();
                        }
                    }
                });
            }
        });
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        println!(
            "frame={name} asks={ASKS} threads={THREADS} ranges={} tracked_mb={} frame_ms={ms:.0} \
             ms_per_ask={:.1}",
            shape.ranges(),
            shape.tracked_pages() * PAGE / MIB,
            ms / ASKS as f64
        );
    }
    drop(arena);
    for base in guest {
        let _ = kernel.virtual_free(base, 0, MEM_RELEASE);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// One walk and its flush when the CPU wrote nothing, 1, 100 and 10,000 pages since the last: the
/// host's part of the cost. The mock host copies and waits for nothing on a GPU.
#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn shadow_written_pages_cost() {
    let dir = std::env::temp_dir().join(format!("nyxia-shadow-written-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let kernel = new_kernel(&dir);
    let shape = shape("split", 512 * MIB, 128 * MIB);
    let guest = guest_memory(&kernel, &shape);
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let arena = arena_on(
        &host,
        &shape,
        &guest,
        kernel_virtual_allocation_query(&kernel),
        kernel_guest_memory_pinner(&kernel),
    );
    let flush = || {
        arena
            .flush_pending_pre_submit_copies(&*host, |list, _| {
                host.destroy_command_list(list);
                Ok(())
            })
            .expect("flush")
    };
    flush();
    // Every tracked page, as (slab, offset).
    let pages: Vec<(usize, u64)> = shape
        .slabs
        .iter()
        .enumerate()
        .flat_map(|(slab, s)| {
            s.ranges.iter().flat_map(move |&(start, len)| {
                (0..len / PAGE).map(move |page| (slab, start + page * PAGE))
            })
        })
        .collect();
    let mut value = 0u8;
    for written in [0usize, 1, 100, 10_000] {
        let mut runs: Vec<(f64, f64)> = (0..7)
            .map(|_| {
                value = value.wrapping_add(1);
                for n in 0..written {
                    let (slab, offset) = pages[n * pages.len() / written];
                    // SAFETY: inside the committed slab.
                    unsafe {
                        (guest[slab] as *mut u8)
                            .add(offset as usize)
                            .write_volatile(value)
                    }
                }
                let start = Instant::now();
                let found = arena.reconcile_coherent_cpu_writes_force();
                let walk_ms = start.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(found, written as u64);
                let start = Instant::now();
                flush();
                (walk_ms, start.elapsed().as_secs_f64() * 1000.0)
            })
            .collect();
        runs.sort_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)));
        let (walk_ms, flush_ms) = runs[runs.len() / 2];
        println!(
            "written_pages={written} tracked_mb={} walk_ms={walk_ms:.2} flush_ms={flush_ms:.2}",
            shape.tracked_pages() * PAGE / MIB
        );
    }
    drop(arena);
    for base in guest {
        let _ = kernel.virtual_free(base, 0, MEM_RELEASE);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A range of any size is watched whole, the part past 256 MiB in slices; a range this large used
/// to lose what lay there.
#[test]
#[ignore = "benchmark companion: allocates 1 GiB"]
fn shadow_reconcile_tracks_every_page_of_a_large_range() {
    let dir = std::env::temp_dir().join(format!("nyxia-shadow-cap-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let kernel = new_kernel(&dir);
    let shape = Shape {
        name: "one_range",
        slabs: vec![Slab {
            size: 1024 * MIB,
            ranges: vec![(0, 1024 * MIB)],
        }],
    };
    let guest = guest_memory(&kernel, &shape);
    let arena = arena(
        &shape,
        &guest,
        kernel_virtual_allocation_query(&kernel),
        kernel_guest_memory_pinner(&kernel),
    );
    let write = |offset: u64| {
        // SAFETY: inside the committed slab.
        unsafe {
            (guest[0] as *mut u8)
                .add(offset as usize)
                .write_volatile(0xA5)
        }
    };
    write(512 * MIB);
    // The 768 MiB past the near part are 96 blocks of 8 MiB, one read a walk; the write is in the
    // 33rd.
    let mut far = 0;
    let mut walks = 0;
    while far == 0 && walks < 96 {
        far = arena.reconcile_coherent_cpu_writes_force();
        walks += 1;
    }
    write(128 * MIB);
    let near = arena.reconcile_coherent_cpu_writes_force();
    println!(
        "shape={} invalidated_at_512mb={far} after_walks={walks} invalidated_at_128mb={near} pass_ms={:.1}",
        shape.name,
        median_ms(&arena, 3)
    );
    assert_eq!((far, near), (1, 1));
    let _ = std::fs::remove_dir_all(&dir);
}
