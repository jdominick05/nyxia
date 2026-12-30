//! What the lookups behind one root view cost while several threads record, with as many imported
//! windows and placed buffers as a title can have. The mock host answers for a buffer's address
//! under a mutex, where the Vulkan host takes a shared lock: with several threads, the figures
//! that include that call are too high.
//!
//! Run with `cargo test --release -p nyxia-d3d12 --lib root_view_lookup_cost -- --ignored
//! --nocapture`.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::{Arc, Barrier, RwLock};
use std::time::{Duration, Instant};

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{BufferDesc, BufferUsage};

use super::BufferAddressRegistry;
use crate::exports::{BackingAlias, BackingAliasResolver};

const WINDOWS: u64 = 700;
const LARGE_WINDOWS: u64 = 500;
const EXTENTS: u64 = 10_000;
const LARGE_EXTENTS: u64 = 100;
const CALLS: usize = 20_000;
const THREADS: usize = 8;
const MIB: u64 = 1 << 20;
const FIRST: u64 = 0x2_0000_0000;

/// A small generator: the layout is the same in every run.
struct Random(u64);

impl Random {
    fn below(&mut self, limit: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % limit
    }
}

/// The alias table as the kernel keeps it: a shared lock and an ordered map of runs.
fn resolver() -> BackingAliasResolver {
    let runs: BTreeMap<u64, (u64, u64)> = (0..1_000)
        .map(|i| (0x40_0000_0000 + i * MIB, (64 << 10, 0x1000)))
        .collect();
    let runs = Arc::new(RwLock::new(runs));
    Arc::new(move |va, _| {
        let runs = runs.read().unwrap_or_else(|p| p.into_inner());
        match runs.range(..=va).next_back() {
            Some((&start, &(len, backing))) if va - start < len => {
                BackingAlias::ContiguousBacking {
                    backing_va: backing + (va - start),
                }
            }
            _ => BackingAlias::NotAliased,
        }
    })
}

struct Layout {
    host: Arc<dyn HostGpu>,
    registry: BufferAddressRegistry,
    /// The addresses root views name.
    addresses: Vec<u64>,
}

/// `placed_span` bytes hold the placed buffers: the smaller it is, the more of them lie within
/// reach of any one address.
fn layout(placed_span: u64) -> Layout {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let registry = BufferAddressRegistry::with_backing_alias_resolver(Some(resolver()));
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let mut at = FIRST;
    let mut windows = Vec::new();
    for i in 0..WINDOWS {
        let size = if i < LARGE_WINDOWS {
            64 * MIB
        } else {
            (1 + random.below(16)) * MIB
        };
        let usage = BufferUsage {
            copy_source: true,
            ..BufferUsage::NONE
        };
        let buffer = host
            .create_buffer(&BufferDesc::new(256, usage))
            .expect("buffer");
        registry.insert_uma_slab(at, size, buffer);
        windows.push((at, size));
        at += size;
    }
    let mut placed = Vec::new();
    for i in 0..EXTENTS {
        let size = if i < LARGE_EXTENTS {
            17 * MIB + random.below(47) * MIB
        } else if i == LARGE_EXTENTS {
            16 * MIB
        } else {
            (1 + random.below(6)) * (64 << 10)
        };
        let base = FIRST + random.below(placed_span / (64 << 10)) * (64 << 10);
        registry.insert_placed_extent(base, size).expect("extent");
        placed.push((base, size));
    }
    // Four in five name a placed buffer, the rest memory that no placed buffer describes.
    let addresses = (0..CALLS)
        .map(|i| {
            if i % 5 == 4 {
                let (base, size) = windows[random.below(WINDOWS) as usize];
                base + random.below(size / 256) * 256
            } else {
                let (base, size) = placed[random.below(EXTENTS) as usize];
                base + random.below(size / 256) * 256
            }
        })
        .collect();
    Layout {
        host,
        registry,
        addresses,
    }
}

/// The median over five runs of the time until every thread has made its share of the calls.
fn timed(threads: usize, addresses: &[u64], call: &(dyn Fn(u64) + Sync)) -> Duration {
    let mut runs: Vec<Duration> = (0..5)
        .map(|_| {
            let start = Barrier::new(threads);
            std::thread::scope(|scope| {
                let spawned: Vec<_> = addresses
                    .chunks(addresses.len().div_ceil(threads))
                    .map(|chunk| {
                        let start = &start;
                        scope.spawn(move || {
                            start.wait();
                            let began = Instant::now();
                            for &address in chunk {
                                call(address);
                            }
                            began.elapsed()
                        })
                    })
                    .collect();
                spawned
                    .into_iter()
                    .map(|thread| thread.join().expect("thread"))
                    .max()
                    .expect("a thread")
            })
        })
        .collect();
    runs.sort_unstable();
    runs[2]
}

#[test]
#[ignore]
fn root_view_lookup_cost() {
    for (name, span) in [("dense", 2_048 * MIB), ("spread", 30_000 * MIB)] {
        let layout = layout(span);
        let (host, registry) = (&*layout.host, &layout.registry);
        println!("{name}: {CALLS} calls, one thread / {THREADS} threads");
        // The five shared locks a root view takes, with nothing read under them.
        let locks: [RwLock<u64>; 4] = Default::default();
        let taken = |_| {
            for lock in [0, 0, 1, 2, 3] {
                black_box(*locks[lock].read().unwrap_or_else(|p| p.into_inner()));
            }
        };
        let report = |part: &str, call: &(dyn Fn(u64) + Sync)| {
            println!(
                "  {part}: {:.2} ms / {:.2} ms",
                timed(1, &layout.addresses, call).as_secs_f64() * 1e3,
                timed(THREADS, &layout.addresses, call).as_secs_f64() * 1e3
            );
        };
        report("locks alone", &taken);
        report("placed extents", &|address| {
            black_box(registry.placed_remaining(address));
        });
        report("covering window", &|address| {
            black_box(
                registry.resolve_host_address_covering_with_rebar_provenance(host, address, 256),
            );
        });
        report("all of a root view", &|address| {
            let (_, longest) = registry.placed_remaining(address);
            black_box(
                registry.resolve_host_address_covering_with_rebar_provenance(
                    host,
                    address,
                    longest.map_or(256, |rest| rest.max(1)),
                ),
            );
        });
        // What a change of the large ranges costs, for the tree that is built anew.
        let buffer = host
            .create_buffer(&BufferDesc::new(
                256,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            ))
            .expect("buffer");
        let began = Instant::now();
        for i in 0..1_000 {
            registry.insert_uma_slab(FIRST + (i % 64) * MIB, 64 * MIB, buffer);
            registry.remove_by_id(buffer);
        }
        println!(
            "  a large window in and out: {:.2} us",
            began.elapsed().as_secs_f64() * 1e3
        );
    }
}
