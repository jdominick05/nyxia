//! The registry's searches against a walk over everything that was put in, on random layouts
//! with ranges over one another, addresses that are aliases, and entries taken out again.

use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{BufferDesc, BufferUsage};

use super::BufferAddressRegistry;
use crate::exports::{BackingAlias, BackingAliasResolver};
use gantry_host_api::BufferId;

const MIB: u64 = 1 << 20;
const PAGE: u64 = 64 << 10;
const SPACE: u64 = 2_048 * MIB;
const FIRST: u64 = 0x1_0000_0000;
/// Where addresses that stand for others begin.
const ALIASES: u64 = 0x9_0000_0000;
const HIGHEST: u64 = u64::MAX - MIB;

struct Random(u64);

impl Random {
    fn below(&mut self, limit: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % limit
    }

    fn base(&mut self) -> u64 {
        match self.below(50) {
            0 => HIGHEST,
            // A few bases that many ranges share.
            1..=5 => FIRST + self.below(4) * 256 * MIB,
            _ => FIRST + self.below(SPACE / PAGE) * PAGE,
        }
    }

    /// Sizes on both sides of the one from which a range counts as large.
    fn size(&mut self) -> u64 {
        match self.below(40) {
            0 => SPACE,
            1..=4 => 16 * MIB,
            5..=8 => 16 * MIB + 1,
            9..=16 => 16 * MIB + self.below(240 * MIB),
            _ => 1 + self.below(8 * MIB),
        }
    }
}

#[derive(Clone, Copy)]
struct Entry {
    seq: u64,
    base: u64,
    size: u64,
    id: BufferId,
    uma: bool,
    rebar: u64,
}

#[derive(Default)]
struct Walk {
    entries: Vec<Entry>,
    /// `(token, base, size)`.
    placed: Vec<(u64, u64, u64)>,
    seq: u64,
}

fn through_alias(address: u64) -> u64 {
    match address.checked_sub(ALIASES) {
        Some(at) if at < SPACE => FIRST + at,
        _ => address,
    }
}

impl Walk {
    fn over(&self, address: u64) -> impl Iterator<Item = &Entry> {
        self.entries
            .iter()
            .filter(move |e| address >= e.base && address < e.base.saturating_add(e.size))
    }

    fn resolve(&self, address: u64, min_span: u64) -> Option<(BufferId, u64, u64)> {
        let at = through_alias(address);
        self.over(at)
            .filter(|e| e.size - (at - e.base) >= min_span)
            .max_by_key(|e| e.seq)
            .map(|e| (e.id, at - e.base, e.size - (at - e.base)))
    }

    fn host_covering(
        &self,
        host: &dyn HostGpu,
        address: u64,
        min_span: u64,
    ) -> Option<(BufferId, u64, u64, bool, bool)> {
        let at = through_alias(address);
        let host_address = |e: &Entry| {
            let base = if e.rebar != 0 {
                e.rebar
            } else {
                host.buffer_address(e.id).ok().filter(|&b| b != 0)?
            };
            base.checked_add(at - e.base)
        };
        self.over(at)
            .filter(|e| e.size - (at - e.base) >= min_span)
            .filter_map(|e| Some((e, host_address(e)?)))
            .max_by_key(|(e, _)| e.seq)
            .map(|(e, found)| (e.id, found, e.size - (at - e.base), e.uma, e.rebar != 0))
    }

    /// `(token, bytes left)` of the placed extents over `address`, as it stands.
    fn placed_over(&self, address: u64) -> Vec<(u64, u64)> {
        self.placed
            .iter()
            .filter(|&&(_, base, size)| address >= base && address - base < size)
            .map(|&(token, base, size)| (token, size - (address - base)))
            .collect()
    }

    fn placed_remaining(&self, address: u64) -> (Option<(u64, bool)>, Option<u64>) {
        if address == 0 {
            return (None, None);
        }
        let mut found = self.placed_over(address);
        let aliased = found.is_empty() && through_alias(address) != address;
        if aliased {
            found = self.placed_over(through_alias(address));
        }
        let newest = found.iter().max_by_key(|f| f.0).map(|f| (f.1, aliased));
        (newest, found.iter().map(|f| f.1).max())
    }
}

#[test]
fn searches_answer_as_a_walk_over_everything_does() {
    for seed in 1..=8u64 {
        compare(Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    }
}

fn compare(mut random: Random) {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let resolver: BackingAliasResolver = Arc::new(|va, _| match through_alias(va) {
        backing_va if backing_va != va => BackingAlias::ContiguousBacking { backing_va },
        _ => BackingAlias::NotAliased,
    });
    let registry = BufferAddressRegistry::with_backing_alias_resolver(Some(resolver));
    let usage = BufferUsage {
        copy_source: true,
        ..BufferUsage::NONE
    };
    // Few buffers for many entries: taking one out takes several ranges with it.
    let buffers: Vec<BufferId> = (0..48)
        .map(|_| {
            host.create_buffer(&BufferDesc::new(256, usage))
                .expect("buffer")
        })
        .collect();
    let mut walk = Walk::default();
    for round in 0..300 {
        for _ in 0..6 {
            let id = buffers[random.below(buffers.len() as u64) as usize];
            let (base, size) = (random.base(), random.size());
            match random.below(12) {
                0..=2 => {
                    walk.seq += 1;
                    let uma = random.below(2) == 0;
                    if uma {
                        registry.insert_uma_slab(base, size, id);
                    } else {
                        registry.insert(base, size, id);
                    }
                    walk.entries.push(Entry {
                        seq: walk.seq,
                        base,
                        size,
                        id,
                        uma,
                        rebar: 0,
                    });
                }
                3 if base != HIGHEST => {
                    let bda = 0x5000_0000_0000 + random.below(1 << 20) * PAGE;
                    if registry.insert_rebar_slab(base, size, id, bda) {
                        walk.entries.retain(|e| e.id != id);
                        walk.seq += 1;
                        walk.entries.push(Entry {
                            seq: walk.seq,
                            base,
                            size,
                            id,
                            uma: false,
                            rebar: bda,
                        });
                    }
                }
                4 | 5 => {
                    registry.remove_by_id(id);
                    walk.entries.retain(|e| e.id != id);
                }
                6..=9 => {
                    let token = registry.insert_placed_extent(base, size).expect("token");
                    walk.placed.push((token, base, size));
                }
                _ if !walk.placed.is_empty() => {
                    let at = random.below(walk.placed.len() as u64) as usize;
                    registry.remove_placed_extent(walk.placed.swap_remove(at).0);
                }
                _ => {}
            }
        }
        let mut addresses = vec![0, 1, u64::MAX, HIGHEST, HIGHEST + 1];
        for _ in 0..24 {
            addresses.push(FIRST + random.below(SPACE + 64 * MIB));
            addresses.push(ALIASES + random.below(SPACE));
            let ends = walk.entries.iter().map(|e| (e.base, e.size));
            let ends: Vec<_> = ends
                .chain(walk.placed.iter().map(|&(_, b, s)| (b, s)))
                .collect();
            if !ends.is_empty() {
                let (base, size) = ends[random.below(ends.len() as u64) as usize];
                let end = base.saturating_add(size);
                addresses.extend([base - 1, base, end.wrapping_sub(1), end]);
            }
        }
        for address in addresses {
            let context = format!("round {round}, address {address:#x}");
            let span = [1, 256, 4 * MIB, 32 * MIB][random.below(4) as usize];
            assert_eq!(
                registry.resolve(address),
                walk.resolve(address, 0),
                "{context}"
            );
            assert_eq!(
                registry.resolve_covering(address, span),
                walk.resolve(address, span),
                "{context}, span {span:#x}"
            );
            assert_eq!(
                registry.resolve_host_address_covering_with_rebar_provenance(&*host, address, span),
                walk.host_covering(&*host, address, span),
                "{context}, span {span:#x}"
            );
            let (newest, longest) = walk.placed_remaining(address);
            assert_eq!(
                registry.placed_remaining(address),
                (newest, longest),
                "{context}"
            );
            assert_eq!(
                registry.resolve_placed_remaining_with_source(address),
                newest,
                "{context}"
            );
            assert_eq!(
                registry.longest_placed_remaining(address),
                longest,
                "{context}"
            );
            let mut rebar: Vec<u64> = registry
                .rebar_entries_covering(address)
                .iter()
                .map(|e| e.seq)
                .collect();
            rebar.sort_unstable();
            let walked: Vec<u64> = walk
                .over(address)
                .filter(|e| e.rebar != 0)
                .map(|e| e.seq)
                .collect();
            assert_eq!(rebar.len(), walked.len(), "{context}");
        }
        // A buffer that is gone while its entries are still in gives no host address.
        if round == 200 {
            host.destroy_buffer(buffers[0]);
            host.destroy_buffer(buffers[1]);
        }
    }
}
