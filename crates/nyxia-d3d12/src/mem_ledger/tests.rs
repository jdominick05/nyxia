//! Counter balance, interval union and tile bitmap tests. Every counter used here is owned by the
//! test, so parallel tests cannot disturb it.

use std::collections::HashMap;
use std::sync::Arc;

use crate::cmdlist::shadow_arena::SlabOwnershipMap;
use crate::resource::ActiveHostImportRegistry;

use super::intervals::union_len;
use super::objects::walk_caches;
use super::overlap::{classify, mark_unreadable};
use super::resource_textures::aggregate;
use super::snapshot::{aggregate_inline, count_inside_resources};
use super::*;

const TILE: u64 = TILE_BYTES;

fn key_fields() -> InlineKeyFields {
    InlineKeyFields {
        dimension: 3,
        width: 64,
        height: 64,
        depth_or_array: 1,
        mip_levels: 1,
        format: gantry_host_api::resource::Format::R8G8B8A8Unorm,
        layout: 0,
    }
}

fn ranged(guest_va: u64, len: u64, estimated_bytes: u64) -> InlineLedgerEntry {
    InlineLedgerEntry {
        guest_va,
        guest_len: Some(len),
        estimated_bytes,
        linear: false,
        unordered_access: false,
        in_descriptor: false,
        key: key_fields(),
        unreadable: false,
    }
}

#[test]
fn interval_union_handles_overlap_touching_duplicates_and_containment() {
    assert_eq!(union_len(&mut []), 0);
    assert_eq!(union_len(&mut [(100, 50), (120, 50)]), 70);
    assert_eq!(union_len(&mut [(150, 50), (100, 50)]), 100);
    assert_eq!(union_len(&mut [(100, 50), (100, 50), (100, 50)]), 50);
    assert_eq!(union_len(&mut [(0, 100), (10, 10), (200, 5)]), 105);
    assert_eq!(union_len(&mut [(5, 0), (5, 5)]), 5);
    assert_eq!(union_len(&mut [(u64::MAX - 1, 10)]), 1);
}

#[test]
fn baseline_bytes_return_to_zero_on_drop_and_replacement() {
    let counters = Arc::new(BaselineCounters::default());
    let mut linear = Some(TrackedBytes::zeroed(100, &counters, false));
    let tiled = TrackedBytes::zeroed(300, &counters, true);
    assert_eq!(counters.bytes(), (100, 300));
    linear = linear.map(|_| TrackedBytes::zeroed(40, &counters, false));
    assert_eq!(counters.bytes(), (40, 300));
    drop((linear, tiled));
    assert_eq!(counters.bytes(), (0, 0));
}

#[test]
fn pending_blobs_and_shared_spirv_balance() {
    let ledger = Arc::new(BlobLedger::default());
    let first = PendingBlobCharge::new(&ledger, ([1; 32], 100), Some(([2; 32], 10)));
    let second = PendingBlobCharge::new(&ledger, ([1; 32], 100), None);
    assert_eq!(ledger.bytes(), (210, 110, 0));

    let shared = Arc::new(vec![0u32; 8]);
    let own = Arc::new(vec![0u32; 2]);
    let resolved_first = first.resolved(&[&shared, &own]);
    let resolved_second = second.resolved(&[&shared]);
    assert_eq!(ledger.bytes(), (210, 110, 40));

    drop(first);
    assert_eq!(ledger.bytes(), (100, 100, 40));
    drop(second);
    drop(resolved_first);
    assert_eq!(ledger.bytes(), (0, 0, 32));
    drop(resolved_second);
    assert_eq!(ledger.bytes(), (0, 0, 0));

    // A detached charge counts nothing.
    let detached = PendingBlobCharge::default().resolved(&[&shared]);
    assert_eq!(ledger.bytes(), (0, 0, 0));
    drop(detached);
}

#[test]
fn guest_import_bytes_follow_marked_range_guards() {
    let registry = ActiveHostImportRegistry::default();
    let counter = registry.guest_import_counter().upgrade().unwrap();
    let bytes = || counter.load(std::sync::atomic::Ordering::Relaxed);
    let mut guest = registry.try_reserve(0x1_0000, 0x2000).unwrap();
    let unmarked = registry.try_reserve(0x2_0000, 0x1000).unwrap();
    // A refused overlapping reservation counts nothing.
    assert!(registry.try_reserve(0x1_1000, 0x1000).is_none());
    assert_eq!(bytes(), 0);
    guest.mark_guest_import();
    guest.mark_guest_import();
    assert_eq!(bytes(), 0x2000);
    drop(unmarked);
    assert_eq!(bytes(), 0x2000);
    drop(guest);
    assert_eq!(bytes(), 0);
}

#[test]
fn active_host_import_breakdown_splits_device_use_and_origin() {
    use crate::exports::GuestAllocationOrigin;
    use crate::mem_ledger::snapshot::aggregate_imported_guest;
    use nyxia_os::write_track::DeviceUse;

    let registry = ActiveHostImportRegistry::default();
    let weak = registry.weak_imports();
    assert!(weak.is_alive());

    let mut placed = registry.try_reserve(0x10_0000, 0x4000).unwrap();
    placed.mark_guest_import();
    placed.used_as(DeviceUse::PlacedBuffer);

    let mut uma = registry.try_reserve(0x20_0000, 0x8000).unwrap();
    uma.mark_guest_import();
    uma.used_as(DeviceUse::ClampedSlab);

    let mut phys_other = registry.try_reserve(0x30_0000, 0x2000).unwrap();
    phys_other.mark_guest_import();

    let mut def_placed = registry.try_reserve(0x40_0000, 0x1000).unwrap();
    def_placed.mark_guest_import();
    def_placed.used_as(DeviceUse::PlacedBuffer);

    let mut valloc_uma = registry.try_reserve(0x50_0000, 0x3000).unwrap();
    valloc_uma.mark_guest_import();
    valloc_uma.used_as(DeviceUse::ClampedSlab);

    let mut gfx_other = registry.try_reserve(0x60_0000, 0x5000).unwrap();
    gfx_other.mark_guest_import();

    // Unmarked reservation must be excluded even when tagged with `used_as`.
    let unmarked = registry.try_reserve(0x70_0000, 0x9000).unwrap();
    unmarked.used_as(DeviceUse::PlacedBuffer);

    let mut collected = Vec::new();
    weak.collect_guest_imports(&mut collected);
    assert_eq!(collected.len(), 6);

    let mut try_collected = Vec::new();
    assert!(weak.try_collect_guest_imports(&mut try_collected));
    assert_eq!(try_collected, collected);

    let walk = aggregate_imported_guest(
        &collected,
        Some(&|addr| match addr {
            0x10_0000 => Some(GuestAllocationOrigin::XMemVirtualAlloc),
            0x20_0000 => Some(GuestAllocationOrigin::XMemVirtualAlloc),
            0x30_0000 => Some(GuestAllocationOrigin::MemPhysical),
            0x40_0000 => Some(GuestAllocationOrigin::XMemAllocDefault),
            0x50_0000 => Some(GuestAllocationOrigin::VirtualAlloc),
            0x60_0000 => Some(GuestAllocationOrigin::XMemGraphics),
            _ => None,
        }),
    );
    assert_eq!(
        walk,
        ImportedGuestWalk {
            placed_bytes: 0x5000,
            uma_bytes: 0xb000,
            other_use_bytes: 0x7000,
            origin_xmem_va_bytes: 0xc000,
            origin_mem_phys_bytes: 0x2000,
            origin_xmem_def_bytes: 0x1000,
            origin_valloc_bytes: 0x3000,
            origin_other_bytes: 0x5000,
        }
    );

    // Without origin callback, all bytes fall into origin_other_bytes while device-use stays intact.
    let no_origin = aggregate_imported_guest(&collected, None);
    assert_eq!(no_origin.placed_bytes, 0x5000);
    assert_eq!(no_origin.uma_bytes, 0xb000);
    assert_eq!(no_origin.other_use_bytes, 0x7000);
    assert_eq!(no_origin.origin_other_bytes, 0x17000);

    drop((
        placed, uma, phys_other, def_placed, valloc_uma, gfx_other, unmarked,
    ));
    collected.clear();
    weak.collect_guest_imports(&mut collected);
    assert!(collected.is_empty());

    drop(registry);
    assert!(!weak.is_alive());
}

fn tiles(bitmap: &TileBitmap) -> (u32, usize) {
    let mut blocks = HashMap::new();
    bitmap.union_into(&mut blocks);
    (blocks.values().map(|m| m.count_ones()).sum(), blocks.len())
}

#[test]
fn tile_bitmap_marks_across_word_and_block_boundaries() {
    let bitmap = TileBitmap::new(0, 256 * TILE);
    bitmap.mark(10, 10);
    assert_eq!(tiles(&bitmap), (0, 0));
    // Tiles 60..70 straddle the first 64-bit word and the second 2 MiB block boundary.
    bitmap.mark(60 * TILE, 70 * TILE);
    assert_eq!(tiles(&bitmap), (10, 2));
    // Re-marking and a one-byte overlap into a new tile.
    bitmap.mark(60 * TILE, 70 * TILE + 1);
    assert_eq!(tiles(&bitmap), (11, 2));
    // Out-of-range promotions are clamped.
    bitmap.mark(255 * TILE, u64::MAX);
    assert_eq!(tiles(&bitmap).0, 12);

    // An unaligned slab base aligns tiles to guest addresses.
    let unaligned = TileBitmap::new(TILE / 2, TILE);
    unaligned.mark(0, TILE);
    assert_eq!(tiles(&unaligned), (2, 1));

    // Two slabs sharing guest tiles are counted once.
    let mut blocks = HashMap::new();
    unaligned.union_into(&mut blocks);
    let other = TileBitmap::new(0, TILE);
    other.mark(0, TILE);
    other.union_into(&mut blocks);
    assert_eq!(blocks.values().map(|m| m.count_ones()).sum::<u32>(), 2);
}

#[test]
fn ownership_promotion_records_tiles_including_cap_merged_gaps() {
    let total = 64 * TILE;
    let bitmap = Arc::new(TileBitmap::new(0, total));
    let mut map = SlabOwnershipMap::with_max_ranges(total, 1)
        .with_tile_record(TileRecord::attach(Arc::clone(&bitmap)));
    let mut hash = |_, _| 0;
    assert!(map.promote(0, 16, &mut hash));
    assert_eq!(tiles(&bitmap), (1, 1));
    assert!(map.promote(40 * TILE, 40 * TILE + 16, &mut hash));
    assert_eq!(map.shadow_owned_bytes(), 40 * TILE + 16);
    assert_eq!(tiles(&bitmap), (41, 2));
    // The record is history: it does not take part in map equality.
    let mut plain = SlabOwnershipMap::with_max_ranges(total, 1);
    plain.promote(0, 16, &mut hash);
    plain.promote(40 * TILE, 40 * TILE + 16, &mut hash);
    assert_eq!(map, plain);
}

#[test]
fn resource_texture_records_leave_with_their_tickets() {
    let ledger = Arc::new(ResourceTextureLedger::default());
    let record = |class, guest_range, estimated_bytes| TextureRecord {
        class,
        guest_range,
        estimated_bytes,
    };
    let tickets = [
        ledger.track(record(TextureClass::RenderTarget, Some((0x1000, 0x100)), 1)),
        ledger.track(record(TextureClass::DepthStencil, Some((0x1080, 0x100)), 2)),
        ledger.track(record(TextureClass::UnorderedAccess, None, 4)),
        ledger.track(record(TextureClass::SampledOnly, Some((0x1000, 0x100)), 8)),
        ledger.track(record(TextureClass::Reserved, None, 16)),
    ];
    let walk = || {
        let mut records = Vec::new();
        ledger.collect(&mut records);
        aggregate(&records)
    };
    assert_eq!(
        walk(),
        ResourceTextureWalk {
            count: 4,
            estimated_bytes: 15,
            guest_range_bytes: 0x300,
            guest_union_bytes: 0x180,
            without_guest_range: 1,
            render_target_bytes: 1,
            depth_stencil_bytes: 2,
            unordered_access_bytes: 4,
            sampled_only_bytes: 8,
            render_target_count: 1,
            depth_stencil_count: 1,
            unordered_access_count: 1,
            sampled_only_count: 1,
            reserved_bytes: 16,
        }
    );
    drop(tickets);
    assert_eq!(walk(), ResourceTextureWalk::default());
}

#[test]
fn inline_aggregate_splits_bound_tiling_and_uav() {
    let entry = |guest_va, guest_len, linear, unordered_access, in_descriptor| InlineLedgerEntry {
        guest_va,
        guest_len,
        estimated_bytes: 10,
        linear,
        unordered_access,
        in_descriptor,
        key: key_fields(),
        unreadable: false,
    };
    let walk = aggregate_inline(&[
        entry(0x1000, Some(0x100), true, false, true),
        entry(0x1000, Some(0x100), false, true, false),
        entry(0x2000, None, false, false, false),
    ]);
    assert_eq!(walk.entries, 3);
    assert_eq!(walk.distinct_guest_va, 2);
    assert_eq!(walk.guest_range_bytes, 0x200);
    assert_eq!(walk.guest_union_bytes, 0x100);
    assert_eq!(walk.without_guest_range, 1);
    assert_eq!((walk.unbound_entries, walk.unbound_bytes), (2, 20));
    assert_eq!((walk.linear_entries, walk.tiled_entries), (1, 2));
    assert_eq!(walk.unordered_access_bytes, 10);
}

#[test]
fn inline_copies_of_resource_textures_and_dead_unbound_entries_are_counted() {
    let entry = |guest_va, guest_len, in_descriptor, unreadable| InlineLedgerEntry {
        guest_va,
        guest_len,
        estimated_bytes: 10,
        linear: false,
        unordered_access: false,
        in_descriptor,
        key: key_fields(),
        unreadable,
    };
    let entries = [
        entry(0x1100, Some(0x100), false, true),
        // Crosses the end of every resource range.
        entry(0x1f80, Some(0x100), false, false),
        entry(0x4000, Some(0x100), true, true),
        entry(0x1100, None, true, false),
    ];
    let record = |class, start, len| TextureRecord {
        class,
        guest_range: Some((start, len)),
        estimated_bytes: 1,
    };
    let mut walk = aggregate_inline(&entries);
    count_inside_resources(
        &mut walk,
        &entries,
        &[
            record(TextureClass::RenderTarget, 0x1000, 0x1000),
            record(TextureClass::SampledOnly, 0x1200, 0x10),
            record(TextureClass::Reserved, 0x4000, 0x1000),
        ],
    );
    assert_eq!(
        (walk.inside_resource_entries, walk.inside_resource_bytes),
        (1, 10)
    );
    assert_eq!(
        (
            walk.unbound_unreadable_entries,
            walk.unbound_unreadable_bytes
        ),
        (1, 10)
    );
}

#[test]
fn compute_template_releases_pending_bytes_on_success_and_failure() {
    use std::sync::Mutex;

    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::RootSignatureDesc;

    use crate::compute_translation::{
        ComputeMaterializerContext, PendingComputeTranslation, raw_bytecode_digest,
    };
    use crate::host_handle::DeferredHostHandleReaper;
    use crate::pipeline::{ComputePipelineTemplate, MaterializeKind};

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let cache = Arc::new(crate::shader::ShaderCache::new());
    let rs = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root signature");
    let spirv: Vec<u8> = [0x0723_0203u32, 0x0001_0600, 1, 1, 0]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let cases: [(&[u8], bool); 2] = [(&spirv, true), (b"this is not a shader blob", false)];
    for (bytes, succeeds) in cases {
        let ledger = Arc::new(BlobLedger::default());
        let digest = raw_bytecode_digest(bytes);
        let pending = PendingComputeTranslation {
            mem_charge: PendingBlobCharge::new(&ledger, (digest, bytes.len()), None),
            raw_bytecode: bytes.into(),
            rs_meta: crate::root_sig::NyrsRootSignature {
                parameters: Vec::new(),
                static_samplers: Vec::new(),
            },
            ctx: ComputeMaterializerContext {
                shader_cache: Arc::clone(&cache),
                host: Arc::clone(&host),
                reaper: Arc::new(DeferredHostHandleReaper::new_detached()),
                inline_sampler_root_sigs: Arc::new(Mutex::new(HashMap::new())),
            },
        };
        let template = ComputePipelineTemplate::new_pending(rs, None, pending, digest, 0, None);
        let len = bytes.len() as u64;
        assert_eq!(ledger.bytes(), (len, len, 0));

        let resolved = template.resolve(MaterializeKind::Eager);
        assert_eq!(resolved.is_ok(), succeeds);
        let (pending_total, pending_unique, words) = ledger.bytes();
        assert_eq!((pending_total, pending_unique), (0, 0));
        assert_eq!(words > 0, succeeds);
        let caches = [Arc::clone(&cache)];
        let held = walk_caches(&caches, &ledger);
        assert_eq!((held.modules, held.compressed_bytes), (1, 0));
        assert_eq!(held.raw_in_resolved_spirv_bytes, words);
        drop((resolved, template));
        assert_eq!(ledger.bytes(), (0, 0, 0));
        let released = walk_caches(&caches, &ledger);
        assert_eq!(released.raw_bytes, held.raw_bytes);
        assert_eq!(released.raw_in_resolved_spirv_bytes, 0);
    }
}

#[test]
fn overlap_classes_count_each_entry_once_in_priority_order() {
    let mut other_format = ranged(0x1000, 0x1000, 2);
    other_format.key.format = gantry_host_api::resource::Format::R8Unorm;
    let mut uav = ranged(0x1000, 0x100, 4);
    uav.unordered_access = true;
    let entries = [
        // Same address, although one range holds the other.
        ranged(0x1000, 0x1000, 1),
        other_format,
        uav,
        // Inside the first range.
        ranged(0x1800, 0x100, 8),
        // Crosses the end of the first range, then crossed by the next one.
        ranged(0x1f00, 0x200, 16),
        ranged(0x2000, 0x200, 32),
        // Holds one range and crosses nothing.
        ranged(0x3000, 0x1000, 64),
        ranged(0x3800, 0x100, 128),
        // Touching is not overlapping.
        ranged(0x4000, 0x100, 256),
        ranged(0x4100, 0x100, 512),
    ];
    let walk = classify(&entries);
    let class = |c: OverlapClass| (c.count, c.estimated_bytes);
    assert_eq!(class(walk.same_address), (3, 7));
    assert_eq!(class(walk.inside), (2, 8 + 128));
    assert_eq!(class(walk.partial), (2, 16 + 32));
    assert_eq!(class(walk.container), (1, 64));
    assert_eq!(
        walk.same_address_differs,
        KeyFieldDiffs {
            format: 3,
            unordered_access: 3,
            ..KeyFieldDiffs::default()
        }
    );
    // An entry without a range still shares an address.
    let mut bare = ranged(0x9000, 0, 1);
    bare.guest_len = None;
    let walk = classify(&[bare, bare]);
    assert_eq!(class(walk.same_address), (2, 2));
    assert_eq!(walk.same_address_differs, KeyFieldDiffs::default());
    assert_eq!(classify(&[]), InlineOverlapWalk::default());
}

#[test]
fn overlap_classes_match_a_pairwise_reference() {
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next = |below: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % below
    };
    for _ in 0..300 {
        let entries: Vec<_> = (0..2 + next(14))
            .map(|_| ranged(1 + next(40), 1 + next(12), 1))
            .collect();
        let mut expected = [0u64; 4];
        for (i, a) in entries.iter().enumerate() {
            let (start, end) = (a.guest_va, a.guest_va + a.guest_len.unwrap());
            let others: Vec<_> = entries
                .iter()
                .enumerate()
                .filter(|&(j, _)| i != j)
                .map(|(_, b)| (b.guest_va, b.guest_va + b.guest_len.unwrap()))
                .collect();
            let class = if others.iter().any(|&(s, _)| s == start) {
                0
            } else if others.iter().any(|&(s, e)| s < start && e >= end) {
                1
            } else if others
                .iter()
                .any(|&(s, e)| (s < start && e > start) || (s < end && e > end && s > start))
            {
                2
            } else if others.iter().any(|&(s, e)| s > start && e <= end) {
                3
            } else {
                continue;
            };
            expected[class] += 1;
        }
        let walk = classify(&entries);
        assert_eq!(
            [
                walk.same_address.count,
                walk.inside.count,
                walk.partial.count,
                walk.container.count
            ],
            expected,
            "{entries:?}"
        );
    }
}

#[test]
fn shareable_entries_have_a_covering_range_of_the_same_format_and_layout() {
    let mut other_format = ranged(0x1000, 0x1000, 2);
    other_format.key.format = gantry_host_api::resource::Format::R8Unorm;
    let mut other_layout = ranged(0x1800, 0x100, 4);
    other_layout.key.layout += 1;
    let entries = [
        ranged(0x1000, 0x1000, 1),
        other_format,
        other_layout,
        // Equal to the first one, which stays.
        ranged(0x1000, 0x1000, 8),
        // Strictly inside it, twice.
        ranged(0x1800, 0x100, 16),
        ranged(0x1800, 0x100, 32),
        // Ends after it.
        ranged(0x1f00, 0x200, 64),
    ];
    let walk = classify(&entries);
    let class = |c: OverlapClass| (c.count, c.estimated_bytes);
    assert_eq!(class(walk.shareable_identical), (1, 8));
    assert_eq!(class(walk.shareable_contained), (2, 16 + 32));
}

#[test]
fn unreadable_ranges_are_flagged_with_one_query_per_page_run() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::exports::{GuestVirtualAllocation, VirtualAllocationQueryCallback};

    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    // Committed and readable, then reserved only, then nothing.
    let query: VirtualAllocationQueryCallback = Arc::new(move |addr| {
        counted.fetch_add(1, Ordering::Relaxed);
        let (region_base, committed) = match addr {
            0x1_0000..0x2_0000 => (0x1_0000, true),
            0x2_0000..0x3_0000 => (0x2_0000, false),
            _ => return None,
        };
        Some(GuestVirtualAllocation {
            allocation_base: 0x1_0000,
            allocation_size: 0x2_0000,
            region_base,
            region_size: 0x1_0000,
            committed,
            protection: 0x04,
            is_physical: false,
        })
    });
    let mut entries = vec![ranged(0x1_0000, 0x100, 1); 100];
    entries.push(ranged(0x1_ff00, 0x200, 2)); // runs into the reserved pages
    entries.push(ranged(0x2_0000, 0x100, 4));
    entries.push(ranged(0x4_0000, 0x100, 8)); // no allocation
    mark_unreadable(&mut entries, &query);
    assert_eq!(calls.load(Ordering::Relaxed), 3);
    let walk = aggregate_inline(&entries);
    assert_eq!((walk.unreadable_entries, walk.unreadable_bytes), (3, 14));
}

#[test]
fn token_counts_balance_across_view_invalidation() {
    use std::collections::HashSet;

    use gantry_host_api::TextureViewId;
    use gantry_host_api::descriptor::Descriptor;

    use crate::heap::DescriptorRegistry;
    use crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;

    let registry = DescriptorRegistry::new();
    let views = [TextureViewId::new(1, 1), TextureViewId::new(2, 1)];
    for view in views.iter().chain(&views) {
        registry.intern_xbox_token(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            Descriptor::Texture(*view),
            None,
        );
    }
    assert_eq!(registry.token_counts(), (2, 2, 2));
    registry.invalidate_texture_view_tokens(&HashSet::from(views));
    assert_eq!(registry.token_counts(), (0, 0, 2));
}

#[test]
fn inflight_sample_follows_submitted_tickets_without_changing_the_queue() {
    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;

    use crate::queue::ScratchBufferReaper;
    use crate::resource::{DeviceTimeline, InflightSample};

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let timeline = DeviceTimeline::new();
    let sample = |tickets, cpu_pending| InflightSample {
        tickets: Some(tickets),
        cpu_pending: Some(cpu_pending),
    };
    assert_eq!(timeline.inflight_sample(), sample(0, 0));
    let queues: Vec<_> = [3u64, 1]
        .into_iter()
        .map(|submitted| {
            let fence = host.create_fence(0).expect("fence");
            let reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence));
            timeline.register_queue(&reaper);
            reaper.record_submitted(submitted);
            (fence, reaper)
        })
        .collect();
    assert_eq!(timeline.inflight_sample(), sample(4, 0));
    host.signal_fence(queues[0].0, 2).expect("signal");
    assert_eq!(timeline.inflight_sample(), sample(2, 0));
    host.signal_fence(queues[0].0, 3).expect("signal");
    host.signal_fence(queues[1].0, 1).expect("signal");
    assert_eq!(timeline.inflight_sample(), sample(0, 0));
    // A failed queue makes the sample unknown rather than zero.
    timeline.mark_queue_failed();
    assert_eq!(timeline.inflight_sample(), InflightSample::default());
}
