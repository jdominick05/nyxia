//! Counter balance, interval union and tile bitmap tests. Every counter used here is owned by the
//! test, so parallel tests cannot disturb it.

use std::collections::HashMap;
use std::sync::Arc;

use crate::cmdlist::shadow_arena::SlabOwnershipMap;
use crate::resource::ActiveHostImportRegistry;

use super::intervals::union_len;
use super::resource_textures::aggregate;
use super::snapshot::aggregate_inline;
use super::*;

const TILE: u64 = TILE_BYTES;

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
            raw_bytecode: Arc::from(bytes),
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
        drop((resolved, template));
        assert_eq!(ledger.bytes(), (0, 0, 0));
    }
}
