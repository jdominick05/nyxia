//! Tests for shared-lock token interning, batched `CopyDescriptors*` destination runs,
//! address-indexed CPU handle resolution, and descriptor write/copy counters.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, Mutex, RwLock};

use gantry_host_api::HostGpu;
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind, SamplerDesc,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, TextureDesc, TextureUsage, TextureViewDesc,
};
use nyxia_os::test_wait::BoundedBarrier;

use crate::device::DeviceOrigin;
use crate::device::descriptors::{DescriptorCopyChunk, copy_host_descriptor_chunks};
use crate::exports::{GuestMemoryPin, GuestMemoryPinner};
use crate::placement::PlacementBacking;
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
};

use super::*;

struct NoopPin;
impl GuestMemoryPin for NoopPin {}

/// Writable pinner that records every `pin_writable(addr, size)` call and optionally restricts
/// writable access to `[allowed_base .. allowed_base + allowed_len)`.
struct CountingWritablePinner {
    allowed_base: usize,
    allowed_len: usize,
    writable_calls: Mutex<Vec<(usize, usize)>>,
}

impl CountingWritablePinner {
    fn new(allowed_base: usize, allowed_len: usize) -> Self {
        Self {
            allowed_base,
            allowed_len,
            writable_calls: Mutex::new(Vec::new()),
        }
    }

    fn take_writable_calls(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut *self.writable_calls.lock().unwrap())
    }
}

impl GuestMemoryPinner for CountingWritablePinner {
    fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        let end = addr.checked_add(size)?;
        let allowed_end = self.allowed_base.checked_add(self.allowed_len)?;
        (addr >= self.allowed_base && end <= allowed_end)
            .then(|| Box::new(NoopPin) as Box<dyn GuestMemoryPin>)
    }

    fn pin_writable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        self.writable_calls.lock().unwrap().push((addr, size));
        self.pin_readable(addr, size)
    }
}

fn make_placed_sv_heap(host: &Arc<dyn HostGpu>, count: u32, address: usize) -> Arc<HeapEntry> {
    let slots = try_alloc_descriptor_heap_mirror(count).expect("mirror");
    let host_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc {
            kind: DescriptorKind::ShaderResourceView,
            count,
            shader_visible: true,
        })
        .expect("host heap");
    Arc::new(HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: count,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: Some(Arc::new(
            crate::host_handle::OwnedDescriptorHeap::new_detached(Arc::clone(host), host_heap),
        )),
        slots: RwLock::new(slots),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: vec![0u64; count as usize].into(),
        cpu_backing: HeapCpuBacking::Placed(PlacementBacking {
            address,
            byte_len: count as usize * DESCRIPTOR_HANDLE_INCREMENT,
        }),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    })
}

fn make_placed_entry_no_host(count: u32, address: usize) -> Arc<HeapEntry> {
    let slots = try_alloc_descriptor_heap_mirror(count).expect("mirror");
    Arc::new(HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: count,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: None,
        slots: RwLock::new(slots),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: Default::default(),
        cpu_backing: HeapCpuBacking::Placed(PlacementBacking {
            address,
            byte_len: count as usize * DESCRIPTOR_HANDLE_INCREMENT,
        }),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    })
}

fn make_owned_entry_no_host(count: u32) -> Arc<HeapEntry> {
    let (storage, slots) = try_alloc_descriptor_heap_storage(count).expect("storage");
    Arc::new(HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: count,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: None,
        slots: RwLock::new(slots),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: Default::default(),
        cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    })
}

fn make_texture_views(host: &dyn HostGpu, count: usize) -> Vec<gantry_host_api::TextureViewId> {
    let tex_desc = TextureDesc::texture_2d(
        4,
        4,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            unordered_access: true,
            ..TextureUsage::NONE
        },
    );
    (0..count)
        .map(|_| {
            let tex = host.create_texture(&tex_desc).expect("texture");
            host.create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
                .expect("view")
        })
        .collect()
}

fn read_slot_words(storage: &[CpuDescriptorSlotStorage], slot: usize) -> [u64; 4] {
    let ptr = storage.as_ptr().cast::<[u64; 4]>();
    // SAFETY: `CpuDescriptorSlotStorage` is `#[repr(C, align(32))]` wrapping `[AtomicU64; 4]`,
    // and no concurrent writer is active during this post-call assertion.
    unsafe { *ptr.add(slot) }
}

#[test]
fn shared_lock_intern_hits_take_zero_exclusive_locks_across_eight_threads() {
    let host = MockHost::new();
    let registry = DescriptorRegistry::new();
    let view = make_texture_views(&host, 1)[0];
    let tex_desc = Descriptor::Texture(view);
    let samp_desc = Descriptor::Sampler(SamplerDesc::default());

    let tex_tok = registry
        .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, tex_desc, None)
        .expect("tex token");
    let samp_tok = registry
        .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, samp_desc, None)
        .expect("sampler token");
    assert_eq!(registry.write_test_counters(), (2, 0, 0, 0));

    // Buffer views carried inline in their own 32-byte token take neither lock.
    let buf_desc = Descriptor::Buffer(BufferView::raw(0x1000_0000, 256));
    let buf_tok = registry
        .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, buf_desc, None)
        .expect("buffer view token");
    assert!(is_token_word(buf_tok[0]));
    assert_eq!(registry.write_test_counters(), (2, 0, 0, 0));

    // Eight concurrent threads repeatedly intern the already-known texture and sampler tokens:
    // every lookup must resolve under the shared read lock with zero additional exclusive locks.
    const THREADS: usize = 8;
    const ITERS: usize = 50;
    let barrier = BoundedBarrier::new(THREADS);
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            let barrier = Arc::clone(&barrier);
            let registry = &registry;
            scope.spawn(move || {
                let _abort = barrier.abort_guard();
                barrier.wait("shared-lock intern start");
                for _ in 0..ITERS {
                    assert_eq!(
                        registry.intern_xbox_token(
                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            tex_desc,
                            None,
                        ),
                        Some(tex_tok)
                    );
                    assert_eq!(
                        registry.intern_xbox_token(
                            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                            samp_desc,
                            None,
                        ),
                        Some(samp_tok)
                    );
                }
            });
        }
    });
    assert_eq!(
        registry.write_test_counters(),
        (2, (THREADS * ITERS * 2) as u64, 0, 0)
    );

    // Retiring the texture view rejects later interning without taking an exclusive lock.
    let dead = HashSet::from([view]);
    assert_eq!(registry.invalidate_texture_view_tokens(&dead), 1);
    let (excl_after_retire, hits_after_retire, _, _) = registry.write_test_counters();
    assert_eq!(excl_after_retire, 3);
    assert_eq!(
        registry.intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, tex_desc, None),
        None
    );
    assert_eq!(
        registry.write_test_counters(),
        (excl_after_retire, hits_after_retire, 0, 0)
    );
}

#[test]
fn concurrent_cold_intern_race_dedups_to_one_token_row() {
    let host = MockHost::new();
    let registry = DescriptorRegistry::new();
    let view = make_texture_views(&host, 1)[0];
    let tex_desc = Descriptor::Texture(view);

    const THREADS: usize = 8;
    let barrier = BoundedBarrier::new(THREADS);
    let results: Vec<[u64; 4]> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let barrier = Arc::clone(&barrier);
                let registry = &registry;
                scope.spawn(move || {
                    let _abort = barrier.abort_guard();
                    barrier.wait("cold intern race");
                    registry
                        .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, tex_desc, None)
                        .expect("token")
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("join"))
            .collect()
    });
    let first = results[0];
    assert!(results.iter().all(|&tok| tok == first));
    assert_eq!(registry.token_counts(), (1, 1, 1));
    let (exclusive_locks, _, _, _) = registry.write_test_counters();
    assert!(exclusive_locks >= 1);
}

#[test]
fn copy_descriptors_contiguous_run_batches_pin_token_lock_and_last_synced() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let registry = DescriptorRegistry::new();
    let (backing, _) = try_alloc_descriptor_heap_storage(32).expect("backing");
    let dst_base = backing.as_ptr() as usize;
    let pinner = Arc::new(CountingWritablePinner::new(
        dst_base,
        32 * DESCRIPTOR_HANDLE_INCREMENT,
    ));
    registry.set_memory_hooks(
        None,
        Some(Arc::clone(&pinner) as Arc<dyn GuestMemoryPinner>),
    );

    let src = new_test_heap_entry(&host, 32);
    let dst = make_placed_sv_heap(&host, 32, dst_base);
    registry.try_insert(Arc::clone(&src)).expect("insert src");
    registry.try_insert(Arc::clone(&dst)).expect("insert dst");

    let views = make_texture_views(&*host, 20);
    let buf = host
        .create_buffer(&BufferDesc::new(4096, BufferUsage::CONSTANT))
        .expect("buffer");
    let buf_addr = host.buffer_address(buf).expect("addr");

    // Pre-intern 16 texture SRVs and 4 storage-texture UAVs into the token table, and populate
    // 8 buffer views + 4 empty slots in `src`.
    let mut expected_tokens: Vec<[u64; 4]> = Vec::with_capacity(32);
    for (i, &view) in views.iter().enumerate().take(16) {
        let desc = Descriptor::Texture(view);
        let tok = registry
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, desc, None)
            .expect("intern srv");
        src.set_slot_tracked(i as u32, CpuDescriptorSlot::Shader(desc));
        expected_tokens.push(tok);
    }
    for (j, &view) in views[16..20].iter().enumerate() {
        let slot = (16 + j) as u32;
        let desc = Descriptor::StorageTexture(view);
        let sub = Some(UavTextureSubresource {
            base_mip: 0,
            base_layer: j as u32,
            layer_count: 1,
        });
        let tok = registry
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, desc, sub)
            .expect("intern uav");
        src.set_slot_tracked(slot, CpuDescriptorSlot::Shader(desc));
        src.set_uav_subresource(slot, sub);
        expected_tokens.push(tok);
    }
    for j in 0..8u32 {
        let slot = 20 + j;
        let bv = BufferView::raw(buf_addr + u64::from(j) * 256, 256);
        let desc = Descriptor::Buffer(bv);
        let meta = BufferViewMeta {
            slab_id: Some(buf),
            slab_offset: u64::from(j) * 256,
            size: 256,
            stride: 0,
            format: None,
            is_uav: false,
            is_rtas: false,
            guest_va: 0x3000_0000 + u64::from(j) * 256,
            guest_host_bda: bv.address,
            currently_shadow: false,
        };
        let tok = registry
            .intern_xbox_token_with_meta(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                desc,
                None,
                Some(meta),
            )
            .expect("inline buffer token");
        src.set_slot_tracked(slot, CpuDescriptorSlot::Shader(desc));
        src.set_buffer_view_meta(slot, Some(meta));
        expected_tokens.push(tok);
    }
    for _ in 28..32 {
        expected_tokens.push([0; 4]);
    }
    // Mirror `src` tokens into `src`'s owned backing so Xbox `copy_src` sync does not clear them.
    if let HeapCpuBacking::Owned(ref storage) = src.cpu_backing {
        for (i, &tok) in expected_tokens.iter().enumerate() {
            storage.get(i).expect("src slot").write_words(tok);
        }
    }

    // 1. Single 32-slot contiguous copy: 1 pin_writable(dst_base, 32 * 32), 0 exclusive token
    //    locks, 20 shared hits (8 buffer views need no table lookup), 32 copied slots, 1 run.
    let _ = pinner.take_writable_calls();
    let before = registry.write_test_counters();
    let single_chunk = [DescriptorCopyChunk {
        dst_entry: Arc::clone(&dst),
        dst_slot: 0,
        src_entry: Arc::clone(&src),
        src_slot: 0,
        count: 32,
    }];
    assert!(copy_host_descriptor_chunks(
        &*host,
        &registry,
        DeviceOrigin::Xbox,
        &single_chunk,
        32,
    ));
    let after = registry.write_test_counters();
    assert_eq!(
        pinner.take_writable_calls(),
        vec![(dst_base, 32 * DESCRIPTOR_HANDLE_INCREMENT)]
    );
    assert_eq!(
        after.0 - before.0,
        0,
        "no exclusive token locks on warm copy"
    );
    assert_eq!(after.1 - before.1, 20, "20 table tokens hit shared lock");
    assert_eq!(after.2 - before.2, 32, "32 copied slots");
    assert_eq!(after.3 - before.3, 1, "1 contiguous destination run");
    let synced: Vec<u64> = (0..dst.desc.num_descriptors as usize)
        .map(|slot| dst.last_synced.get(slot).unwrap())
        .collect();
    for (i, &expected) in expected_tokens.iter().enumerate() {
        assert_eq!(read_slot_words(&backing, i), expected, "slot {i}");
        assert_eq!(synced[i], expected[1], "last_synced[{i}]");
    }
    for j in 0..4u32 {
        assert_eq!(
            dst.get_uav_subresource(16 + j),
            src.get_uav_subresource(16 + j)
        );
    }
    for j in 0..8u32 {
        assert_eq!(
            dst.get_buffer_view_meta(20 + j),
            src.get_buffer_view_meta(20 + j)
        );
    }

    // 2. Scattered 1-slot sources into one 16-slot contiguous destination run with 16 brand-new
    //    un-interned texture views: 1 pin_writable(dst_base, 16 * 32) and 1 exclusive token lock.
    // With `last_synced` words of zero the Xbox `copy_src` sees unwritten backing slots as
    // unchanged rather than clearing the mirror populated via `set_slot_tracked`.
    let mut fresh_src = new_test_heap_entry(&host, 16);
    Arc::get_mut(&mut fresh_src).unwrap().last_synced = vec![0u64; 16].into();
    registry
        .try_insert(Arc::clone(&fresh_src))
        .expect("insert fresh_src");
    let fresh_views = make_texture_views(&*host, 16);
    for (i, &view) in fresh_views.iter().enumerate() {
        fresh_src.set_slot_tracked(
            i as u32,
            CpuDescriptorSlot::Shader(Descriptor::Texture(view)),
        );
    }
    let scattered_chunks: Vec<DescriptorCopyChunk> = (0..16u32)
        .map(|i| DescriptorCopyChunk {
            dst_entry: Arc::clone(&dst),
            dst_slot: i,
            src_entry: Arc::clone(&fresh_src),
            src_slot: 15 - i,
            count: 1,
        })
        .collect();
    let _ = pinner.take_writable_calls();
    let before = registry.write_test_counters();
    assert!(copy_host_descriptor_chunks(
        &*host,
        &registry,
        DeviceOrigin::Xbox,
        &scattered_chunks,
        16,
    ));
    let after = registry.write_test_counters();
    assert_eq!(
        pinner.take_writable_calls(),
        vec![(dst_base, 16 * DESCRIPTOR_HANDLE_INCREMENT)]
    );
    assert_eq!(
        after.0 - before.0,
        1,
        "one exclusive token lock for all 16 brand-new views in a contiguous run"
    );
    assert_eq!(after.1 - before.1, 0);
    assert_eq!(after.2 - before.2, 16);
    assert_eq!(after.3 - before.3, 1);

    // Repeating the scattered copy now hits all 16 tokens under one shared lock and 0 exclusive locks.
    let before = registry.write_test_counters();
    assert!(copy_host_descriptor_chunks(
        &*host,
        &registry,
        DeviceOrigin::Xbox,
        &scattered_chunks,
        16,
    ));
    let after = registry.write_test_counters();
    assert_eq!(
        pinner.take_writable_calls(),
        vec![(dst_base, 16 * DESCRIPTOR_HANDLE_INCREMENT)]
    );
    assert_eq!(after.0 - before.0, 0);
    assert_eq!(after.1 - before.1, 16);
    assert_eq!(after.2 - before.2, 16);
    assert_eq!(after.3 - before.3, 1);

    // 3. Two disjoint destination runs (`0..4` and `8..12`) take two pins and count two runs.
    let disjoint_chunks = [
        DescriptorCopyChunk {
            dst_entry: Arc::clone(&dst),
            dst_slot: 0,
            src_entry: Arc::clone(&fresh_src),
            src_slot: 0,
            count: 4,
        },
        DescriptorCopyChunk {
            dst_entry: Arc::clone(&dst),
            dst_slot: 8,
            src_entry: Arc::clone(&fresh_src),
            src_slot: 4,
            count: 4,
        },
    ];
    let before = registry.write_test_counters();
    assert!(copy_host_descriptor_chunks(
        &*host,
        &registry,
        DeviceOrigin::Xbox,
        &disjoint_chunks,
        8,
    ));
    let after = registry.write_test_counters();
    assert_eq!(
        pinner.take_writable_calls(),
        vec![
            (dst_base, 4 * DESCRIPTOR_HANDLE_INCREMENT),
            (
                dst_base + 8 * DESCRIPTOR_HANDLE_INCREMENT,
                4 * DESCRIPTOR_HANDLE_INCREMENT,
            ),
        ]
    );
    assert_eq!(after.2 - before.2, 8);
    assert_eq!(after.3 - before.3, 2);
}

#[test]
fn copy_descriptors_placed_partial_writability_and_retired_slots() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let registry = DescriptorRegistry::new();
    let (backing, _) = try_alloc_descriptor_heap_storage(8).expect("backing");
    let dst_base = backing.as_ptr() as usize;

    // Allow writes only to slots 0..4; slots 4..8 fail `pin_writable`.
    let partial_pinner = Arc::new(CountingWritablePinner::new(
        dst_base,
        4 * DESCRIPTOR_HANDLE_INCREMENT,
    ));
    registry.set_memory_hooks(
        None,
        Some(Arc::clone(&partial_pinner) as Arc<dyn GuestMemoryPinner>),
    );

    let mut src = new_test_heap_entry(&host, 8);
    Arc::get_mut(&mut src).unwrap().last_synced = vec![0u64; 8].into();
    let dst = make_placed_sv_heap(&host, 8, dst_base);
    registry.try_insert(Arc::clone(&src)).expect("insert src");
    registry.try_insert(Arc::clone(&dst)).expect("insert dst");

    let views = make_texture_views(&*host, 8);
    let mut expected = Vec::new();
    for (i, &view) in views.iter().enumerate() {
        let desc = Descriptor::Texture(view);
        let tok = registry
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, desc, None)
            .expect("intern");
        src.set_slot_tracked(i as u32, CpuDescriptorSlot::Shader(desc));
        expected.push(tok);
    }

    let chunks = [DescriptorCopyChunk {
        dst_entry: Arc::clone(&dst),
        dst_slot: 0,
        src_entry: Arc::clone(&src),
        src_slot: 0,
        count: 8,
    }];
    assert!(copy_host_descriptor_chunks(
        &*host,
        &registry,
        DeviceOrigin::Xbox,
        &chunks,
        8,
    ));
    // Whole-run pin attempt (8 slots) failed, then per-slot fallback pinned slots 0..4 and
    // skipped slots 4..8 without faulting or updating their `last_synced` entries.
    let calls = partial_pinner.take_writable_calls();
    assert_eq!(calls[0], (dst_base, 8 * DESCRIPTOR_HANDLE_INCREMENT));
    assert_eq!(calls.len(), 1 + 8);
    let synced: Vec<u64> = (0..dst.desc.num_descriptors as usize)
        .map(|slot| dst.last_synced.get(slot).unwrap())
        .collect();
    for (i, (&exp, &word)) in expected.iter().zip(synced.iter()).take(4).enumerate() {
        assert_eq!(read_slot_words(&backing, i), exp);
        assert_eq!(word, exp[1]);
    }
    for (i, &word) in synced.iter().enumerate().skip(4).take(4) {
        assert_eq!(read_slot_words(&backing, i), [0; 4]);
        assert_eq!(word, 0);
    }

    // Switch to a full writable pinner covering `dst` (not `src2`) and copy a 4-slot run mixing
    // a live texture view, a retired texture view, a buffer view, and an empty slot. Using a
    // `Placed` source outside `full_pinner` keeps `src2.slots[1]` on `retired_view` past
    // `copy_src` so this directly exercises the `retired_flags` + `XboxCopyTokenSlot::Zero` path.
    let full_pinner = Arc::new(CountingWritablePinner::new(
        dst_base,
        8 * DESCRIPTOR_HANDLE_INCREMENT,
    ));
    registry.set_memory_hooks(
        None,
        Some(Arc::clone(&full_pinner) as Arc<dyn GuestMemoryPinner>),
    );
    let (src2_backing, _) = try_alloc_descriptor_heap_storage(4).expect("src2 backing");
    let src2 = make_placed_sv_heap(&host, 4, src2_backing.as_ptr() as usize);
    registry.try_insert(Arc::clone(&src2)).expect("insert src2");
    let retired_view = views[1];
    let buf_desc = Descriptor::Buffer(BufferView::raw(0x2000_0000, 128));
    let buf_tok = registry
        .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, buf_desc, None)
        .expect("buf tok");
    src2.set_slot_tracked(0, CpuDescriptorSlot::Shader(Descriptor::Texture(views[0])));
    src2.set_slot_tracked(
        1,
        CpuDescriptorSlot::Shader(Descriptor::Texture(retired_view)),
    );
    src2.set_slot_tracked(2, CpuDescriptorSlot::Shader(buf_desc));
    src2.set_slot_tracked(3, CpuDescriptorSlot::Empty);
    assert_eq!(
        registry.invalidate_texture_view_tokens(&HashSet::from([retired_view])),
        1
    );
    let _ = full_pinner.take_writable_calls();
    let mixed = [DescriptorCopyChunk {
        dst_entry: Arc::clone(&dst),
        dst_slot: 0,
        src_entry: Arc::clone(&src2),
        src_slot: 0,
        count: 4,
    }];
    assert!(copy_host_descriptor_chunks(
        &*host,
        &registry,
        DeviceOrigin::Xbox,
        &mixed,
        4,
    ));
    assert_eq!(
        full_pinner.take_writable_calls(),
        vec![(dst_base, 4 * DESCRIPTOR_HANDLE_INCREMENT)]
    );
    let null_slot = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)));
    let dst_slots = dst.slots.read().unwrap();
    assert_eq!(
        dst_slots[0],
        CpuDescriptorSlot::Shader(Descriptor::Texture(views[0]))
    );
    assert_eq!(dst_slots[1], null_slot);
    assert_eq!(dst_slots[2], CpuDescriptorSlot::Shader(buf_desc));
    assert_eq!(dst_slots[3], CpuDescriptorSlot::Empty);
    drop(dst_slots);
    let synced: Vec<u64> = (0..dst.desc.num_descriptors as usize)
        .map(|slot| dst.last_synced.get(slot).unwrap())
        .collect();
    assert_eq!(read_slot_words(&backing, 0), expected[0]);
    assert_eq!(synced[0], expected[0][1]);
    assert_eq!(read_slot_words(&backing, 1), [0; 4]);
    assert_eq!(synced[1], 0);
    assert_eq!(read_slot_words(&backing, 2), buf_tok);
    assert_eq!(synced[2], buf_tok[1]);
    assert_eq!(read_slot_words(&backing, 3), [0; 4]);
    assert_eq!(synced[3], 0);
    assert!(
        registry
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Texture(retired_view),
                None,
            )
            .is_none(),
        "retired view must remain un-internable after batched copy"
    );
}

#[test]
fn a_copy_waits_until_its_source_is_written() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let registry = DescriptorRegistry::new();
    let src = new_test_heap_entry(&host, 8);
    let dst = new_test_heap_entry(&host, 8);
    let views = make_texture_views(&*host, 2);
    let [old, new] = [views[0], views[1]].map(Descriptor::Texture);
    let write = |descriptor| {
        host.write_descriptors(src.host_heap_id().unwrap(), 0, &[descriptor])
            .expect("write");
    };
    write(old);
    src.set_slot_tracked(0, CpuDescriptorSlot::Shader(old));
    let chunks = [DescriptorCopyChunk {
        dst_entry: Arc::clone(&dst),
        dst_slot: 0,
        src_entry: Arc::clone(&src),
        src_slot: 0,
        count: 1,
    }];
    std::thread::scope(|scope| {
        // As every writer does: the host first, the mirror after it.
        let held = src.order.some(std::iter::once(0));
        write(new);
        let copy = scope.spawn(|| {
            copy_host_descriptor_chunks(&*host, &registry, DeviceOrigin::Windows, &chunks, 1)
        });
        std::thread::sleep(std::time::Duration::from_millis(50));
        src.set_slot_tracked(0, CpuDescriptorSlot::Shader(new));
        drop(held);
        assert!(copy.join().expect("copy"));
    });
    assert_eq!(dst.slots.read().unwrap()[0], CpuDescriptorSlot::Shader(new));
}

#[test]
fn address_index_resolves_many_heaps_rejects_overlaps_and_stays_in_lockstep_on_remove() {
    let registry = DescriptorRegistry::new();
    let mut owned: Vec<(u32, usize, Arc<HeapEntry>)> = Vec::new();
    for _ in 0..4 {
        let entry = make_owned_entry_no_host(6);
        let base = entry.cpu_base();
        let id = registry
            .try_insert(Arc::clone(&entry))
            .expect("insert owned");
        owned.push((id, base, entry));
    }
    // Choose a synthetic placed range well away from any live Rust heap allocation.
    let start_addr = [0x1000_0000usize, 0x5000_0000usize, 0x9000_0000usize]
        .into_iter()
        .find(|&candidate| {
            owned.iter().all(|&(_, base, _)| {
                base.saturating_add(6 * DESCRIPTOR_HANDLE_INCREMENT) <= candidate
                    || base >= candidate + 0x0010_0000
            })
        })
        .expect("disjoint synthetic base");
    let mut placed: Vec<(u32, usize, u32, Arc<HeapEntry>)> = Vec::new();
    // Mix adjacent heaps (even/odd pairs) and spaced heaps across 256 placed heaps.
    let mut cursor = start_addr;
    for i in 0..256usize {
        let count = if i.is_multiple_of(3) { 8u32 } else { 4u32 };
        let byte_len = count as usize * DESCRIPTOR_HANDLE_INCREMENT;
        let entry = make_placed_entry_no_host(count, cursor);
        let id = registry
            .try_insert(Arc::clone(&entry))
            .expect("insert placed");
        placed.push((id, cursor, count, entry));
        cursor += byte_len;
        if !i.is_multiple_of(2) {
            // Leave a 64-byte gap after every pair.
            cursor += 2 * DESCRIPTOR_HANDLE_INCREMENT;
        }
    }
    assert_eq!(registry.heaps.read().unwrap().by_base_len(), 260);

    // Every placed and owned heap resolves first, middle, and last slot accurately.
    for &(id, base, count, ref entry) in &placed {
        for slot in [0, count / 2, count - 1] {
            let ptr = base + slot as usize * DESCRIPTOR_HANDLE_INCREMENT;
            let resolved = registry
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr })
                .expect("placed slot resolves");
            assert_eq!((resolved.heap_id, resolved.slot), (id, slot));
            assert!(Arc::ptr_eq(&resolved.entry, entry));
        }
        // Misaligned pointer inside the heap fails.
        assert!(
            registry
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + 16 })
                .is_none()
        );
    }
    for &(id, base, ref entry) in &owned {
        let resolved = registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: base + 5 * DESCRIPTOR_HANDLE_INCREMENT,
            })
            .expect("owned slot resolves");
        assert_eq!((resolved.heap_id, resolved.slot), (id, 5));
        assert!(Arc::ptr_eq(&resolved.entry, entry));
    }

    // Address before the first heap, inside gaps, and past the last heap all fail.
    assert!(
        registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start_addr - DESCRIPTOR_HANDLE_INCREMENT,
            })
            .is_none()
    );
    let gap_addr = placed[1].1 + placed[1].2 as usize * DESCRIPTOR_HANDLE_INCREMENT;
    assert!(
        registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: gap_addr })
            .is_none()
    );
    assert!(registry.cpu_range_available(gap_addr, 2 * DESCRIPTOR_HANDLE_INCREMENT));
    assert!(!registry.cpu_range_available(gap_addr, 3 * DESCRIPTOR_HANDLE_INCREMENT));
    assert!(!registry.cpu_range_available(placed[50].1 + 32, 64));
    assert_eq!(
        registry
            .try_insert(make_placed_entry_no_host(4, placed[50].1 - 32))
            .err(),
        Some(RegistryInsertError::RangeConflict)
    );

    // Removing every even placed heap keeps `by_base` in lockstep with `by_id`.
    for (idx, &(id, _, _, _)) in placed.iter().enumerate() {
        if idx.is_multiple_of(2) {
            registry.remove(id);
        }
    }
    assert_eq!(registry.heaps.read().unwrap().by_base_len(), 260 - 128);
    for (idx, &(id, base, count, _)) in placed.iter().enumerate() {
        let got = registry.resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base });
        if idx.is_multiple_of(2) {
            assert!(got.is_none(), "removed heap {id} must not resolve");
            assert!(
                registry.cpu_range_available(base, count as usize * DESCRIPTOR_HANDLE_INCREMENT)
            );
        } else {
            assert_eq!(got.expect("surviving heap").heap_id, id);
        }
    }
}
