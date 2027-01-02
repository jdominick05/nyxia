//! What the idle sweep's reads of the descriptor registry cost the threads that write
//! descriptors, with slot counts of the order a title reaches.
//!
//! Run with `cargo test --release -p nyxia-d3d12 --lib sweep_wait_cost -- --ignored
//! --nocapture`.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use gantry_host_api::HostGpu;
use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind};
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{Format, TextureDesc, TextureUsage, TextureViewDesc};

use crate::host_handle::{DeferredHostHandleReaper, OwnedDescriptorHeap};
use crate::types::{
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
};

use super::sync_bench::LargeHeapHost;
use super::*;

const SLOTS: u32 = 560_000;
const VIEWS: usize = 40_000;
const RUNS: usize = 20;

/// Run `sweep` over and over while another thread does `write`, and give the median time of the
/// one and the longest the other took.
fn measure(mut sweep: impl FnMut(), write: impl Fn() + Sync) -> (Duration, Duration, Duration) {
    let longest = |run: &mut dyn FnMut()| {
        let stop = AtomicBool::new(false);
        let worst = AtomicU64::new(0);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !stop.load(Ordering::Acquire) {
                    let started = Instant::now();
                    write();
                    worst.fetch_max(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    std::thread::sleep(Duration::from_micros(50));
                }
            });
            run();
            stop.store(true, Ordering::Release);
        });
        Duration::from_nanos(worst.into_inner())
    };
    let idle = longest(&mut || std::thread::sleep(Duration::from_millis(200)));
    let mut times = Vec::new();
    let worst = longest(&mut || {
        for _ in 0..RUNS {
            let started = Instant::now();
            sweep();
            times.push(started.elapsed());
            std::thread::sleep(Duration::from_millis(5));
        }
    });
    times.sort_unstable();
    (times[RUNS / 2], worst, idle)
}

#[test]
#[ignore]
fn sweep_wait_cost() {
    let host: Arc<dyn HostGpu> = Arc::new(LargeHeapHost {
        inner: MockHost::new(),
        hold: Mutex::default(),
        refuse: AtomicUsize::new(0),
    });
    let registry = DescriptorRegistry::new();
    let mut desc = DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, SLOTS);
    desc.shader_visible = true;
    let host_heap = host.create_descriptor_heap(&desc).expect("heap");
    let (storage, slots) = try_alloc_descriptor_heap_storage(SLOTS).expect("storage");
    let entry = Arc::new(HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: SLOTS,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: Some(Arc::new(OwnedDescriptorHeap::new(
            Arc::clone(&host),
            host_heap,
            Arc::new(DeferredHostHandleReaper::new_detached()),
        ))),
        slots: RwLock::new(slots),
        texture_view_slots: RwLock::default(),
        buffer_bda_slots: RwLock::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: vec![0; SLOTS as usize].into(),
        cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    });
    registry.try_insert(Arc::clone(&entry)).expect("insert");

    let usage = TextureUsage {
        sampled: true,
        ..TextureUsage::NONE
    };
    let new_view = || {
        let texture = host
            .create_texture(&TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, usage))
            .expect("texture");
        host.create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))
            .expect("view")
    };
    let token = |descriptor| {
        registry
            .intern_xbox_token_with_meta(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                descriptor,
                None,
                None,
            )
            .expect("token")
    };
    let views: Vec<_> = (0..VIEWS).map(|_| new_view()).collect();
    let textures: Vec<_> = views
        .iter()
        .map(|&v| token(Descriptor::Texture(v)))
        .collect();
    let HeapCpuBacking::Owned(storage) = &entry.cpu_backing else {
        unreachable!("the heap owns its slots");
    };
    // Every other slot holds a texture view, the rest a buffer view that is its own token.
    for slot in 0..SLOTS {
        let words = if slot % 2 == 0 {
            let at = (slot / 2) as usize % VIEWS;
            entry.track_texture_view_slot_change(
                slot,
                CpuDescriptorSlot::Empty,
                CpuDescriptorSlot::Shader(Descriptor::Texture(views[at])),
            );
            textures[at]
        } else {
            token(Descriptor::Buffer(BufferView::raw(
                0x1000 + 256 * u64::from(slot),
                256,
            )))
        };
        storage.get(slot as usize).expect("slot").write_words(words);
    }

    let report = |name: &str, (sweep, worst, idle): (Duration, Duration, Duration)| {
        println!(
            "{name}: {:.2} ms; a writer waited at most {:.2} ms ({:.2} ms with no sweep)",
            sweep.as_secs_f64() * 1e3,
            worst.as_secs_f64() * 1e3,
            idle.as_secs_f64() * 1e3
        );
    };
    let mut found = 0;
    report(
        "tokens, as a new texture view takes it",
        measure(
            || found = registry.texture_views_held_by_tokens().len(),
            || drop(registry.tokens.write()),
        ),
    );
    assert_eq!(found, VIEWS);
    report(
        "texture_view_slots, as a descriptor write takes it",
        measure(
            || found = registry.texture_views_in_slots().len(),
            || drop(entry.texture_view_slots.write()),
        ),
    );
    assert_eq!(found, VIEWS);
    // Views no slot holds, a few for each run.
    let mut unbound: Vec<Vec<_>> = (0..RUNS)
        .map(|_| (0..100).map(|_| vec![new_view()]).collect())
        .collect();
    for views in unbound.iter().flatten() {
        let _ = token(Descriptor::Texture(views[0]));
    }
    report(
        "scrub gate, as a descriptor write takes it",
        measure(
            || {
                let due = unbound.pop().expect("one for each run");
                found = registry.retire_unbound_texture_views(&due).len();
            },
            || drop(registry.lock_scrub_read()),
        ),
    );
}
