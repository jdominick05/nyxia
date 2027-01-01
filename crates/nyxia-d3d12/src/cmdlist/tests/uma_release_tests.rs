//! An import that a memory call of the guest asks for goes only when no work can read it.

use std::time::Duration;

use super::*;
use crate::cmdlist::uma::ShadowEvictTarget;
use crate::exports::{
    GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, PinReleaseScope,
    VirtualAllocationQueryCallback,
};
use crate::resource::{DeferredBufferReaper, DeviceTimeline};

const ALIGN: usize = 64 * 1024;

struct Pin(Arc<AtomicUsize>);
impl Drop for Pin {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}
impl GuestMemoryPin for Pin {}

struct Pinner(Arc<AtomicUsize>);
impl Pinner {
    fn pin(&self) -> Option<Box<dyn GuestMemoryPin>> {
        self.0.fetch_add(1, Ordering::AcqRel);
        Some(Box::new(Pin(Arc::clone(&self.0))))
    }
}
impl GuestMemoryPinner for Pinner {
    fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        self.pin()
    }
    fn pin_writable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        self.pin()
    }
}

/// An importer holding one import over a physical page.
struct Imported {
    host: Arc<ReplayTestHost>,
    timeline: Arc<DeviceTimeline>,
    uma: Arc<UmaAutoImporter>,
    pins: Arc<AtomicUsize>,
    page: u64,
    _backing: Vec<u8>,
}

fn imported() -> Imported {
    let backing = vec![0u8; 2 * ALIGN];
    let page = (backing.as_ptr() as usize).next_multiple_of(ALIGN);
    let query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        (page..page + ALIGN)
            .contains(&addr)
            .then_some(GuestVirtualAllocation {
                allocation_base: page,
                allocation_size: ALIGN,
                region_base: page,
                region_size: ALIGN,
                committed: true,
                protection: 0x04,
                is_physical: true,
            })
    });
    let host = Arc::new(ReplayTestHost::new());
    *host.import_align.lock().unwrap() = Some(ALIGN as u64);
    let gpu: Arc<dyn HostGpu> = host.clone();
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let pins = Arc::new(AtomicUsize::new(0));
    let uma = Arc::new(
        UmaAutoImporter::new(
            gpu,
            Arc::new(BufferAddressRegistry::default()),
            Some(query),
            Some(Arc::new(Pinner(Arc::clone(&pins)))),
            true,
        )
        .with_device_timeline(Arc::clone(&timeline))
        .with_deferred_buffer_reaper(reaper),
    );
    uma.resolve_or_auto_import_buffer(page as u64 + 64, 128)
        .expect("import of the physical page");
    assert_eq!(pins.load(Ordering::Acquire), 1);
    Imported {
        host,
        timeline,
        uma,
        pins,
        page: page as u64,
        _backing: backing,
    }
}

#[test]
fn an_import_that_an_open_list_may_use_keeps_its_pin() {
    let it = imported();
    let release = it.uma.pin_releaser();
    let ranges = [(it.page, it.page + ALIGN as u64)];
    let list = it.timeline.pin_recording_epoch();
    let destroyed = it.host.destroyed_buffers.load(Ordering::Relaxed);
    assert_eq!(
        release(&ranges, PinReleaseScope::PhysicalOnly),
        vec![(it.page, ALIGN as u64)]
    );
    assert_eq!(it.pins.load(Ordering::Acquire), 1);
    assert_eq!(it.host.destroyed_buffers.load(Ordering::Relaxed), destroyed);
    it.timeline.release_recording_epoch(list);
    // The next attempt of the call frees it.
    assert!(release(&ranges, PinReleaseScope::PhysicalOnly).is_empty());
    assert_eq!(it.pins.load(Ordering::Acquire), 0);
    assert_eq!(
        it.host.destroyed_buffers.load(Ordering::Relaxed),
        destroyed + 1
    );
}

#[test]
fn an_import_that_submitted_work_reads_is_waited_for() {
    let it = imported();
    let release = it.uma.pin_releaser();
    let gpu: Arc<dyn HostGpu> = it.host.clone();
    let fence = gpu.create_fence(0).expect("fence");
    let queue = Arc::new(crate::queue::ScratchBufferReaper::new(gpu, fence));
    it.timeline.register_queue(&queue);
    queue.record_submitted(1);
    let destroyed = it.host.destroyed_buffers.load(Ordering::Relaxed);
    let (host, pins) = (Arc::clone(&it.host), Arc::clone(&it.pins));
    let work = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        // The work is still running: nothing has been taken from it.
        assert_eq!(pins.load(Ordering::Acquire), 1);
        assert_eq!(host.destroyed_buffers.load(Ordering::Relaxed), destroyed);
        host.inner.signal_fence(fence, 1).expect("signal");
    });
    let found = release(
        &[(it.page, it.page + ALIGN as u64)],
        PinReleaseScope::PhysicalOnly,
    );
    assert_eq!(found, vec![(it.page, ALIGN as u64)]);
    assert_eq!(it.pins.load(Ordering::Acquire), 0);
    assert_eq!(
        it.host.destroyed_buffers.load(Ordering::Relaxed),
        destroyed + 1
    );
    work.join().unwrap();
}

#[test]
fn shadow_evict_hook_runs_after_importer_lock_is_released() {
    struct ReentrantEvictHook {
        uma: Arc<UmaAutoImporter>,
        releaser: crate::exports::PinReleaser,
        range: (u64, u64),
        calls: AtomicUsize,
    }

    impl ShadowEvictTarget for ReentrantEvictHook {
        fn evict_slab(&self, _slab_id: BufferId) {
            self.calls.fetch_add(1, Ordering::AcqRel);
            // `imported_regions` must already be unlocked so a shadow-evict -> reaper ->
            // `GuestAllocation::free` -> title `XMemFree` hook -> `XMemMapPhysicalPages` chain
            // cannot self-deadlock on the importer's mutex.
            assert!(
                self.uma.imported_regions.try_lock().is_ok(),
                "imported_regions must not be held while notifying shadow eviction"
            );
            assert!((self.releaser)(&[self.range], PinReleaseScope::PhysicalOnly).is_empty());
        }
    }

    let it = imported();
    let range = (it.page, it.page + ALIGN as u64);
    let release = it.uma.pin_releaser();
    let hook = Arc::new(ReentrantEvictHook {
        uma: Arc::clone(&it.uma),
        releaser: Arc::clone(&release),
        range,
        calls: AtomicUsize::new(0),
    });
    let weak_hook: std::sync::Weak<dyn ShadowEvictTarget> =
        Arc::downgrade(&hook) as std::sync::Weak<dyn ShadowEvictTarget>;
    it.uma.buffer_addrs().attach_shadow_evict_hook(weak_hook);

    let destroyed = it.host.destroyed_buffers.load(Ordering::Relaxed);
    assert_eq!(
        release(&[range], PinReleaseScope::PhysicalOnly),
        vec![(it.page, ALIGN as u64)]
    );
    assert_eq!(hook.calls.load(Ordering::Acquire), 1);
    assert_eq!(it.pins.load(Ordering::Acquire), 0);
    assert_eq!(
        it.host.destroyed_buffers.load(Ordering::Relaxed),
        destroyed + 1
    );
}

#[test]
fn concurrent_releases_count_the_import_once_and_destroy_once() {
    let it = imported();
    let range = (it.page, it.page + ALIGN as u64);
    let release_a = it.uma.pin_releaser();
    let release_b = it.uma.pin_releaser();
    let destroyed = it.host.destroyed_buffers.load(Ordering::Relaxed);
    let barrier = nyxia_os::test_wait::BoundedBarrier::new(2);

    let (found_a, found_b) = std::thread::scope(|s| {
        let _abort = barrier.abort_guard();
        let b1 = Arc::clone(&barrier);
        let t1 = s.spawn(move || {
            b1.wait("concurrent release A");
            release_a(&[range], PinReleaseScope::PhysicalOnly)
        });
        let b2 = Arc::clone(&barrier);
        let t2 = s.spawn(move || {
            b2.wait("concurrent release B");
            release_b(&[range], PinReleaseScope::PhysicalOnly)
        });
        (t1.join().unwrap(), t2.join().unwrap())
    });

    let mut combined = found_a;
    combined.extend(found_b);
    assert_eq!(combined, vec![(it.page, ALIGN as u64)]);
    assert_eq!(it.pins.load(Ordering::Acquire), 0);
    assert_eq!(
        it.host.destroyed_buffers.load(Ordering::Relaxed),
        destroyed + 1
    );
}

#[test]
fn a_reimported_slab_between_eviction_and_change_is_evicted_again() {
    let it = imported();
    let release = it.uma.pin_releaser();
    let range = (it.page, it.page + ALIGN as u64);
    let imports_before = it.host.import_attempts.load(Ordering::Relaxed);
    let destroyed_before = it.host.destroyed_buffers.load(Ordering::Relaxed);

    assert_eq!(
        release(&[range], PinReleaseScope::PhysicalOnly),
        vec![(it.page, ALIGN as u64)]
    );
    assert_eq!(it.pins.load(Ordering::Acquire), 0);
    assert_eq!(
        it.host.destroyed_buffers.load(Ordering::Relaxed),
        destroyed_before + 1
    );

    // Another thread imports the same page again before the remapping call takes the kernel lock.
    it.uma
        .resolve_or_auto_import_buffer(it.page + 64, 128)
        .expect("re-import of the physical page");
    assert_eq!(
        it.host.import_attempts.load(Ordering::Relaxed),
        imports_before + 1
    );
    assert_eq!(it.pins.load(Ordering::Acquire), 1);

    // The next retry evicts the fresh import too.
    assert_eq!(
        release(&[range], PinReleaseScope::PhysicalOnly),
        vec![(it.page, ALIGN as u64)]
    );
    assert_eq!(it.pins.load(Ordering::Acquire), 0);
    assert_eq!(
        it.host.destroyed_buffers.load(Ordering::Relaxed),
        destroyed_before + 2
    );
}

#[test]
fn eviction_without_quiescence_leaks_pin_and_skips_destroy() {
    let backing = vec![0u8; 2 * ALIGN];
    let page = (backing.as_ptr() as usize).next_multiple_of(ALIGN);
    let query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        (page..page + ALIGN)
            .contains(&addr)
            .then_some(GuestVirtualAllocation {
                allocation_base: page,
                allocation_size: ALIGN,
                region_base: page,
                region_size: ALIGN,
                committed: true,
                protection: 0x04,
                is_physical: true,
            })
    });
    let host = Arc::new(ReplayTestHost::new());
    *host.import_align.lock().unwrap() = Some(ALIGN as u64);
    let gpu: Arc<dyn HostGpu> = host.clone();
    let pins = Arc::new(AtomicUsize::new(0));
    let uma = Arc::new(UmaAutoImporter::new(
        gpu,
        Arc::new(BufferAddressRegistry::default()),
        Some(query),
        Some(Arc::new(Pinner(Arc::clone(&pins)))),
        true,
    ));
    uma.resolve_or_auto_import_buffer(page as u64 + 64, 128)
        .expect("import");
    assert_eq!(pins.load(Ordering::Acquire), 1);

    let destroyed = host.destroyed_buffers.load(Ordering::Relaxed);
    host.fail_wait_idle.store(true, Ordering::Release);
    let release = uma.pin_releaser();
    let range = (page as u64, (page + ALIGN) as u64);
    assert_eq!(
        release(&[range], PinReleaseScope::PhysicalOnly),
        vec![(page as u64, ALIGN as u64)]
    );
    // Quiescence failed: the host buffer is not destroyed and the pin stays leaked so no page is
    // taken from under GPU work.
    assert_eq!(pins.load(Ordering::Acquire), 1);
    assert_eq!(host.destroyed_buffers.load(Ordering::Relaxed), destroyed);
}

#[test]
fn weak_pin_releaser_expires_when_device_and_importer_drop() {
    use crate::device::DeviceOrigin;
    use crate::dxgi::FrameSink;
    use crate::exports::{
        D3D12RuntimeContext, WeakPinReleaser, XboxPageMappingOp, XboxVirtualMemoryMapper,
        create_runtime_device,
    };

    struct RecordingMapper {
        releasers: Mutex<Vec<WeakPinReleaser>>,
    }

    impl XboxVirtualMemoryMapper for RecordingMapper {
        fn register_pin_releaser(&self, releaser: WeakPinReleaser) {
            self.releasers
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(releaser);
        }

        fn apply_page_mappings(&self, _ops: &[XboxPageMappingOp]) -> bool {
            true
        }
    }

    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let sink = Arc::new(FrameSink::new());
    let mapper = Arc::new(RecordingMapper {
        releasers: Mutex::new(Vec::new()),
    });
    let ctx = D3D12RuntimeContext::new(host, sink, None)
        .with_xbox_virtual_memory_mapper(Arc::clone(&mapper) as Arc<dyn XboxVirtualMemoryMapper>);

    let dev1 = create_runtime_device(&ctx, DeviceOrigin::Xbox);
    let dev2 = create_runtime_device(&ctx, DeviceOrigin::Xbox);
    {
        let list = mapper.releasers.lock().unwrap();
        assert_eq!(list.len(), 2);
        assert!(list[0].upgrade().is_some());
        assert!(list[1].upgrade().is_some());
    }

    // Dropping the first device (for example after a failed QueryInterface) drops its importer
    // and expires its weak pin releaser immediately (no Arc cycle).
    drop(dev1);
    {
        let list = mapper.releasers.lock().unwrap();
        assert!(
            list[0].upgrade().is_none(),
            "dropped device's weak pin releaser must expire"
        );
        assert!(
            list[1].upgrade().is_some(),
            "live device's weak pin releaser must stay alive"
        );
    }

    drop(dev2);
    let list = mapper.releasers.lock().unwrap();
    assert!(list[1].upgrade().is_none());
}

#[test]
fn pin_releaser_physical_only_keeps_non_physical_slab_and_all_evicts_it() {
    let backing = vec![0u8; 2 * ALIGN];
    let page = (backing.as_ptr() as usize).next_multiple_of(ALIGN);
    let query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        (page..page + ALIGN)
            .contains(&addr)
            .then_some(GuestVirtualAllocation {
                allocation_base: page,
                allocation_size: ALIGN,
                region_base: page,
                region_size: ALIGN,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
    });
    let host = Arc::new(ReplayTestHost::new());
    *host.import_align.lock().unwrap() = Some(ALIGN as u64);
    let gpu: Arc<dyn HostGpu> = host.clone();
    let pins = Arc::new(AtomicUsize::new(0));
    let uma = Arc::new(UmaAutoImporter::new(
        gpu,
        Arc::new(BufferAddressRegistry::default()),
        Some(query),
        Some(Arc::new(Pinner(Arc::clone(&pins)))),
        true,
    ));
    uma.resolve_or_auto_import_buffer(page as u64 + 64, 128)
        .expect("import non-physical page");
    assert_eq!(pins.load(Ordering::Acquire), 1);

    let release = uma.pin_releaser();
    let range = (page as u64, (page + ALIGN) as u64);
    let destroyed = host.destroyed_buffers.load(Ordering::Relaxed);

    // Physical-only eviction (used by `change_physical` / `UpdatePageMappingsX`) keeps it.
    assert!(release(&[range], PinReleaseScope::PhysicalOnly).is_empty());
    assert_eq!(uma.evict_overlapping_slabs(&[range]), 0);
    assert_eq!(pins.load(Ordering::Acquire), 1);
    assert_eq!(host.destroyed_buffers.load(Ordering::Relaxed), destroyed);

    // All-slabs eviction (used by `VirtualFree`) evicts and destroys it cleanly.
    assert_eq!(
        release(&[range], PinReleaseScope::All),
        vec![(page as u64, ALIGN as u64)]
    );
    assert_eq!(pins.load(Ordering::Acquire), 0);
    assert_eq!(
        host.destroyed_buffers.load(Ordering::Relaxed),
        destroyed + 1
    );
}
