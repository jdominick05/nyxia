//! CPU-only MockHost tests for the eviction of inline textures that no descriptor refers to.

use std::time::{Duration, Instant};

use gantry_host_api::device::MemoryBudgetUsage;
use nyxia_os::test_wait::{BoundedGate, DEFAULT_TIMEOUT};

use super::*;
use crate::device::descriptors::write_shader_descriptor;
use crate::device::resources::{
    IDLE_AGE, IDLE_AGE_UNDER_PRESSURE, idle_age, resolve_or_create_xbox_texture,
    resolve_xbox_texture_for_view,
};
use crate::heap::{HeapCpuBacking, HeapEntry};

const BUFFERS: usize = 4;
const LEN: usize = 4096;

pub(super) struct Fixture {
    pub(super) raw: Arc<DestroyTrackingHost>,
    pub(super) host: Arc<dyn HostGpu>,
    pub(super) dev: ComPtr<ID3D12Device>,
    pub(super) buffers: Vec<Vec<u8>>,
    heap: Arc<HeapEntry>,
}

pub(super) fn fixture() -> Fixture {
    let raw = Arc::new(DestroyTrackingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw) as Arc<dyn HostGpu>;
    let buffers: Vec<Vec<u8>> = (0..BUFFERS).map(|i| vec![0x11 + i as u8; LEN]).collect();
    let bases: Vec<usize> = buffers.iter().map(|b| b.as_ptr() as usize).collect();
    let va_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        let &base = bases.iter().find(|&&b| addr >= b && addr < b + LEN)?;
        Some(GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: LEN,
            region_base: base,
            region_size: LEN,
            committed: true,
            protection: 0x04,
            is_physical: false,
        })
    });
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        Some(va_query),
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let heap = new_test_heap_entry(&host, 4);
    let _ = dev
        .state
        .descriptors
        .insert(Arc::clone(&heap))
        .expect("insert heap");
    Fixture {
        raw,
        host,
        dev,
        buffers,
        heap,
    }
}

impl Fixture {
    pub(super) fn resolve(&self, buffer: usize, uav: bool) -> (TextureId, u64) {
        let (entry, is_inline, uploaded) = resolve_or_create_xbox_texture(
            &self.dev.state,
            &make_linear_rgba8_2d_desc(16, 16),
            self.buffers[buffer].as_ptr() as u64,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            uav,
        )
        .expect("resolve");
        assert!(is_inline);
        (entry.texture_id, uploaded)
    }

    /// What `CreateShaderResourceViewX` does: resolve, view, slot, registration.
    pub(super) fn bind(&self, buffer: usize, slot: u32) -> (TextureId, TextureViewId) {
        let (texture, _) = self.resolve(buffer, false);
        let view = make_view_for_tex(&*self.host, texture);
        assert!(write_shader_descriptor(
            &self.dev.state,
            &self.heap,
            slot,
            Descriptor::Texture(view)
        ));
        self.dev
            .state
            .xbox_inline_textures
            .register_view(texture, view);
        (texture, view)
    }

    pub(super) fn overwrite(&self, slot: u32) {
        assert!(write_shader_descriptor(
            &self.dev.state,
            &self.heap,
            slot,
            Descriptor::Buffer(BufferView::raw(0, 0))
        ));
    }

    fn pass(&self, now: Instant) -> Option<usize> {
        self.dev.state.xbox_inline_textures.evict_idle_pass(
            &*self.host,
            &self.dev.state.upload_tracker,
            now,
            IDLE_AGE,
        )
    }

    fn token_cell(&self, slot: u32) -> *mut [u64; 4] {
        let HeapCpuBacking::Owned(storage) = &self.heap.cpu_backing else {
            panic!("owned heap");
        };
        let cell = storage.get(slot as usize).expect("slot");
        std::ptr::from_ref(cell).cast_mut().cast()
    }

    /// A guest `memcpy` out of descriptor memory.
    fn read_token(&self, slot: u32) -> [u64; 4] {
        // SAFETY: the cell is a live 32-byte, 32-byte-aligned slot made of atomics.
        unsafe { self.token_cell(slot).read() }
    }

    /// A guest `memcpy` into descriptor memory, which no API call reports.
    fn write_token(&self, slot: u32, words: [u64; 4]) {
        // SAFETY: as above; no other thread uses the slot in these tests.
        unsafe { self.token_cell(slot).write(words) }
    }

    /// Raw-copy a descriptor token from `src` to `dst` outside the API.
    pub(super) fn copy_slot_token(&self, src: u32, dst: u32) {
        self.write_token(dst, self.read_token(src));
    }
}

fn after(start: Instant, seconds: u64) -> Instant {
    start + Duration::from_secs(seconds)
}

#[test]
fn idle_pass_evicts_only_unreferenced_textures_and_reloads_from_guest_memory() {
    let f = fixture();
    let (bound, _) = f.bind(0, 0);
    let (unbound, unbound_view) = f.bind(1, 1);
    let (uav, _) = f.resolve(2, true);
    f.overwrite(1);
    f.raw.take_write_calls();

    let start = Instant::now();
    assert_eq!(f.pass(start), Some(0), "first sight only starts the age");
    assert_eq!(f.pass(after(start, 30)), Some(0), "too young");
    assert_eq!(f.pass(after(start, 61)), Some(1));
    assert_eq!(f.raw.destroyed_textures(), [unbound]);
    assert_eq!(f.raw.destroyed_views(), [unbound_view]);
    assert!(!f.raw.destroyed_textures().contains(&bound));
    assert!(!f.raw.destroyed_textures().contains(&uav));
    assert!(
        f.raw.take_write_calls().is_empty(),
        "eviction writes no live descriptor heap (#1087)"
    );

    // First uploads are batched: send what is queued, so that the count below is the reload's.
    let flush = || {
        f.dev
            .state
            .upload_tracker
            .flush_first_uploads(&f.dev.state.host);
    };
    flush();
    let (again, _) = f.resolve(1, false);
    assert_ne!(again, unbound);
    let submitted = f.raw.inner.submissions();
    flush();
    assert!(
        f.raw.inner.submissions() > submitted,
        "the guest data is uploaded again"
    );
}

#[test]
fn lookup_restarts_the_idle_age() {
    let f = fixture();
    let (texture, _) = f.bind(0, 0);
    f.overwrite(0);
    let start = Instant::now();
    assert_eq!(f.pass(start), Some(0));
    assert_eq!(f.resolve(0, false).0, texture);
    assert_eq!(f.pass(after(start, 61)), Some(0));
    assert_eq!(f.pass(after(start, 122)), Some(1));
}

#[test]
fn a_scan_while_a_texture_is_in_a_slot_leaves_no_note_on_it() {
    let f = fixture();
    f.bind(0, 0);
    let first = f.dev.state.xbox_inline_textures.only_backing();
    f.bind(1, 1);
    let start = Instant::now();
    f.overwrite(1);
    assert_eq!(f.pass(start), Some(0));
    // The scan for the second texture runs while the first is in its slot.
    assert_eq!(f.pass(after(start, 5)), Some(0));
    f.overwrite(0);
    assert_eq!(f.pass(after(start, 10)), Some(0));
    assert_eq!(f.pass(after(start, 15)), Some(0));
    assert!(!first.is_referred());
}

#[test]
fn token_copied_in_descriptor_memory_keeps_its_texture() {
    let f = fixture();
    let (texture, _) = f.bind(0, 0);
    f.write_token(2, f.read_token(0));
    f.overwrite(0);
    let start = Instant::now();
    assert_eq!(f.pass(start), Some(0));
    assert_eq!(f.pass(after(start, 5)), Some(0));
    // Once a token is found to name it, later passes read descriptor memory no more for it.
    let scans = f.dev.state.xbox_inline_textures.inner_scans();
    assert_eq!(f.pass(after(start, 10)), Some(0));
    assert_eq!(f.pass(after(start, 15)), Some(0));
    assert_eq!(f.dev.state.xbox_inline_textures.inner_scans(), scans);
    assert_eq!(f.pass(after(start, 61)), Some(0));
    assert!(!f.raw.destroyed_textures().contains(&texture));

    f.write_token(2, [0; 4]);
    assert_eq!(f.pass(after(start, 62)), Some(0));
    assert_eq!(f.pass(after(start, 123)), Some(1));
    assert_eq!(f.raw.destroyed_textures(), [texture]);
}

#[test]
fn token_kept_outside_the_heaps_reads_null_after_eviction_and_is_counted() {
    let f = fixture();
    f.bind(0, 0);
    let kept = f.read_token(0);
    f.overwrite(0);
    let start = Instant::now();
    assert_eq!(f.pass(start), Some(0));
    assert_eq!(f.pass(after(start, 61)), Some(1));
    assert_eq!(f.dev.state.descriptors.idle_retired_token_reuses(), 0);

    f.write_token(3, kept);
    for _ in 0..2 {
        f.dev
            .state
            .descriptors
            .sync_heap_range(&*f.host, &f.heap, 3, 1, "test");
    }
    let slot = f.heap.slots.read().unwrap()[3];
    assert!(!matches!(
        slot,
        CpuDescriptorSlot::Shader(Descriptor::Texture(_))
    ));
    assert_eq!(f.dev.state.descriptors.idle_retired_token_reuses(), 1);
}

#[test]
fn idle_eviction_destroys_only_after_the_gpu_is_done() {
    let f = fixture();
    let (texture, _) = f.bind(0, 0);
    f.overwrite(0);
    let epoch = f.dev.state.device_timeline.pin_recording_epoch();
    let start = Instant::now();
    assert_eq!(f.pass(start), Some(0));
    assert_eq!(f.pass(after(start, 61)), Some(1));
    assert_eq!(f.dev.state.reap_retired_inline_textures(), 0);
    assert!(f.raw.destroyed_textures().is_empty());

    f.dev.state.device_timeline.release_recording_epoch(epoch);
    assert_eq!(f.dev.state.reap_retired_inline_textures(), 1);
    assert_eq!(f.raw.destroyed_textures(), [texture]);
}

#[test]
fn the_thread_of_a_pass_destroys_what_it_retired_and_submissions_leave_it_to_it() {
    let f = fixture();
    let cache = &f.dev.state.xbox_inline_textures;
    let mut textures = [f.bind(0, 0).0, f.bind(1, 1).0, f.bind(2, 2).0];
    for slot in 0..3 {
        f.overwrite(slot);
    }
    let epoch = f.dev.state.device_timeline.pin_recording_epoch();
    let start = Instant::now();
    assert_eq!(f.pass(start), Some(0));
    assert_eq!(f.pass(after(start, 61)), Some(3));

    // The GPU may still use them: the thread gives up, and submissions go on.
    cache.drain_retired(&*f.host, 0);
    assert!(f.raw.destroyed_textures().is_empty());
    assert!(!cache.draining.load(Ordering::Relaxed));

    f.dev.state.device_timeline.release_recording_epoch(epoch);
    cache.draining.store(true, Ordering::Relaxed);
    assert_eq!(f.dev.state.reap_retired_inline_textures(), 0);
    assert!(f.raw.destroyed_textures().is_empty());
    cache.draining.store(false, Ordering::Relaxed);

    cache.drain_retired(&*f.host, 2);
    assert_eq!(
        f.raw.destroyed_textures().len(),
        3,
        "a batch is not cut short"
    );
    let mut destroyed = f.raw.destroyed_textures();
    destroyed.sort_unstable_by_key(|id| id.index());
    textures.sort_unstable_by_key(|id| id.index());
    assert_eq!(destroyed, textures);
    assert!(!cache.draining.load(Ordering::Relaxed));
}

#[test]
fn drain_retired_stops_after_initial_backlog_under_churn() {
    use gantry_host_api::resource::TextureUsage;

    let f = fixture();
    let cache = Arc::clone(&f.dev.state.xbox_inline_textures);
    let desc = TextureDesc::texture_2d(
        1,
        1,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            ..TextureUsage::default()
        },
    );
    for _ in 0..65 {
        let texture = f.host.create_texture(&desc).expect("create texture");
        cache.push_armed_retired_for_test(texture);
    }
    let hook_host = Arc::clone(&f.host);
    let hook_cache = Arc::clone(&cache);
    f.raw.set_destroy_hook(Box::new(move || {
        for _ in 0..65 {
            let texture = hook_host.create_texture(&desc).expect("create churn");
            hook_cache.push_armed_retired_for_test(texture);
        }
    }));

    cache.drain_retired(&*f.host, 0);
    // Initial backlog is 65: batch 1 destroys 64 (budget 1), batch 2 destroys 64 (budget 0).
    // The remaining 2 from ongoing churn are left for a later pass or submission reap.
    assert_eq!(f.raw.destroyed_textures().len(), 128);
    assert_eq!(cache.pending_retire_count(), 2);
    assert!(!cache.draining.load(Ordering::Relaxed));
}

#[test]
fn who_needs_all_of_them_gone_waits_for_another_threads_batch() {
    let f = fixture();
    f.bind(0, 0);
    f.overwrite(0);
    let start = Instant::now();
    assert_eq!(f.pass(start), Some(0));
    let cache = Arc::clone(&f.dev.state.xbox_inline_textures);
    let epoch = f.dev.state.device_timeline.pin_recording_epoch();
    assert_eq!(f.pass(after(start, 61)), Some(1));
    f.dev.state.device_timeline.release_recording_epoch(epoch);

    let (held, holds) = std::sync::mpsc::channel();
    let batch = std::thread::spawn(move || {
        let _batch = cache.drain_guard(false).expect("free");
        held.send(()).expect("test waits");
        std::thread::sleep(Duration::from_millis(10));
    });
    holds.recv().expect("held");
    let cache = &f.dev.state.xbox_inline_textures;
    assert_eq!(cache.reap_up_to(&*f.host, 256), 0);
    assert_eq!(cache.reap_up_to(&*f.host, usize::MAX), 1);
    batch.join().expect("batch");
}

#[test]
fn pinned_textures_do_not_hide_ready_ones_from_a_reap() {
    let f = fixture();
    let cache = &f.dev.state.xbox_inline_textures;
    let timeline = &f.dev.state.device_timeline;
    let (ready, _) = f.bind(0, 0);
    f.overwrite(0);
    let first = timeline.pin_recording_epoch();
    let start = Instant::now();
    assert_eq!(f.pass(start), Some(0));
    assert_eq!(f.pass(after(start, 61)), Some(1));
    // A long command list, opened after the first texture was retired, pins the second.
    let long = timeline.pin_recording_epoch();
    let (pinned, _) = f.bind(1, 1);
    f.overwrite(1);
    assert_eq!(f.pass(after(start, 62)), Some(0));
    assert_eq!(f.pass(after(start, 123)), Some(1));
    timeline.release_recording_epoch(first);
    cache.reverse_retired_order();

    assert_eq!(cache.reap_up_to(&*f.host, 1), 1);
    assert_eq!(f.raw.destroyed_textures(), [ready]);
    timeline.release_recording_epoch(long);
    assert_eq!(cache.reap_up_to(&*f.host, 1), 1);
    assert_eq!(f.raw.destroyed_textures(), [ready, pinned]);
}

#[test]
fn idle_pass_does_nothing_while_a_view_is_being_created() {
    let f = fixture();
    f.bind(0, 0);
    f.overwrite(0);
    let start = Instant::now();
    assert_eq!(f.pass(start), Some(0));
    let in_use = f.dev.state.xbox_inline_textures.use_guard();
    assert_eq!(f.pass(after(start, 61)), None);
    drop(in_use);
    assert_eq!(f.pass(after(start, 62)), Some(1));
}

/// A descriptor write that has reached the host heap but not yet the slot mirror: the pass sees
/// the texture as unbound, and has to notice the write when it rechecks.
#[test]
fn descriptor_write_racing_an_idle_pass_keeps_its_texture() {
    let f = fixture();
    let (texture, view) = f.bind(0, 0);
    f.overwrite(0);
    let start = Instant::now();
    assert_eq!(f.pass(start), Some(0));

    let in_write = BoundedGate::new();
    let finish = BoundedGate::new();
    let in_write_hook = Arc::clone(&in_write);
    let finish_hook = Arc::clone(&finish);
    f.raw.set_write_hook(Box::new(move |_, _| {
        in_write_hook.release();
        let _ = finish_hook.wait_timeout(DEFAULT_TIMEOUT);
    }));
    f.raw.take_write_calls();
    let (state, heap, host) = (&f.dev.state, &f.heap, &f.host);
    std::thread::scope(|scope| {
        let _release_writer = finish.release_guard();
        let writer =
            scope.spawn(move || write_shader_descriptor(state, heap, 2, Descriptor::Texture(view)));
        in_write.wait("descriptor writer entered write hook");
        let pass = scope.spawn(move || {
            state.xbox_inline_textures.evict_idle_pass(
                &**host,
                &state.upload_tracker,
                after(start, 61),
                IDLE_AGE,
            )
        });
        std::thread::sleep(Duration::from_millis(200));
        assert!(
            !pass.is_finished(),
            "the pass waits for the descriptor write"
        );
        finish.release();
        assert!(writer.join().unwrap());
        assert_eq!(pass.join().unwrap(), Some(0));
    });
    assert!(!f.raw.destroyed_textures().contains(&texture));
    assert_eq!(
        f.heap.slots.read().unwrap()[2],
        CpuDescriptorSlot::Shader(Descriptor::Texture(view))
    );
    assert_eq!(f.raw.take_write_calls().len(), 1, "only the racing write");
}

#[test]
fn idle_age_shortens_under_video_memory_pressure() {
    let usage = |used| {
        Some(MemoryBudgetUsage {
            device_local_usage: used,
            device_local_budget: 1000,
        })
    };
    assert_eq!(idle_age(None), IDLE_AGE);
    assert_eq!(idle_age(usage(800)), IDLE_AGE);
    assert_eq!(idle_age(usage(801)), IDLE_AGE_UNDER_PRESSURE);
}

#[test]
fn failed_allocation_evicts_unbound_textures_and_retries_once() {
    use std::sync::atomic::Ordering;

    let f = fixture();
    let (old, _) = f.bind(0, 0);
    f.overwrite(0);
    assert_eq!(f.pass(Instant::now()), Some(0));
    let resolve = || {
        let (_in_use, result) = resolve_xbox_texture_for_view(
            &f.dev.state,
            &make_linear_rgba8_2d_desc(16, 16),
            f.buffers[1].as_ptr() as u64,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        );
        result
    };

    f.raw.fail_creates.store(1, Ordering::Relaxed);
    assert!(resolve().is_ok(), "the retry creates it");
    assert_eq!(
        f.raw.destroyed_textures(),
        [old],
        "long before the idle age"
    );
    assert_eq!(f.dev.state.xbox_inline_textures.create_failure_count(), 0);

    f.raw.fail_creates.store(2, Ordering::Relaxed);
    let (_in_use, result) = resolve_xbox_texture_for_view(
        &f.dev.state,
        &make_linear_rgba8_2d_desc(16, 16),
        f.buffers[2].as_ptr() as u64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    );
    assert_eq!(result.err(), Some("host-create-failed"));
    assert_eq!(f.dev.state.xbox_inline_textures.create_failure_count(), 1);
}

#[test]
fn a_due_pass_runs_on_its_own_thread_and_not_while_a_view_is_being_created() {
    let f = fixture();
    let cache = &f.dev.state.xbox_inline_textures;
    let tracker = &f.dev.state.upload_tracker;
    assert!(cache.evict_idle(&f.host, tracker).is_none(), "not due");
    cache.make_idle_pass_due();
    let in_use = cache.use_guard();
    assert!(cache.evict_idle(&f.host, tracker).is_none());
    drop(in_use);
    cache.make_idle_pass_due();
    let pass = cache.evict_idle(&f.host, tracker).expect("due");
    pass.join().expect("pass thread");
}

#[test]
fn routine_reap_respects_time_budget_and_cap_while_unbounded_drains_all() {
    let f = fixture();
    let cache = &f.dev.state.xbox_inline_textures;
    let timeline = &f.dev.state.device_timeline;
    let start = Instant::now();
    for i in 0..4 {
        f.bind(i, i as u32);
        f.overwrite(i as u32);
    }
    assert_eq!(f.pass(start), Some(0));
    // Pin an open recording epoch during `f.pass` so its internal drain leaves all 4 textures armed
    // until our budgeted reap calls run.
    let epoch = timeline.pin_recording_epoch();
    assert_eq!(f.pass(after(start, 61)), Some(4));
    assert_eq!(f.raw.destroyed_textures().len(), 0);
    timeline.release_recording_epoch(epoch);

    // Expired deadline still guarantees forward progress on 1 texture and requeues the rest.
    let expired = Instant::now() - Duration::from_millis(1);
    assert_eq!(cache.reap_with_deadline_for_test(&*f.host, 32, expired), 1);
    assert_eq!(f.raw.destroyed_textures().len(), 1);
    assert_eq!(cache.reap_with_deadline_for_test(&*f.host, 32, expired), 1);
    assert_eq!(f.raw.destroyed_textures().len(), 2);

    // Unbounded pressure/shutdown drain destroys all remaining entries at once.
    assert_eq!(cache.reap_up_to(&*f.host, usize::MAX), 2);
    assert_eq!(f.raw.destroyed_textures().len(), 4);
    assert_eq!(
        crate::device::resources::InlineTextureCache::max_routine_reaped_per_call(),
        32
    );
    assert!(
        !cache.has_pending_retired_hint(),
        "empty pending queue must clear lock-free hint"
    );
}

#[test]
fn pending_retired_hint_tracks_retire_and_reap_lifecycle() {
    let f = fixture();
    let cache = &f.dev.state.xbox_inline_textures;
    assert!(!cache.has_pending_retired_hint());
    assert_eq!(cache.reap_completed(&*f.host), 0);

    let start = Instant::now();
    f.bind(0, 0);
    f.overwrite(0);
    assert_eq!(f.pass(start), Some(0));
    assert!(!cache.has_pending_retired_hint());

    let epoch = f.dev.state.device_timeline.pin_recording_epoch();
    assert_eq!(f.pass(after(start, 61)), Some(1));
    assert!(cache.has_pending_retired_hint());
    assert_eq!(cache.reap_completed(&*f.host), 0);
    assert!(cache.has_pending_retired_hint());

    f.dev.state.device_timeline.release_recording_epoch(epoch);
    assert_eq!(cache.reap_completed(&*f.host), 1);
    assert!(!cache.has_pending_retired_hint());
}
