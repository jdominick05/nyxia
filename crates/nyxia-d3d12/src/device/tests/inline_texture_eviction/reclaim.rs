//! CPU-only tests for giving video memory back: passes over the budget's high water mark, and the
//! reclaim and single retry of a refused creation.

use std::time::{Duration, Instant};

use gantry_host_api::TextureId;

use super::idle::{Fixture, fixture};
use super::*;
use crate::com::{E_FAIL, E_OUTOFMEMORY, IID_ID3D12HEAP, IID_ID3D12RESOURCE};
use crate::device::resources::{IDLE_AGE, resolve_xbox_texture_for_view};
use crate::device::tests::REFUSED_HEAPS;
use crate::types::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_STATE_COMMON,
};

const EACH: u64 = 1_000_000;
/// Three textures of [`EACH`] bytes are 30 bytes above 90 % of this.
const TIGHT: u64 = 3_333_333;

impl Fixture {
    /// Two textures that nothing refers to and one in a slot, all seen 20 seconds ago.
    fn two_idle_one_bound(&self) -> [TextureId; 3] {
        let ids = [self.bind(0, 0).0, self.bind(1, 1).0, self.bind(2, 2).0];
        self.overwrite(0);
        self.overwrite(1);
        self.raw.bytes_per_texture.store(EACH, Relaxed);
        let seen = Instant::now()
            .checked_sub(Duration::from_secs(20))
            .expect("uptime");
        let cache = &self.dev.state.xbox_inline_textures;
        let tracker = &self.dev.state.upload_tracker;
        assert_eq!(
            cache.evict_idle_pass(&*self.host, tracker, seen, IDLE_AGE),
            Some(0)
        );
        ids
    }

    /// Free commit out of a reserve of 1,000 bytes.
    fn set_free_commit(&self, free: u64) {
        let cache = &self.dev.state.xbox_inline_textures;
        *cache.test_commit.lock().expect("commit") = Some((free, 5_000));
    }

    /// The call after a submission; whether it started a pass, which has then finished.
    fn submitted(&self) -> bool {
        let cache = &self.dev.state.xbox_inline_textures;
        cache
            .evict_idle(&self.host, &self.dev.state.upload_tracker)
            .map(|pass| pass.join().expect("pass"))
            .is_some()
    }

    fn create_committed(&self) -> i32 {
        let heap = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let desc = make_rgba8_2d_desc(16, 16);
        let mut out = std::ptr::null_mut();
        // SAFETY: the device is live and every pointer outlives the call.
        unsafe {
            let hr = ((*self.dev.vtbl).create_committed_resource)(
                self.dev.as_void_ptr(),
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            );
            if hr == S_OK {
                drop(ComPtr::from_raw_owned(out.cast::<ID3D12Resource>()));
            }
            hr
        }
    }
}

#[test]
fn a_refused_heap_is_tried_twice_and_answers_out_of_memory() {
    let f = fixture();
    let desc = D3D12_HEAP_DESC {
        size_in_bytes: 65536,
        properties: D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        alignment: 0,
        flags: D3D12_HEAP_FLAG_NONE,
    };
    let mut out = std::ptr::null_mut();
    REFUSED_HEAPS.set(Some(0));
    // SAFETY: the device is live and every pointer outlives the call.
    let hr = unsafe {
        ((*f.dev.vtbl).create_heap)(f.dev.as_void_ptr(), &desc, &IID_ID3D12HEAP, &mut out)
    };
    assert_eq!(hr, E_OUTOFMEMORY);
    assert_eq!(REFUSED_HEAPS.replace(None), Some(2));
}

#[test]
fn under_the_mark_no_pass_is_started_early() {
    let f = fixture();
    f.two_idle_one_bound();
    f.raw.budget.store(10 * EACH, Relaxed);
    assert!(!f.submitted());
    assert!(f.raw.destroyed_textures().is_empty());
}

#[test]
fn over_the_mark_a_pass_starts_at_once_and_takes_only_what_is_above() {
    let f = fixture();
    let [first, second, bound] = f.two_idle_one_bound();
    f.raw.budget.store(TIGHT, Relaxed);
    assert!(f.submitted(), "not due for seconds, but over the mark");
    let destroyed = f.raw.destroyed_textures();
    assert_eq!(destroyed.len(), 1, "30 bytes above: one texture will do");
    assert!(destroyed[0] == first || destroyed[0] == second);
    assert_ne!(destroyed[0], bound);
}

#[test]
fn a_budget_pass_just_made_leaves_the_forced_pass_of_a_refused_creation() {
    let f = fixture();
    let (old, _) = f.bind(0, 0);
    let (young, _) = f.bind(1, 1);
    f.bind(2, 2);
    f.raw.bytes_per_texture.store(EACH, Relaxed);
    let cache = &f.dev.state.xbox_inline_textures;
    let tracker = &f.dev.state.upload_tracker;
    let now = Instant::now();
    // `old` has been idle for longer than a pass over the mark asks, `young` for less.
    for (slot, idle) in [(0, 20), (1, 2)] {
        f.overwrite(slot);
        let seen = now.checked_sub(Duration::from_secs(idle)).expect("uptime");
        assert_eq!(
            cache.evict_idle_pass(&*f.host, tracker, seen, IDLE_AGE),
            Some(0)
        );
    }
    f.raw.budget.store(TIGHT, Relaxed);
    assert!(f.submitted());
    assert_eq!(f.raw.destroyed_textures(), [old]);

    f.raw.texture_limit.store(2, Relaxed);
    assert_eq!(f.create_committed(), S_OK);
    assert_eq!(f.raw.destroyed_textures(), [old, young]);
}

#[test]
fn no_second_pass_is_started_while_one_waits() {
    let f = fixture();
    let cache = &f.dev.state.xbox_inline_textures;
    let start = || {
        cache.make_idle_pass_due();
        cache.evict_idle(&f.host, &f.dev.state.upload_tracker)
    };
    let held = cache.hold_passes();
    let first = start().expect("a pass is due");
    assert!(start().is_none(), "one waits already");
    drop(held);
    first.join().expect("pass");
    start().expect("due again").join().expect("pass");
}

#[test]
fn a_view_refused_for_another_reason_than_memory_is_tried_once() {
    let f = fixture();
    f.bind(0, 0);
    f.overwrite(0);
    let cache = &f.dev.state.xbox_inline_textures;
    let tracker = &f.dev.state.upload_tracker;
    assert_eq!(
        cache.evict_idle_pass(&*f.host, tracker, Instant::now(), IDLE_AGE),
        Some(0)
    );
    f.raw.invalid_creates.store(true, Relaxed);
    let calls = f.raw.create_calls.load(Relaxed);

    let (_in_use, result) = resolve_xbox_texture_for_view(
        &f.dev.state,
        &make_linear_rgba8_2d_desc(16, 16),
        f.buffers[1].as_ptr() as u64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    );
    assert_eq!(result.err(), Some("host-create-failed"));
    assert_eq!(f.raw.create_calls.load(Relaxed) - calls, 1);
    assert!(f.raw.destroyed_textures().is_empty());
    assert_eq!(cache.create_failure_count(), 1);
}

#[test]
fn free_space_in_the_hosts_blocks_is_not_in_use() {
    let f = fixture();
    f.two_idle_one_bound();
    f.raw.budget.store(TIGHT, Relaxed);
    f.raw.free_in_blocks.store(30, Relaxed);
    assert!(!f.submitted());
}

#[test]
fn short_of_commit_a_pass_starts_without_a_video_memory_budget() {
    let enough = fixture();
    enough.two_idle_one_bound();
    enough.set_free_commit(1_000);
    assert!(!enough.submitted());

    let f = fixture();
    let [first, second, bound] = f.two_idle_one_bound();
    f.set_free_commit(970);
    assert!(f.submitted(), "30 bytes are missing from the reserve");
    let destroyed = f.raw.destroyed_textures();
    assert_eq!(destroyed.len(), 1, "one texture will do");
    assert!(destroyed[0] == first || destroyed[0] == second);
    assert_ne!(destroyed[0], bound);
}

#[test]
fn free_space_in_the_hosts_blocks_covers_only_half_of_the_commit_reserve() {
    for (free, evicted) in [(500, 0), (499, 1)] {
        let f = fixture();
        f.two_idle_one_bound();
        f.raw.free_in_blocks.store(1 << 40, Relaxed);
        f.set_free_commit(free);
        assert_eq!(f.submitted(), evicted > 0);
        assert_eq!(f.raw.destroyed_textures().len(), evicted);
    }
}

#[test]
fn over_the_mark_with_nothing_to_evict_destroys_nothing() {
    let f = fixture();
    for slot in 0..3 {
        f.bind(slot, slot as u32);
    }
    f.raw.bytes_per_texture.store(EACH, Relaxed);
    f.raw.budget.store(TIGHT, Relaxed);
    assert!(f.submitted());
    assert!(f.raw.destroyed_textures().is_empty());
}

#[test]
fn a_refused_committed_texture_is_created_after_a_reclaim() {
    let f = fixture();
    let (idle, _) = f.bind(0, 0);
    f.bind(1, 1);
    f.overwrite(0);
    let cache = &f.dev.state.xbox_inline_textures;
    let tracker = &f.dev.state.upload_tracker;
    assert_eq!(
        cache.evict_idle_pass(&*f.host, tracker, Instant::now(), IDLE_AGE),
        Some(0)
    );
    f.raw.texture_limit.store(2, Relaxed);
    let calls = f.raw.create_calls.load(Relaxed);

    assert_eq!(f.create_committed(), S_OK);
    assert_eq!(f.raw.create_calls.load(Relaxed) - calls, 2);
    assert_eq!(f.raw.destroyed_textures()[0], idle);
}

#[test]
fn a_refusal_that_a_reclaim_cannot_help_is_tried_twice_and_reported() {
    let f = fixture();
    f.bind(0, 0);
    f.bind(1, 1);
    f.raw.texture_limit.store(2, Relaxed);
    let calls = f.raw.create_calls.load(Relaxed);

    // This entry point answers `E_FAIL` for any refusal of the host.
    assert_eq!(f.create_committed(), E_FAIL);
    assert_eq!(f.raw.create_calls.load(Relaxed) - calls, 2);
    assert!(f.raw.destroyed_textures().is_empty());
}

#[test]
fn view_slot_pressure_boundary_triggers_only_above_high_water() {
    let f = fixture();
    let [first, second, bound] = f.two_idle_one_bound();
    let live = f.raw.live_image_views.load(Relaxed);
    // At the high-water mark (40,000), byte overshoot is 0 and no pass starts early.
    f.raw.base_live_image_views.store(40_000 - live, Relaxed);
    assert!(!f.submitted());
    assert!(f.raw.destroyed_textures().is_empty());

    // One view over the mark (40,001) triggers a pressured pass even with zero byte overshoot and
    // reclaims only the single unbound texture needed to return to 40,000.
    f.raw.base_live_image_views.store(40_001 - live, Relaxed);
    // Wait out CHECK_INTERVAL (250 ms) set by the previous check so budget_asks runs again without
    // making the regular idle timer due.
    std::thread::sleep(Duration::from_millis(260));
    assert!(f.submitted(), "view overshoot should trigger early pass");
    let destroyed = f.raw.destroyed_textures();
    assert_eq!(destroyed.len(), 1, "1 view above: one texture suffices");
    assert!(destroyed[0] == first || destroyed[0] == second);
    assert_ne!(destroyed[0], bound);
    assert_eq!(
        f.raw.memory_stats().unwrap().live_image_views,
        40_000,
        "reaped view drops live_image_views back to the high-water mark"
    );
}

#[test]
fn view_slot_pressure_preserves_two_pass_safety_invariant() {
    let f = fixture();
    let (_tex, _view) = f.bind(0, 0);
    f.overwrite(0);
    let live = f.raw.live_image_views.load(Relaxed);
    f.raw.base_live_image_views.store(40_010 - live, Relaxed);

    // Pass 1 sees the newly unbound texture for the first time and must only start unbound_since.
    assert!(f.submitted());
    assert!(f.raw.destroyed_textures().is_empty());
}

#[test]
fn view_slot_pressure_never_evicts_bound_or_token_held_textures() {
    let f = fixture();
    let (bound, _) = f.bind(0, 0);
    let (token_held, _) = f.bind(1, 1);
    let (unbound, unbound_view) = f.bind(2, 2);
    // Raw-copy texture 1's token into slot 3 before overwriting slot 1.
    f.copy_slot_token(1, 3);
    f.overwrite(1);
    f.overwrite(2);
    let seen = Instant::now()
        .checked_sub(Duration::from_secs(2))
        .expect("uptime");
    let cache = &f.dev.state.xbox_inline_textures;
    let tracker = &f.dev.state.upload_tracker;
    assert_eq!(
        cache.evict_idle_pass(&*f.host, tracker, seen, IDLE_AGE),
        Some(0)
    );
    let live = f.raw.live_image_views.load(Relaxed);
    f.raw.base_live_image_views.store(40_010 - live, Relaxed);

    assert!(f.submitted());
    assert_eq!(f.raw.destroyed_textures(), [unbound]);
    assert_eq!(f.raw.destroyed_views(), [unbound_view]);
    assert!(!f.raw.destroyed_textures().contains(&bound));
    assert!(!f.raw.destroyed_textures().contains(&token_held));
}

#[test]
fn pending_retired_views_suppress_over_eviction_and_reap_before_replanning() {
    let f = fixture();
    let [first, second, bound] = f.two_idle_one_bound();
    let live = f.raw.live_image_views.load(Relaxed);
    f.raw.base_live_image_views.store(40_001 - live, Relaxed);

    let cache = &f.dev.state.xbox_inline_textures;
    let tracker = &f.dev.state.upload_tracker;
    // Pin an open recording epoch so the first retired texture stays pending (cannot be reaped).
    let epoch = f.dev.state.device_timeline.pin_recording_epoch();
    cache.timed_pass(&*f.host, tracker);
    assert_eq!(cache.pending_retire_count(), 1);
    assert_eq!(cache.live_entry_count(), 2);
    assert!(f.raw.destroyed_textures().is_empty());

    // A second pass while the 1 retired view is still pending must not evict the other unbound
    // texture because leaving_views == 1 covers overshoot.views == 1.
    cache.timed_pass(&*f.host, tracker);
    assert_eq!(cache.pending_retire_count(), 1);
    assert_eq!(cache.live_entry_count(), 2);
    assert!(f.raw.destroyed_textures().is_empty());

    // Once the GPU epoch finishes, timed_pass reaps the pending texture first, bringing
    // live_image_views down to 40,000, so the second unbound texture is never evicted.
    f.dev.state.device_timeline.release_recording_epoch(epoch);
    cache.timed_pass(&*f.host, tracker);
    assert_eq!(cache.pending_retire_count(), 0);
    assert_eq!(cache.live_entry_count(), 2);
    let destroyed = f.raw.destroyed_textures();
    assert_eq!(destroyed.len(), 1);
    assert!(destroyed[0] == first || destroyed[0] == second);
    assert_ne!(destroyed[0], bound);
    assert_eq!(f.raw.memory_stats().unwrap().live_image_views, 40_000);
}
