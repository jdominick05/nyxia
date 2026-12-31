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
