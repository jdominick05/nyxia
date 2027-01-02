//! References to textures that are already uploaded, and the first-upload list.

use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::Format;
use gantry_host_api::resource::{ResourceState, TextureDesc, TextureUsage};

use crate::exports::{GuestVirtualAllocation, VirtualAllocationQueryCallback};
use crate::resource::{
    FIRST_UPLOAD_BATCH_TEXTURES, UploadTracker, XboxTextureGuestBacking, XboxTextureStagingReaper,
    compute_xbox_texture_layout,
};
use crate::trace::InlineTextureResidencyTelemetry;
use crate::types::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
};

struct Fixture {
    mock: Arc<MockHost>,
    host: Arc<dyn HostGpu>,
    guest: Vec<u8>,
    backing: Arc<XboxTextureGuestBacking>,
    telemetry: Arc<InlineTextureResidencyTelemetry>,
    /// Whether the guest range answers as committed and readable.
    readable: Arc<std::sync::atomic::AtomicBool>,
}

/// A tiled texture that the GPU may write and that the title never maps.
fn tiled_uav_texture() -> Fixture {
    texture_on(&Arc::new(MockHost::new()), None)
}

/// The same on `mock`, with `reaper` when it has to share one.
fn texture_on(mock: &Arc<MockHost>, reaper: Option<&Arc<XboxTextureStagingReaper>>) -> Fixture {
    let mock = Arc::clone(mock);
    let host: Arc<dyn HostGpu> = mock.clone();
    let layout = compute_xbox_texture_layout(&D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 128,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: 0x109,
        flags: D3D12_RESOURCE_FLAG_NONE,
    })
    .expect("tiled layout");
    let guest = vec![1u8; layout.total_size];
    let (base, len) = (guest.as_ptr() as usize, guest.len());
    let readable = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let committed = Arc::clone(&readable);
    let query: VirtualAllocationQueryCallback = Arc::new(move |addr| {
        (addr >= base && addr < base + len).then(|| GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: len,
            region_base: base,
            region_size: len,
            committed: committed.load(std::sync::atomic::Ordering::SeqCst),
            protection: 0x04, // PAGE_READWRITE
            is_physical: false,
        })
    });
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            128,
            128,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                copy_dest: true,
                sampled: true,
                unordered_access: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let telemetry = Arc::new(InlineTextureResidencyTelemetry::new());
    let backing = XboxTextureGuestBacking::new_with_reaper(
        base,
        layout,
        query,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Format::R8G8B8A8Unorm,
        tex_id,
        ResourceState::Common,
        reaper.map_or_else(
            || Arc::new(XboxTextureStagingReaper::new_standalone()),
            Arc::clone,
        ),
    )
    .with_telemetry(Arc::clone(&telemetry));
    let backing = Arc::new(backing);
    Fixture {
        mock,
        host,
        guest,
        backing,
        telemetry,
        readable,
    }
}

#[test]
fn unchanged_guest_bytes_are_not_uploaded_over_what_the_gpu_rendered() {
    let mut f = tiled_uav_texture();
    assert!(f.backing.upload_dirty_subresources(&f.host).unwrap() > 0);
    let (submits, detiles) = (f.mock.submissions(), f.backing.detile_count());

    // Whatever the GPU wrote into the texture since then stays: nothing is copied over it.
    assert_eq!(f.backing.upload_dirty_subresources(&f.host).unwrap(), 0);
    assert_eq!(f.mock.submissions(), submits);
    assert_eq!(f.backing.detile_count(), detiles);
    let counted = f.telemetry.snapshot();
    assert_eq!(counted.reupload_skipped, 1);
    assert!(counted.reupload_skipped_bytes > 0);
    assert!(counted.reupload_hashed_bytes >= counted.reupload_skipped_bytes);

    // New guest bytes win over the GPU's content, as they did before.
    f.guest[0] = 2;
    assert!(f.backing.upload_dirty_subresources(&f.host).unwrap() > 0);
    assert_eq!(f.mock.submissions(), submits + 1);
    assert_eq!(f.backing.upload_dirty_subresources(&f.host).unwrap(), 0);
    assert_eq!(f.mock.submissions(), submits + 1);
}

#[test]
fn a_second_reference_before_a_submission_is_compared_at_that_submission() {
    let mut f = tiled_uav_texture();
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&f.host, None);
    assert!(f.backing.upload_dirty_subresources(&f.host).unwrap() > 0);
    assert_eq!(tracker.upload_on_reference(&f.host, &f.backing), 0);
    tracker.flush_all_mapped().unwrap();
    f.guest[0] = 4;
    assert!(tracker.upload_on_reference(&f.host, &f.backing) > 0);
    let before = f.mock.submissions();
    tracker.flush_first_uploads(&f.host);
    let submits = f.mock.submissions();
    assert_eq!(submits, before + 1);

    // The title writes between two descriptors of one submission.
    f.guest[0] = 2;
    assert_eq!(tracker.upload_on_reference(&f.host, &f.backing), 0);
    assert_eq!(tracker.upload_on_reference(&f.host, &f.backing), 0);
    assert_eq!(f.mock.submissions(), submits);
    assert_eq!(f.telemetry.snapshot().reupload_deferred, 1);

    tracker.flush_all_mapped().unwrap();
    assert_eq!(f.mock.submissions(), submits + 1);

    // Nothing is left over, and the next window compares at once again.
    tracker.flush_all_mapped().unwrap();
    assert_eq!(f.mock.submissions(), submits + 1);
    f.guest[0] = 3;
    assert!(tracker.upload_on_reference(&f.host, &f.backing) > 0);
}

/// A tracker and `count` new textures on its reaper, none of them queued yet.
fn new_textures(count: usize) -> (Arc<MockHost>, Arc<dyn HostGpu>, UploadTracker, Vec<Fixture>) {
    let mock = Arc::new(MockHost::new());
    let host: Arc<dyn HostGpu> = mock.clone();
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);
    let textures = (0..count)
        .map(|_| texture_on(&mock, Some(tracker.staging_reaper())))
        .collect();
    (mock, host, tracker, textures)
}

fn queue(tracker: &UploadTracker, f: &Fixture) {
    tracker.queue_first_upload(&f.host, &f.backing, false, false);
}

#[test]
fn new_textures_go_up_in_one_submission_at_the_next_submission_of_the_title() {
    let (mock, host, tracker, textures) = new_textures(3);
    textures.iter().for_each(|f| queue(&tracker, f));
    assert_eq!(mock.submissions(), 0);
    assert!(textures.iter().all(|f| f.backing.detile_count() == 0));

    tracker.flush_all_mapped().unwrap();
    assert_eq!(mock.submissions(), 1);
    for f in &textures {
        assert_eq!(f.backing.upload_dirty_subresources(&host).unwrap(), 0);
    }
    tracker.flush_all_mapped().unwrap();
    assert_eq!(mock.submissions(), 1);
}

#[test]
fn a_full_list_goes_up_without_waiting_for_the_title() {
    let (mock, _host, tracker, textures) = new_textures(FIRST_UPLOAD_BATCH_TEXTURES + 1);
    for f in &textures[..FIRST_UPLOAD_BATCH_TEXTURES - 1] {
        queue(&tracker, f);
    }
    assert_eq!(mock.submissions(), 0);
    queue(&tracker, &textures[FIRST_UPLOAD_BATCH_TEXTURES - 1]);
    assert_eq!(mock.submissions(), 1);
    queue(&tracker, &textures[FIRST_UPLOAD_BATCH_TEXTURES]);
    assert_eq!(mock.submissions(), 1);
}

#[test]
fn a_reference_to_a_queued_texture_uploads_nothing_and_the_batch_reads_the_newest_bytes() {
    let (mock, host, tracker, mut textures) = new_textures(1);
    queue(&tracker, &textures[0]);
    textures[0].guest[0] = 2;
    assert_eq!(tracker.upload_on_reference(&host, &textures[0].backing), 0);
    assert_eq!(mock.submissions(), 0);

    tracker.flush_all_mapped().unwrap();
    assert_eq!(mock.submissions(), 1);
    // Unchanged against what the batch uploaded, so it read the write above.
    assert_eq!(
        textures[0]
            .backing
            .upload_dirty_subresources(&host)
            .unwrap(),
        0
    );
}

#[test]
fn a_texture_destroyed_or_retired_before_the_batch_is_left_out() {
    let (mock, host, tracker, textures) = new_textures(2);
    textures.iter().for_each(|f| queue(&tracker, f));
    textures[0].backing.mark_destroyed();
    assert!(textures[1].backing.destroy_host_resources(host.as_ref()));

    tracker.flush_all_mapped().unwrap();
    assert_eq!(mock.submissions(), 0);
}

#[test]
fn a_submission_waits_for_a_batch_that_another_thread_has_taken() {
    let (_mock, host, tracker, textures) = new_textures(1);
    queue(&tracker, &textures[0]);
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        let taken = tracker.staging_reaper().first_upload_order();
        let other = scope.spawn(|| {
            tracker.flush_first_uploads(&host);
            done.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(!done.load(std::sync::atomic::Ordering::SeqCst));
        drop(taken);
        other.join().unwrap();
    });
    assert!(done.load(std::sync::atomic::Ordering::SeqCst));
}

#[test]
fn a_submission_that_sees_a_queued_texture_sends_it_even_while_it_is_being_queued() {
    let (mock, host, tracker, textures) = new_textures(1);
    let gap = nyxia_os::test_wait::BoundedBarrier::new(2);
    *tracker.first_upload_gap.lock().unwrap() = Some(Arc::clone(&gap));
    std::thread::scope(|scope| {
        let _abort = gap.abort_guard();
        scope.spawn(|| queue(&tracker, &textures[0]));
        // The other thread has marked the texture and not listed it yet.
        gap.wait("first upload reached mark-to-list gap");
        let submitter = scope.spawn(|| {
            assert_eq!(tracker.upload_on_reference(&host, &textures[0].backing), 0);
            tracker.flush_first_uploads(&host);
        });
        std::thread::sleep(std::time::Duration::from_millis(50));
        gap.wait("release first upload past mark-to-list gap");
        submitter.join().unwrap();
        assert_eq!(mock.submissions(), 1);
    });
}

#[test]
fn textures_that_become_readable_after_their_descriptor_go_up_in_one_submission() {
    use std::sync::atomic::Ordering::SeqCst;

    let (mock, host, tracker, textures) = new_textures(3);
    for (index, f) in textures.iter().enumerate() {
        f.readable.store(false, SeqCst);
        // One of them is a texture the title can no longer write through the GPU.
        tracker.queue_first_upload(&f.host, &f.backing, index == 0, false);
    }
    tracker.flush_all_mapped().unwrap();
    assert_eq!(mock.submissions(), 0);

    // Referenced again while unreadable, and then readable: the further references are put
    // off to the submission, which sends all three together.
    for f in &textures {
        assert_eq!(tracker.upload_on_reference(&host, &f.backing), 0);
    }
    tracker.flush_first_uploads(&host);
    for f in &textures {
        f.readable.store(true, SeqCst);
        assert_eq!(tracker.upload_on_reference(&host, &f.backing), 0);
    }
    assert_eq!(mock.submissions(), 0);

    tracker.flush_all_mapped().unwrap();
    assert_eq!(mock.submissions(), 1);
    for f in &textures {
        assert_eq!(f.backing.upload_dirty_subresources(&host).unwrap(), 0);
    }
    assert_eq!(mock.submissions(), 1);
}

#[test]
fn a_reference_to_a_texture_never_uploaded_waits_for_the_batch() {
    let (mock, host, tracker, textures) = new_textures(3);
    for f in &textures {
        assert_eq!(tracker.upload_on_reference(&host, &f.backing), 0);
    }
    assert_eq!(mock.submissions(), 0);
    tracker.flush_first_uploads(&host);
    assert_eq!(mock.submissions(), 1);
}

#[test]
fn a_reference_that_overtakes_the_queueing_of_a_texture_reads_it_once() {
    let (mock, host, tracker, textures) = new_textures(1);
    let f = &textures[0];
    assert_eq!(tracker.upload_on_reference(&host, &f.backing), 0);
    queue(&tracker, f);

    tracker.flush_all_mapped().unwrap();
    assert_eq!(mock.submissions(), 1);
    assert_eq!(f.backing.detile_count(), 1);
}

#[test]
fn a_texture_unreadable_at_its_descriptor_is_counted_and_counted_again_when_read() {
    let (mock, _host, tracker, textures) = new_textures(1);
    let f = &textures[0];
    f.readable.store(false, std::sync::atomic::Ordering::SeqCst);
    queue(&tracker, f);
    let counted = f.telemetry.snapshot();
    assert_eq!((counted.unreadable_created, counted.readable_later), (1, 0));
    assert!(counted.unreadable_created_bytes > 0);

    // Readable by the time the batch reads it.
    f.readable.store(true, std::sync::atomic::Ordering::SeqCst);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(mock.submissions(), 1);
    let counted = f.telemetry.snapshot();
    assert_eq!(counted.readable_later, 1);
    assert_eq!(
        counted.readable_later_bytes,
        counted.unreadable_created_bytes
    );
}

#[test]
fn an_upload_that_fails_is_counted_and_fails_no_submission() {
    let mut f = tiled_uav_texture();
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&f.host, None);
    // Its first content is there, so that a reference compares before it lists.
    assert!(f.backing.upload_dirty_subresources(&f.host).unwrap() > 0);
    f.guest[0] = 2;
    // The host refuses a copy into a texture it no longer has.
    f.host.destroy_texture(f.backing.tex_id);
    let submits = f.mock.submissions();

    assert!(tracker.upload_on_reference(&f.host, &f.backing) > 0);
    assert_eq!(f.telemetry.snapshot().reupload_failed, 0);
    tracker.flush_first_uploads(&f.host);
    assert_eq!(f.telemetry.snapshot().reupload_failed, 1);

    // The comparison put off to the submission fails too, and the submission goes on.
    assert_eq!(tracker.upload_on_reference(&f.host, &f.backing), 0);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(f.telemetry.snapshot().reupload_failed, 2);
    assert_eq!(f.mock.submissions(), submits);
}

struct CountingPin;

impl crate::exports::GuestMemoryPin for CountingPin {}

struct CountingPinner {
    calls: std::sync::atomic::AtomicUsize,
}

impl CountingPinner {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            calls: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    fn take(&self) -> usize {
        self.calls.swap(0, std::sync::atomic::Ordering::AcqRel)
    }
}

impl crate::exports::GuestMemoryPinner for CountingPinner {
    fn pin_readable(
        &self,
        _addr: usize,
        _size: usize,
    ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Some(Box::new(CountingPin))
    }
}

fn non_hashing_texture(
    linear: bool,
    pinner: Arc<dyn crate::exports::GuestMemoryPinner>,
) -> Fixture {
    let mock = Arc::new(MockHost::new());
    let host: Arc<dyn HostGpu> = mock.clone();
    let layout = compute_xbox_texture_layout(&D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 128,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: if linear { 0x100 } else { 0x109 },
        flags: D3D12_RESOURCE_FLAG_NONE,
    })
    .expect("texture layout");
    let guest = vec![1u8; layout.total_size];
    let (base, len) = (guest.as_ptr() as usize, guest.len());
    let readable = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let committed = Arc::clone(&readable);
    let query: VirtualAllocationQueryCallback = Arc::new(move |addr| {
        (addr >= base && addr < base + len).then(|| GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: len,
            region_base: base,
            region_size: len,
            committed: committed.load(std::sync::atomic::Ordering::SeqCst),
            protection: 0x04, // PAGE_READWRITE
            is_physical: false,
        })
    });
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            128,
            128,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                copy_dest: true,
                sampled: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let telemetry = Arc::new(InlineTextureResidencyTelemetry::new());
    let backing = XboxTextureGuestBacking::new_with_reaper(
        base,
        layout,
        query,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Format::R8G8B8A8Unorm,
        tex_id,
        ResourceState::Common,
        Arc::new(XboxTextureStagingReaper::new_standalone()),
    )
    .with_memory_pinner(Some(pinner))
    .with_telemetry(Arc::clone(&telemetry));
    if !linear {
        backing
            .ever_mapped
            .store(true, std::sync::atomic::Ordering::Release);
    }
    let backing = Arc::new(backing);
    Fixture {
        mock,
        host,
        guest,
        backing,
        telemetry,
        readable,
    }
}

#[test]
fn non_hashing_textures_deduplicate_per_window_and_recheck_writes_at_submission() {
    for linear in [true, false] {
        let pinner = CountingPinner::new();
        let mut f = non_hashing_texture(linear, pinner.clone());
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&f.host, None);
        assert!(f.backing.upload_dirty_subresources(&f.host).unwrap() > 0);
        let submits = f.mock.submissions();
        let _ = pinner.take();

        // First reference in the window scans once (clean), incrementing clean_submit_streak once.
        let streak_before = f.backing.clean_submit_streak();
        assert_eq!(tracker.upload_on_reference(&f.host, &f.backing), 0);
        assert_eq!(pinner.take(), 1, "linear={linear}");
        assert_eq!(
            f.backing.clean_submit_streak(),
            streak_before + 1,
            "linear={linear}"
        );
        assert_eq!(f.telemetry.snapshot().reupload_deferred, 0);

        // Title writes between references in the same submission window.
        // Repeated references must NOT re-pin or re-scan, must defer exactly once, and must not
        // inflate clean_submit_streak.
        f.guest[0] = 2;
        for _ in 0..4 {
            assert_eq!(tracker.upload_on_reference(&f.host, &f.backing), 0);
        }
        assert_eq!(pinner.take(), 0, "linear={linear}");
        assert_eq!(
            f.backing.clean_submit_streak(),
            streak_before + 1,
            "linear={linear}"
        );
        assert_eq!(f.telemetry.snapshot().reupload_deferred, 1);
        assert_eq!(f.mock.submissions(), submits);

        // Next submission runs rechecks and uploads the write before returning.
        tracker.flush_all_mapped().unwrap();
        assert_eq!(f.mock.submissions(), submits + 1, "linear={linear}");
        assert_eq!(f.backing.upload_dirty_subresources(&f.host).unwrap(), 0);

        // Next window starts fresh: nothing left over, and a new change is detected immediately.
        let _ = pinner.take();
        tracker.flush_all_mapped().unwrap();
        assert_eq!(f.mock.submissions(), submits + 1, "linear={linear}");
        f.guest[0] = 3;
        assert!(tracker.upload_on_reference(&f.host, &f.backing) > 0);
        assert_eq!(pinner.take(), 1, "linear={linear}");
    }
}

#[test]
fn dstorage_dirty_bypasses_per_window_dedup_for_non_hashing_textures() {
    for linear in [true, false] {
        let pinner = CountingPinner::new();
        let mut f = non_hashing_texture(linear, pinner.clone());
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&f.host, None);
        assert!(f.backing.upload_dirty_subresources(&f.host).unwrap() > 0);
        let submits = f.mock.submissions();
        let _ = pinner.take();

        // First reference in the window checks once and stays clean.
        assert_eq!(tracker.upload_on_reference(&f.host, &f.backing), 0);
        assert_eq!(pinner.take(), 1, "linear={linear}");
        assert!(!f.backing.first_upload_queued());

        // DirectStorage marks the backing dirty within the SAME submission window.
        f.guest[0] = 9;
        f.backing.mark_dstorage_dirty();

        // Subsequent reference must NOT defer to rechecks or run a descriptor-thread pin/memcmp;
        // it lists the texture on first_uploads immediately.
        assert_eq!(tracker.upload_on_reference(&f.host, &f.backing), 0);
        assert_eq!(pinner.take(), 0, "linear={linear}");
        assert!(f.backing.first_upload_queued(), "linear={linear}");
        assert_eq!(f.telemetry.snapshot().reupload_deferred, 0);

        // Flushing uploads the DirectStorage write and clears dstorage_dirty.
        tracker.flush_all_mapped().unwrap();
        assert_eq!(f.mock.submissions(), submits + 1, "linear={linear}");
        assert!(!f.backing.is_dstorage_dirty(), "linear={linear}");
        assert_eq!(f.backing.upload_dirty_subresources(&f.host).unwrap(), 0);
    }
}
