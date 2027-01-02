//! Descriptors that refer again to textures already uploaded: what changed goes up with the list,
//! and before the title's next submission.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{Format, MemoryClass, ResourceState, TextureDesc, TextureUsage};
use gantry_host_api::{CommandListId, GpuError, HostGpu, TextureId};

use super::{RecordingHost, RecordingState};
use crate::cmdlist::{BufferAddressRegistry, new_command_list};
use crate::exports::{GuestVirtualAllocation, VirtualAllocationQueryCallback};
use crate::heap::DescriptorRegistry;
use crate::queue::new_command_queue;
use crate::resource::{
    FIRST_UPLOAD_BATCH_TEXTURES, ResourceHandle, UploadTracker, XboxTextureGuestBacking,
    XboxTextureStagingReaper, compute_xbox_texture_layout, new_resource_with_xbox_texture_backing,
};
use crate::trace::InlineTextureResidencyTelemetry;
use crate::types::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_QUEUE_DESC, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
};

/// How a change of the texture's guest bytes is found.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// Tiled and never mapped: by hash.
    Hashed,
    /// Tiled and mapped by the title: against a copy of the tiled bytes.
    Mapped,
    /// Linear: against a copy of the bytes.
    Linear,
}

const KINDS: [Kind; 3] = [Kind::Hashed, Kind::Mapped, Kind::Linear];

struct Texture {
    guest: Vec<u8>,
    backing: Arc<XboxTextureGuestBacking>,
    id: TextureId,
}

struct Scene {
    state: Arc<Mutex<RecordingState>>,
    host: Arc<dyn HostGpu>,
    tracker: Arc<UploadTracker>,
    telemetry: Arc<InlineTextureResidencyTelemetry>,
    textures: Vec<Texture>,
}

fn description(kind: Kind, size: u32) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: u64::from(size),
        height: size,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: if kind == Kind::Linear { 0x100 } else { 0x109 },
        flags: D3D12_RESOURCE_FLAG_NONE,
    }
}

fn texture(
    host: &Arc<dyn HostGpu>,
    reaper: &Arc<XboxTextureStagingReaper>,
    telemetry: &Arc<InlineTextureResidencyTelemetry>,
    kind: Kind,
    size: u32,
) -> Texture {
    let rd = description(kind, size);
    let layout = compute_xbox_texture_layout(&rd).expect("layout");
    let guest = vec![1u8; layout.total_size];
    let texture = texture_of(host, reaper, telemetry, kind, rd, &guest);
    Texture { guest, ..texture }
}

/// A texture of `rd` over `guest`, which the caller keeps alive.
fn texture_of(
    host: &Arc<dyn HostGpu>,
    reaper: &Arc<XboxTextureStagingReaper>,
    telemetry: &Arc<InlineTextureResidencyTelemetry>,
    kind: Kind,
    rd: D3D12_RESOURCE_DESC,
    guest: &[u8],
) -> Texture {
    let layout = compute_xbox_texture_layout(&rd).expect("layout");
    let (base, len) = (guest.as_ptr() as usize, guest.len());
    let query: VirtualAllocationQueryCallback = Arc::new(move |addr| {
        (addr >= base && addr < base + len).then_some(GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: len,
            region_base: base,
            region_size: len,
            committed: true,
            protection: 0x04, // PAGE_READWRITE
            is_physical: false,
        })
    });
    let id = host
        .create_texture(
            &TextureDesc::texture_2d(
                rd.width as u32,
                rd.height,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    copy_dest: true,
                    sampled: true,
                    ..TextureUsage::NONE
                },
            )
            .with_mips(u32::from(rd.mip_levels.max(1))),
        )
        .expect("texture");
    let backing = Arc::new(
        XboxTextureGuestBacking::new_with_reaper(
            base,
            layout,
            query,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            id,
            ResourceState::Common,
            Arc::clone(reaper),
        )
        .with_telemetry(Arc::clone(telemetry)),
    );
    if kind == Kind::Mapped {
        backing.ever_mapped.store(true, Ordering::Release);
    }
    Texture {
        guest: Vec::new(),
        backing,
        id,
    }
}

/// `count` textures of `kind` that have their first content, in a new submission window.
fn scene(kind: Kind, count: usize) -> Scene {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = Arc::new(UploadTracker::with_host_and_dirty_page_tracker(&host, None));
    let telemetry = Arc::new(InlineTextureResidencyTelemetry::new());
    let textures: Vec<Texture> = (0..count)
        .map(|_| texture(&host, tracker.staging_reaper(), &telemetry, kind, 64))
        .collect();
    for t in &textures {
        assert!(t.backing.upload_dirty_subresources(&host).unwrap() > 0);
    }
    tracker.flush_all_mapped().unwrap();
    Scene {
        state,
        host,
        tracker,
        telemetry,
        textures,
    }
}

impl Scene {
    fn submissions(&self) -> usize {
        self.state.lock().unwrap().submit_log.len()
    }

    /// Write to every texture and refer to it again.
    fn change_and_refer(&mut self, value: u8) {
        for t in &mut self.textures {
            t.guest[0] = value;
            assert!(self.tracker.upload_on_reference(&self.host, &t.backing) > 0);
        }
    }

    /// The submissions from `start` on are one that copies into every texture, then `titles`
    /// that copy into none of them.
    fn assert_upload_then_titles(&self, start: usize, titles: usize) {
        let st = self.state.lock().unwrap();
        let copies_into = |lists: &[CommandListId]| {
            st.texture_copies
                .iter()
                .filter(|(list, _)| lists.contains(list))
                .map(|&(_, texture)| texture)
                .collect::<Vec<_>>()
        };
        let log = &st.submit_log[start..];
        assert_eq!(log.len(), 1 + titles);
        let uploaded = copies_into(&log[0].0);
        for t in &self.textures {
            assert!(uploaded.contains(&t.id));
        }
        for (lists, _) in &log[1..] {
            assert!(
                copies_into(lists)
                    .iter()
                    .all(|id| self.textures.iter().all(|t| t.id != *id))
            );
        }
    }

    fn assert_nothing_left(&self) {
        for t in &self.textures {
            assert_eq!(t.backing.upload_dirty_subresources(&self.host).unwrap(), 0);
        }
    }
}

/// Submit one empty title list on a new queue of `ty`.
fn execute_title_list(
    host: &Arc<dyn HostGpu>,
    tracker: &Arc<UploadTracker>,
    ty: D3D12_COMMAND_LIST_TYPE,
) {
    let queue = new_command_queue(
        Arc::clone(host),
        Arc::clone(tracker),
        D3D12_COMMAND_QUEUE_DESC {
            ty,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
    );
    let list = new_command_list(
        Arc::clone(host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        ty,
        std::ptr::null_mut(),
    )
    .expect("list");
    // SAFETY: both objects are live, and the list is closed before it is executed.
    unsafe {
        assert_eq!(((*list.vtbl).close)(list.as_void_ptr()), 0);
        let lists = [list.as_void_ptr()];
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
    }
}

/// `count` new textures of `kind` with nothing uploaded yet, on a host that has no memory for
/// a staging buffer.
fn scene_without_staging(kind: Kind, count: usize) -> Scene {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = Arc::new(UploadTracker::with_host_and_dirty_page_tracker(&host, None));
    let telemetry = Arc::new(InlineTextureResidencyTelemetry::new());
    let textures: Vec<Texture> = (0..count)
        .map(|_| texture(&host, tracker.staging_reaper(), &telemetry, kind, 64))
        .collect();
    state.lock().unwrap().out_of_memory = true;
    Scene {
        state,
        host,
        tracker,
        telemetry,
        textures,
    }
}

#[test]
fn a_texture_that_cannot_be_staged_holds_back_no_title_list() {
    let scene = scene_without_staging(Kind::Hashed, 3);
    for t in &scene.textures {
        scene
            .tracker
            .queue_first_upload(&scene.host, &t.backing, true, false);
    }

    for submit in 1..=2 {
        execute_title_list(&scene.host, &scene.tracker, D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert_eq!(scene.submissions(), submit, "the title's list went");
        // Each of them was tried once per submission, and counted.
        assert_eq!(
            scene.telemetry.snapshot().reupload_failed,
            3 * submit as u64
        );
    }
    assert!(scene.state.lock().unwrap().texture_copies.is_empty());

    scene.state.lock().unwrap().out_of_memory = false;
    execute_title_list(&scene.host, &scene.tracker, D3D12_COMMAND_LIST_TYPE_DIRECT);
    scene.assert_upload_then_titles(2, 1);
    scene.assert_nothing_left();
    assert_eq!(scene.telemetry.snapshot().reupload_failed, 6);
}

#[test]
fn a_tracked_texture_that_cannot_be_staged_stays_dirty() {
    let scene = scene_without_staging(Kind::Linear, 1);
    let t = &scene.textures[0];
    scene
        .tracker
        .register_inline_xbox_texture(&scene.host, &t.backing);

    scene.tracker.flush_all_mapped().unwrap();
    assert_eq!(scene.telemetry.snapshot().reupload_failed, 1);
    assert_eq!(scene.submissions(), 0);

    scene.state.lock().unwrap().out_of_memory = false;
    scene.tracker.flush_all_mapped().unwrap();
    assert_eq!(scene.submissions(), 1);
    scene.assert_nothing_left();
}

#[test]
fn a_refused_linear_texture_is_tried_once_in_each_submission() {
    let mut scene = scene_without_staging(Kind::Linear, 1);
    let backing = Arc::clone(&scene.textures[0].backing);
    // As the cache queues a new read-only linear texture: it is tracked at once.
    scene
        .tracker
        .queue_first_upload(&scene.host, &backing, true, true);

    for submit in 1..=3 {
        scene.tracker.flush_all_mapped().unwrap();
        assert_eq!(scene.telemetry.snapshot().reupload_failed, submit);
    }
    scene.state.lock().unwrap().out_of_memory = false;
    scene.tracker.flush_all_mapped().unwrap();
    assert_eq!(scene.submissions(), 1);
    scene.assert_nothing_left();

    // A later change of a tracked texture that is referred to again: also once.
    scene.textures[0].guest[0] = 7;
    assert!(scene.tracker.upload_on_reference(&scene.host, &backing) > 0);
    scene.state.lock().unwrap().list_error = Some(GpuError::OutOfMemory);
    scene.tracker.flush_all_mapped().unwrap();
    assert_eq!(scene.telemetry.snapshot().reupload_failed, 4);
}

#[test]
fn a_refused_first_upload_of_a_writable_texture_is_never_sent_later() {
    for kind in KINDS {
        let mut scene = scene_without_staging(kind, 1);
        let backing = Arc::clone(&scene.textures[0].backing);
        scene
            .tracker
            .queue_first_upload(&scene.host, &backing, false, kind == Kind::Linear);
        // The title's submission goes on, and may write the texture.
        execute_title_list(&scene.host, &scene.tracker, D3D12_COMMAND_LIST_TYPE_DIRECT);

        scene.state.lock().unwrap().out_of_memory = false;
        execute_title_list(&scene.host, &scene.tracker, D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert_eq!(scene.tracker.upload_on_reference(&scene.host, &backing), 0);
        execute_title_list(&scene.host, &scene.tracker, D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert!(
            scene.state.lock().unwrap().texture_copies.is_empty(),
            "{kind:?}"
        );

        // What the title writes afterwards is still sent.
        scene.textures[0].guest.fill(2);
        assert!(
            scene.tracker.upload_on_reference(&scene.host, &backing) > 0,
            "{kind:?}"
        );
        scene.tracker.flush_all_mapped().unwrap();
        assert!(
            !scene.state.lock().unwrap().texture_copies.is_empty(),
            "{kind:?}"
        );
    }
}

#[test]
fn a_writable_texture_is_given_up_whatever_refused_its_first_upload() {
    let scene = scene_without_staging(Kind::Linear, 1);
    let backing = &scene.textures[0].backing;
    scene
        .tracker
        .queue_first_upload(&scene.host, backing, false, true);
    {
        let mut st = scene.state.lock().unwrap();
        st.out_of_memory = false;
        st.list_error = Some(GpuError::InvalidArgument("not a shortage"));
    }
    scene.tracker.flush_all_mapped().unwrap();

    scene.state.lock().unwrap().list_error = None;
    assert_eq!(scene.tracker.upload_on_reference(&scene.host, backing), 0);
    scene.tracker.flush_all_mapped().unwrap();
    assert!(scene.state.lock().unwrap().texture_copies.is_empty());
}

#[test]
fn a_device_lost_during_a_first_upload_fails_the_flush() {
    let scene = scene_without_staging(Kind::Hashed, 1);
    scene
        .tracker
        .queue_first_upload(&scene.host, &scene.textures[0].backing, true, false);
    {
        let mut st = scene.state.lock().unwrap();
        st.out_of_memory = false;
        st.fail_next_submit = true;
    }
    assert_eq!(scene.tracker.flush_all_mapped(), Err(GpuError::DeviceLost));
}

#[test]
fn a_linear_texture_that_fails_for_another_reason_is_tried_once_in_a_submission() {
    let scene = scene_without_staging(Kind::Linear, 1);
    // As the cache queues a new read-only linear texture: it is tracked at once.
    scene
        .tracker
        .queue_first_upload(&scene.host, &scene.textures[0].backing, true, true);
    {
        let mut st = scene.state.lock().unwrap();
        st.out_of_memory = false;
        st.list_error = Some(GpuError::InvalidArgument("not a shortage"));
    }
    scene.tracker.flush_all_mapped().unwrap();
    assert_eq!(scene.telemetry.snapshot().reupload_failed, 1);
}

#[test]
fn what_a_failed_first_upload_keeps_back_stays_allocated() {
    let mut scene = scene_without_staging(Kind::Linear, 1);
    let texture = scene.textures.remove(0);
    let weak = Arc::downgrade(&texture.backing);
    scene
        .tracker
        .queue_first_upload(&scene.host, &texture.backing, true, true);
    let (lost, kept_back) = scene.tracker.send_first_uploads(&scene.host);
    assert_eq!(lost, None);
    // Another thread destroys the texture before the submission looks at the list: nothing else
    // may take its address until then.
    assert!(texture.backing.destroy_host_resources(scene.host.as_ref()));
    drop(texture);
    assert!(weak.upgrade().is_some());
    drop(kept_back);
    assert!(weak.upgrade().is_none());
}

#[test]
fn a_refused_placed_texture_is_tried_once_in_a_submission() {
    let scene = scene_without_staging(Kind::Linear, 0);
    let rd = description(Kind::Linear, 64);
    let layout = compute_xbox_texture_layout(&rd).expect("layout");
    let guest = vec![1u8; layout.total_size];
    let Texture { backing, id, .. } = texture_of(
        &scene.host,
        scene.tracker.staging_reaper(),
        &scene.telemetry,
        Kind::Linear,
        rd,
        &guest,
    );
    let resource = new_resource_with_xbox_texture_backing(
        Arc::clone(&scene.host),
        ResourceHandle::Texture {
            id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        guest.as_ptr() as u64,
        &scene.tracker,
        Arc::clone(&backing),
        Box::new(|| {}),
    );
    // Mapped, so the submission's own walk comes by it too.
    let mut ptr = std::ptr::null_mut();
    assert_eq!(resource.state.inner.map(0, &mut ptr), 0);
    scene
        .tracker
        .queue_placed_first_upload(&scene.host, &backing, true);

    scene.tracker.flush_all_mapped().unwrap();
    assert_eq!(scene.telemetry.snapshot().reupload_failed, 1);
}

#[test]
fn placed_first_uploads_batch_without_inline_registration() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = Arc::new(UploadTracker::with_host_and_dirty_page_tracker(&host, None));
    let telemetry = Arc::new(InlineTextureResidencyTelemetry::new());

    let mut placed_resources = Vec::new();
    let mut guests = Vec::new();
    let mut tex_ids = Vec::new();
    for kind in [Kind::Linear, Kind::Hashed, Kind::Linear] {
        let rd = description(kind, 64);
        let layout = compute_xbox_texture_layout(&rd).expect("layout");
        let guest = vec![0x3Cu8; layout.total_size];
        let Texture { backing, id, .. } = texture_of(
            &host,
            tracker.staging_reaper(),
            &telemetry,
            kind,
            rd,
            &guest,
        );
        let resource = new_resource_with_xbox_texture_backing(
            Arc::clone(&host),
            ResourceHandle::Texture {
                id,
                format: Format::R8G8B8A8Unorm,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            guest.as_ptr() as u64,
            &tracker,
            Arc::clone(&backing),
            Box::new(|| {}),
        );
        tracker.queue_placed_first_upload(&host, &backing, true);
        tex_ids.push(id);
        placed_resources.push(resource);
        guests.push(guest);
    }

    assert_eq!(state.lock().unwrap().submit_count, 0);
    assert_eq!(tracker.tracked_inline_count(), 0);
    let va_len_before = tracker.va_index_len();

    tracker.flush_all_mapped().unwrap();

    // All three placed textures share a single batched submission and are never registered inline.
    let st = state.lock().unwrap();
    assert_eq!(st.submit_count, 1);
    assert_eq!(st.submit_log.len(), 1);
    for id in &tex_ids {
        assert!(
            st.texture_copies.iter().any(|(_, tex)| tex == id),
            "missing batched copy for {id:?}"
        );
    }
    drop(st);
    assert_eq!(tracker.tracked_inline_count(), 0);
    assert_eq!(tracker.va_index_len(), va_len_before);
    drop((placed_resources, guests));
}

#[test]
fn gpu_writable_placed_first_upload_gives_up_on_refusal() {
    let scene = scene_without_staging(Kind::Linear, 0);
    let mut rd = description(Kind::Linear, 64);
    rd.flags = crate::types::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let layout = compute_xbox_texture_layout(&rd).expect("layout");
    let guest = vec![0x5Au8; layout.total_size];
    let Texture { backing, id, .. } = texture_of(
        &scene.host,
        scene.tracker.staging_reaper(),
        &scene.telemetry,
        Kind::Linear,
        rd,
        &guest,
    );
    let resource = new_resource_with_xbox_texture_backing(
        Arc::clone(&scene.host),
        ResourceHandle::Texture {
            id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        guest.as_ptr() as u64,
        &scene.tracker,
        Arc::clone(&backing),
        Box::new(|| {}),
    );
    scene
        .tracker
        .queue_placed_first_upload(&scene.host, &backing, false);
    assert!(backing.gpu_writable());

    // Refused on out-of-memory: counts one failure, gives up first upload, does NOT retry.
    scene.tracker.flush_all_mapped().unwrap();
    assert_eq!(scene.telemetry.snapshot().reupload_failed, 1);

    scene.state.lock().unwrap().out_of_memory = false;
    scene.tracker.flush_all_mapped().unwrap();
    assert_eq!(scene.state.lock().unwrap().submit_count, 0);
    assert!(scene.state.lock().unwrap().texture_copies.is_empty());
    assert_eq!(scene.tracker.tracked_inline_count(), 0);
    drop((resource, guest));
}

#[test]
fn unmap_uploads_batch_into_one_submission_and_sync_state() {
    use crate::types::D3D12_RANGE;

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = Arc::new(UploadTracker::with_host_and_dirty_page_tracker(&host, None));
    let telemetry = Arc::new(InlineTextureResidencyTelemetry::new());

    let mut placed = Vec::new();
    let mut guests = Vec::new();
    let mut tex_ids = Vec::new();
    for i in 0..4usize {
        let rd = description(Kind::Linear, 64);
        let layout = compute_xbox_texture_layout(&rd).expect("layout");
        let mut guest = vec![0u8; layout.total_size];
        let Texture { backing, id, .. } = texture_of(
            &host,
            tracker.staging_reaper(),
            &telemetry,
            Kind::Linear,
            rd,
            &guest,
        );
        let resource = new_resource_with_xbox_texture_backing(
            Arc::clone(&host),
            ResourceHandle::Texture {
                id,
                format: Format::R8G8B8A8Unorm,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            guest.as_ptr() as u64,
            &tracker,
            Arc::clone(&backing),
            Box::new(|| {}),
        );
        resource
            .state
            .inner
            .set_tracked_texture_state(ResourceState::Undefined);
        backing.update_tracked_state_range(None, ResourceState::Undefined);

        let mut ptr = std::ptr::null_mut();
        assert_eq!(resource.state.inner.map(0, &mut ptr), 0);
        guest[0..4].copy_from_slice(&[0x10 + i as u8, 0x20, 0x30, 0x40]);
        let full = D3D12_RANGE {
            begin: 0,
            end: layout.subresources[0].size,
        };
        unsafe { crate::resource::vtable::resource_unmap(resource.as_void_ptr(), 0, &full) };

        tex_ids.push(id);
        placed.push((resource, backing));
        guests.push(guest);
    }

    // Zero host submits at Unmap time; all four are queued.
    assert_eq!(state.lock().unwrap().submit_count, 0);
    assert_eq!(tracker.tracked_inline_count(), 0);
    assert!(placed.iter().all(|(_, b)| b.first_upload_queued()));

    tracker.flush_all_mapped().unwrap();

    // All four unmapped textures share ONE batched submission.
    {
        let st = state.lock().unwrap();
        assert_eq!(st.submit_count, 1);
        assert_eq!(st.submit_log.len(), 1);
        for id in &tex_ids {
            assert!(
                st.texture_copies.iter().any(|(_, tex)| tex == id),
                "missing batched unmap copy for {id:?}"
            );
        }
    }
    // `current_texture_state()` synced Undefined -> Common and `ever_mapped` stays unwatched.
    for (res, backing) in &placed {
        assert_eq!(
            res.state.inner.current_texture_state(),
            ResourceState::Common
        );
        assert!(!backing.first_upload_queued());
        assert!(backing.ever_mapped.load(Ordering::Acquire));
    }
    assert_eq!(tracker.turn_queues(), (0, 0));
    assert_eq!(tracker.tracked_inline_count(), 0);

    // Subsequent clean flush issues zero extra submissions.
    tracker.flush_all_mapped().unwrap();
    assert_eq!(state.lock().unwrap().submit_count, 1);

    drop((placed, guests));
}

#[test]
fn unmap_merges_repeated_subresources_and_uploads_latest_bytes_once() {
    use crate::types::{D3D12_RANGE, D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = Arc::new(UploadTracker::with_host_and_dirty_page_tracker(&host, None));
    let telemetry = Arc::new(InlineTextureResidencyTelemetry::new());

    let mut rd = description(Kind::Linear, 16);
    rd.height = 8;
    rd.mip_levels = 2;
    rd.format = DXGI_FORMAT_R8G8B8A8_UNORM;
    rd.layout = D3D12_TEXTURE_LAYOUT_XBOX_LINEAR;
    let layout = compute_xbox_texture_layout(&rd).expect("layout");
    assert_eq!(layout.subresources.len(), 2);
    let mut guest = vec![0u8; layout.total_size];
    let Texture { backing, id, .. } = texture_of(
        &host,
        tracker.staging_reaper(),
        &telemetry,
        Kind::Linear,
        rd,
        &guest,
    );
    let resource = new_resource_with_xbox_texture_backing(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        guest.as_ptr() as u64,
        &tracker,
        Arc::clone(&backing),
        Box::new(|| {}),
    );

    let m0_off = layout.subresources[0].offset;
    let m1_off = layout.subresources[1].offset;
    let mut ptr = std::ptr::null_mut();

    // First Unmap on subresource 0 with initial bytes.
    assert_eq!(resource.state.inner.map(0, &mut ptr), 0);
    guest[m0_off..m0_off + 4].copy_from_slice(&[1, 2, 3, 4]);
    let r0 = D3D12_RANGE {
        begin: m0_off,
        end: m0_off + 4,
    };
    unsafe { crate::resource::vtable::resource_unmap(resource.as_void_ptr(), 0, &r0) };

    // Second Unmap on subresource 1 before flush.
    assert_eq!(resource.state.inner.map(1, &mut ptr), 0);
    guest[m1_off..m1_off + 4].copy_from_slice(&[5, 6, 7, 8]);
    unsafe { crate::resource::vtable::resource_unmap(resource.as_void_ptr(), 1, std::ptr::null()) };

    // Third Unmap on subresource 0 overwriting with latest bytes.
    assert_eq!(resource.state.inner.map(0, &mut ptr), 0);
    guest[m0_off..m0_off + 4].copy_from_slice(&[9, 10, 11, 12]);
    unsafe { crate::resource::vtable::resource_unmap(resource.as_void_ptr(), 0, &r0) };

    assert_eq!(state.lock().unwrap().submit_count, 0);
    tracker.flush_first_uploads(&host);

    // One submission, exactly two subresource copies (deduped), latest bytes in subresource 0.
    let st = state.lock().unwrap();
    assert_eq!(st.submit_count, 1);
    assert_eq!(st.texture_copies.len(), 2);
    drop(st);
    let baseline = backing
        .upload_state
        .lock()
        .unwrap()
        .last_flushed
        .as_ref()
        .expect("baseline committed")
        .to_vec();
    assert_eq!(&baseline[m0_off..m0_off + 4], &[9, 10, 11, 12]);
    assert_eq!(&baseline[m1_off..m1_off + 4], &[5, 6, 7, 8]);

    drop((resource, guest));
}

#[test]
fn unmap_edge_cases_empty_range_destroyed_and_gpu_writable() {
    use crate::types::{D3D12_RANGE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = Arc::new(UploadTracker::with_host_and_dirty_page_tracker(&host, None));
    let telemetry = Arc::new(InlineTextureResidencyTelemetry::new());

    let make_tex = |flags: u32| {
        let mut rd = description(Kind::Linear, 64);
        rd.flags = flags;
        let layout = compute_xbox_texture_layout(&rd).expect("layout");
        let guest = vec![0u8; layout.total_size];
        let Texture { backing, id, .. } = texture_of(
            &host,
            tracker.staging_reaper(),
            &telemetry,
            Kind::Linear,
            rd,
            &guest,
        );
        let resource = new_resource_with_xbox_texture_backing(
            Arc::clone(&host),
            ResourceHandle::Texture {
                id,
                format: Format::R8G8B8A8Unorm,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            guest.as_ptr() as u64,
            &tracker,
            Arc::clone(&backing),
            Box::new(|| {}),
        );
        (resource, backing, id, guest)
    };

    let (empty_res, empty_backing, _empty_id, mut empty_guest) = make_tex(0);
    let (dead_res, dead_backing, dead_id, mut dead_guest) = make_tex(0);
    let (uav_res, uav_backing, uav_id, mut uav_guest) =
        make_tex(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    let mut ptr = std::ptr::null_mut();

    // 1. Empty written_range queues nothing.
    assert_eq!(empty_res.state.inner.map(0, &mut ptr), 0);
    empty_guest[0..4].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
    let empty_range = D3D12_RANGE { begin: 0, end: 0 };
    unsafe { crate::resource::vtable::resource_unmap(empty_res.as_void_ptr(), 0, &empty_range) };
    assert!(!empty_backing.first_upload_queued());

    // 2. Unmapped texture destroyed before flush is skipped with 0 copies.
    assert_eq!(dead_res.state.inner.map(0, &mut ptr), 0);
    dead_guest[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    unsafe { crate::resource::vtable::resource_unmap(dead_res.as_void_ptr(), 0, std::ptr::null()) };
    assert!(dead_backing.first_upload_queued());
    drop(dead_res);

    // 3. GPU-writable (UAV) texture Map/Unmap uploads in the batch and returns to Dormant.
    assert!(uav_backing.gpu_writable());
    assert_eq!(uav_res.state.inner.map(0, &mut ptr), 0);
    uav_guest[0..4].copy_from_slice(&[0x55, 0x66, 0x77, 0x88]);
    unsafe { crate::resource::vtable::resource_unmap(uav_res.as_void_ptr(), 0, std::ptr::null()) };
    assert!(uav_backing.first_upload_queued());
    assert_eq!(state.lock().unwrap().submit_count, 0);

    // Flush the deferred Unmap batch first: only the live UAV texture was queued and uploaded
    // (1 submission, 0 copies for dead or empty-range unmaps).
    tracker.flush_first_uploads(&host);
    {
        let st = state.lock().unwrap();
        assert_eq!(st.submit_count, 1);
        assert!(st.texture_copies.iter().any(|(_, tex)| *tex == uav_id));
        assert!(!st.texture_copies.iter().any(|(_, tex)| *tex == dead_id));
        assert_eq!(st.texture_copies.len(), 1);
    }
    assert!(uav_backing.gpu_writable());
    assert_eq!(uav_backing.map_count.load(Ordering::Acquire), 0);

    // Run a full submit flush to drain tracker reclassify events: `empty_res` is non-writable &
    // ever_mapped (1 hot texture), while `uav_res` returned to Dormant.
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.bucket_counts().hot_textures, 1);
    assert_eq!(tracker.bucket_counts().dormant, 1);
    // `empty_res` had non-zero guest bytes written while mapped, so `HotTextures` auto-flushes it,
    // but `uav_res` must NOT be re-uploaded on either pass.
    let after_uav_check = state.lock().unwrap().submit_count;
    assert_eq!(
        state
            .lock()
            .unwrap()
            .texture_copies
            .iter()
            .filter(|(_, tex)| *tex == uav_id)
            .count(),
        1
    );

    // Subsequent edit to UAV texture without Map must NOT auto-flush.
    uav_guest[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(state.lock().unwrap().submit_count, after_uav_check);

    drop((empty_res, empty_guest, dead_guest, uav_res, uav_guest));
}

#[test]
fn unmap_coalesces_with_queued_placed_first_upload() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = Arc::new(UploadTracker::with_host_and_dirty_page_tracker(&host, None));
    let telemetry = Arc::new(InlineTextureResidencyTelemetry::new());

    let rd = description(Kind::Linear, 64);
    let layout = compute_xbox_texture_layout(&rd).expect("layout");
    let mut guest = vec![0u8; layout.total_size];
    let Texture { backing, id, .. } = texture_of(
        &host,
        tracker.staging_reaper(),
        &telemetry,
        Kind::Linear,
        rd,
        &guest,
    );
    let resource = new_resource_with_xbox_texture_backing(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        guest.as_ptr() as u64,
        &tracker,
        Arc::clone(&backing),
        Box::new(|| {}),
    );
    tracker.queue_placed_first_upload(&host, &backing, true);

    let mut ptr = std::ptr::null_mut();
    assert_eq!(resource.state.inner.map(0, &mut ptr), 0);
    guest[0..4].copy_from_slice(&[0xFE, 0xED, 0xFA, 0xCE]);
    unsafe { crate::resource::vtable::resource_unmap(resource.as_void_ptr(), 0, std::ptr::null()) };

    assert_eq!(state.lock().unwrap().submit_count, 0);
    tracker.flush_first_uploads(&host);

    // Uploaded once with latest guest bytes.
    assert_eq!(state.lock().unwrap().submit_count, 1);
    assert_eq!(state.lock().unwrap().texture_copies.len(), 1);
    let baseline = backing
        .upload_state
        .lock()
        .unwrap()
        .last_flushed
        .as_ref()
        .expect("baseline committed")
        .to_vec();
    assert_eq!(&baseline[0..4], &[0xFE, 0xED, 0xFA, 0xCE]);

    drop((resource, guest));
}

#[test]
fn unmap_replaces_late_subset_and_rechecks_other_subresources() {
    use crate::types::{D3D12_RANGE, D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = Arc::new(UploadTracker::with_host_and_dirty_page_tracker(&host, None));
    let telemetry = Arc::new(InlineTextureResidencyTelemetry::new());

    let mut rd = description(Kind::Linear, 16);
    rd.height = 8;
    rd.mip_levels = 2;
    rd.format = DXGI_FORMAT_R8G8B8A8_UNORM;
    rd.layout = D3D12_TEXTURE_LAYOUT_XBOX_LINEAR;
    let layout = compute_xbox_texture_layout(&rd).expect("layout");
    let mut guest = vec![0u8; layout.total_size];
    let Texture { backing, id, .. } = texture_of(
        &host,
        tracker.staging_reaper(),
        &telemetry,
        Kind::Linear,
        rd,
        &guest,
    );
    let resource = new_resource_with_xbox_texture_backing(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        guest.as_ptr() as u64,
        &tracker,
        Arc::clone(&backing),
        Box::new(|| {}),
    );

    let m0_off = layout.subresources[0].offset;
    let m1_off = layout.subresources[1].offset;

    // Reference triggers a `Late` upload entry for the non-zero texture.
    guest[m1_off..m1_off + 4].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
    tracker.upload_on_reference(&host, &backing);
    assert!(backing.first_upload_queued());

    // Now Map/Unmap ONLY subresource 0 before the flush.
    let mut ptr = std::ptr::null_mut();
    assert_eq!(resource.state.inner.map(0, &mut ptr), 0);
    guest[m0_off..m0_off + 4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    let r0 = D3D12_RANGE {
        begin: m0_off,
        end: m0_off + 4,
    };
    unsafe { crate::resource::vtable::resource_unmap(resource.as_void_ptr(), 0, &r0) };

    // First flush uploads subresource 0 immediately and schedules a recheck for subresource 1.
    tracker.flush_first_uploads(&host);
    {
        let baseline = backing
            .upload_state
            .lock()
            .unwrap()
            .last_flushed
            .as_ref()
            .expect("baseline committed")
            .to_vec();
        assert_eq!(&baseline[m0_off..m0_off + 4], &[0x11, 0x22, 0x33, 0x44]);
    }
    // Next `flush_all_mapped` runs the queued recheck and picks up subresource 1 as well.
    tracker.flush_all_mapped().unwrap();
    let baseline = backing
        .upload_state
        .lock()
        .unwrap()
        .last_flushed
        .as_ref()
        .expect("baseline committed")
        .to_vec();
    assert_eq!(&baseline[m0_off..m0_off + 4], &[0x11, 0x22, 0x33, 0x44]);
    assert_eq!(&baseline[m1_off..m1_off + 4], &[0xAA, 0xBB, 0xCC, 0xDD]);

    drop((resource, guest));
}

#[test]
fn a_texture_gone_on_the_host_is_tried_once_when_the_rest_of_its_chunk_goes_up() {
    let scene = scene_without_staging(Kind::Linear, 2);
    scene.state.lock().unwrap().out_of_memory = false;
    for t in &scene.textures {
        scene
            .tracker
            .queue_first_upload(&scene.host, &t.backing, true, true);
    }
    // Gone on the host alone: nothing has marked it destroyed.
    scene.host.destroy_texture(scene.textures[0].id);
    scene.tracker.flush_all_mapped().unwrap();
    assert_eq!(scene.telemetry.snapshot().reupload_failed, 1);
}

/// Wait up to five seconds for `done`.
fn wait_until(done: impl Fn() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(5), "timed out");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn changed_textures_share_one_submission_at_the_next_submission_of_the_title() {
    for kind in KINDS {
        let mut scene = scene(kind, 5);
        let start = scene.submissions();
        scene.change_and_refer(2);
        assert_eq!(scene.submissions(), start, "{kind:?}");

        scene.tracker.flush_all_mapped().unwrap();
        scene.assert_upload_then_titles(start, 0);
        scene.assert_nothing_left();
        assert_eq!(scene.submissions(), start + 1, "{kind:?}");
    }
}

#[test]
fn unchanged_textures_are_not_listed() {
    for kind in KINDS {
        let scene = scene(kind, 3);
        let start = scene.submissions();
        for t in &scene.textures {
            assert_eq!(
                scene.tracker.upload_on_reference(&scene.host, &t.backing),
                0,
                "{kind:?}"
            );
            assert!(!t.backing.first_upload_queued(), "{kind:?}");
        }
        scene.tracker.flush_all_mapped().unwrap();
        assert_eq!(scene.submissions(), start, "{kind:?}");
        let checked = scene.telemetry.snapshot().reupload_skipped;
        assert_eq!(checked, if kind == Kind::Hashed { 3 } else { 0 });
    }
}

#[test]
fn a_listed_texture_is_read_when_the_list_is_sent() {
    for kind in KINDS {
        let mut scene = scene(kind, 1);
        let start = scene.submissions();
        scene.change_and_refer(2);
        scene.textures[0].guest[0] = 3;
        let t = &scene.textures[0];
        assert_eq!(
            scene.tracker.upload_on_reference(&scene.host, &t.backing),
            0
        );
        scene.tracker.flush_all_mapped().unwrap();
        scene.assert_upload_then_titles(start, 0);
        // Nothing differs from what went up, so the later write is in it.
        scene.assert_nothing_left();
        assert_eq!(scene.submissions(), start + 1, "{kind:?}");
    }
}

#[test]
fn a_full_list_of_changed_textures_does_not_wait_for_the_title() {
    let mut scene = scene(Kind::Mapped, FIRST_UPLOAD_BATCH_TEXTURES);
    let start = scene.submissions();
    scene.change_and_refer(2);
    scene.assert_upload_then_titles(start, 0);
}

#[test]
fn a_title_submission_on_any_queue_follows_the_upload() {
    for kind in KINDS {
        let mut scene = scene(kind, 2);
        for (value, ty) in [
            (2, D3D12_COMMAND_LIST_TYPE_DIRECT),
            (3, D3D12_COMMAND_LIST_TYPE_COMPUTE),
        ] {
            let start = scene.submissions();
            scene.change_and_refer(value);
            execute_title_list(&scene.host, &scene.tracker, ty);
            scene.assert_upload_then_titles(start, 1);
        }
    }
}

#[test]
fn a_descriptor_of_one_thread_is_seen_by_a_submission_of_another() {
    for kind in KINDS {
        let mut scene = scene(kind, 2);
        let start = scene.submissions();
        std::thread::scope(|scope| {
            scope.spawn(|| scene.change_and_refer(2)).join().unwrap();
        });
        let (host, tracker) = (&scene.host, &scene.tracker);
        std::thread::scope(|scope| {
            scope.spawn(|| execute_title_list(host, tracker, D3D12_COMMAND_LIST_TYPE_DIRECT));
        });
        scene.assert_upload_then_titles(start, 1);
    }
}

#[test]
fn a_submission_waits_for_the_list_that_another_thread_is_sending() {
    let mut scene = scene(Kind::Mapped, 2);
    let start = scene.submissions();
    scene.change_and_refer(2);
    let hold = Arc::new(Mutex::new(()));
    scene.state.lock().unwrap().submit_hold = Some(Arc::clone(&hold));
    let titled = AtomicBool::new(false);
    let (host, tracker) = (&scene.host, &scene.tracker);
    std::thread::scope(|scope| {
        let held = hold.lock().unwrap();
        scope.spawn(|| tracker.flush_first_uploads(host));
        // The other thread has taken the list and is inside the submission.
        wait_until(|| scene.submissions() == start + 1);
        scope.spawn(|| {
            execute_title_list(host, tracker, D3D12_COMMAND_LIST_TYPE_DIRECT);
            titled.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(scene.submissions(), start + 1);
        assert!(!titled.load(Ordering::SeqCst));
        drop(held);
    });
    scene.assert_upload_then_titles(start, 1);
}

/// The CPU side of 14 changed textures, one at a time against through the list. The mock's
/// submissions cost next to nothing, so what a driver saves by fewer of them is not here.
#[test]
#[ignore = "a benchmark"]
fn bench_changed_textures_one_at_a_time_and_through_the_list() {
    const TEXTURES: usize = 14;
    for (kind, size, rounds) in KINDS
        .into_iter()
        .flat_map(|kind| [(kind, 256, 200u32), (kind, 1024, 30)])
    {
        let mock = Arc::new(MockHost::new());
        let host: Arc<dyn HostGpu> = mock.clone();
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);
        let telemetry = Arc::new(InlineTextureResidencyTelemetry::new());
        let mut textures: Vec<Texture> = (0..TEXTURES)
            .map(|_| texture(&host, tracker.staging_reaper(), &telemetry, kind, size))
            .collect();
        for t in &textures {
            assert!(t.backing.upload_dirty_subresources(&host).unwrap() > 0);
        }
        let mut times = [Duration::ZERO; 2];
        let mut submissions = [0u64; 2];
        for round in 0..rounds * 2 {
            let listed = round % 2;
            textures.iter_mut().for_each(|t| {
                t.guest.fill((round % 251) as u8 + 2);
            });
            tracker.flush_first_uploads(&host);
            let before = mock.submissions();
            // A new window, so that a hashed texture is compared at the reference.
            tracker.flush_all_mapped().unwrap();
            let start = Instant::now();
            for t in &textures {
                if listed == 0 {
                    assert!(t.backing.upload_dirty_subresources(&host).unwrap() > 0);
                } else {
                    assert!(tracker.upload_on_reference(&host, &t.backing) > 0);
                }
            }
            tracker.flush_first_uploads(&host);
            times[listed as usize] += start.elapsed();
            submissions[listed as usize] += mock.submissions() - before;
        }
        println!(
            "{kind:?} {size}: one at a time {:?} and {} submissions, listed {:?} and {}",
            times[0] / rounds,
            submissions[0] / u64::from(rounds),
            times[1] / rounds,
            submissions[1] / u64::from(rounds),
        );
    }
}
