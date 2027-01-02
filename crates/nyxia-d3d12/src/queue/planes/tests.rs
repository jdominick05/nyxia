use super::read::PlaneRect;
use super::*;

use std::sync::Arc;
use std::sync::atomic::Ordering;

use gantry_host_api::HostGpu;
use gantry_host_api::pipeline::{BlendFactor, BlendOp, BlendState};
use gantry_host_api::resource::{MemoryClass, TextureDesc, TextureUsage};
use gantry_host_api::swapchain::{PresentMode, SurfaceTarget};

use crate::com::{ComPtr, E_INVALIDARG, S_OK};
use crate::dxgi::FrameSink;
use crate::native_present::NativeSwapchainPresenter;
use crate::native_present::tests::harness::StubSwapchainHost;
use crate::resource::{UploadTracker, new_resource};
use crate::types::{
    D3D12_COMMAND_QUEUE_DESC, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, DXGI_FORMAT_R8G8B8A8_UNORM,
};

use super::super::{
    D3D12XBOX_PRESENT_PLANE_PARAMETERS, ID3D12CommandQueue, new_command_queue, present,
};

fn queue_on(host: &Arc<dyn HostGpu>) -> ComPtr<ID3D12CommandQueue> {
    new_command_queue(
        Arc::clone(host),
        Arc::new(UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC::default(),
    )
}

/// A reserved virtual range with no read or write access, freed on drop.
struct NoAccessRegion {
    memory: Box<dyn nyxia_os::HostMemory>,
    region: Option<nyxia_os::VirtualRegion>,
}

impl NoAccessRegion {
    fn new() -> Self {
        let memory = nyxia_os::default_memory();
        let region = memory
            .reserve(nyxia_os::ALLOCATION_GRANULARITY, 0)
            .expect("reserve no-access page");
        Self {
            memory,
            region: Some(region),
        }
    }

    fn as_ptr(&self) -> *const c_void {
        self.region
            .as_ref()
            .expect("region alive")
            .as_ptr()
            .cast::<c_void>()
    }

    fn as_mut_ptr(&self) -> *mut c_void {
        self.region
            .as_ref()
            .expect("region alive")
            .as_mut_ptr()
            .cast::<c_void>()
    }
}

impl Drop for NoAccessRegion {
    fn drop(&mut self) {
        if let Some(region) = self.region.take() {
            let _ = self.memory.free(region);
        }
    }
}

/// A render target a title would name as a plane, already written once.
fn surface(host: &Arc<dyn HostGpu>, width: u32, height: u32) -> ComPtr<ID3D12Resource> {
    surface_with_sampled(host, width, height, true)
}

/// A render target with explicit host `TextureUsage::sampled` and no D3D12
/// `DENY_SHADER_RESOURCE` flag (matching swapchain backbuffers when `sampled == false`).
fn surface_with_sampled(
    host: &Arc<dyn HostGpu>,
    width: u32,
    height: u32,
    sampled: bool,
) -> ComPtr<ID3D12Resource> {
    let format = Format::R8G8B8A8Unorm;
    let usage = TextureUsage {
        sampled,
        render_target: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let id = host
        .create_texture(
            &TextureDesc::texture_2d(width, height, format, usage)
                .starting_in(ResourceState::Common),
        )
        .expect("plane texture");
    let resource = new_resource(
        Arc::clone(host),
        ResourceHandle::Texture { id, format },
        D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            u64::from(width),
            height,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &UploadTracker::default(),
    );
    resource
        .state
        .inner
        .set_tracked_texture_state(ResourceState::Common);
    resource
}

/// A destination as a title passes it: fractions of the output, as floats.
fn fractions(of: [f32; 4]) -> [i32; 4] {
    of.map(|v| v.to_bits().cast_signed())
}

/// What a title passes for one plane: a resource pointer and optional rectangles.
struct Given {
    resources: [*mut c_void; 1],
    source: Option<[i32; 4]>,
    destination: Option<[i32; 4]>,
    color_space: u32,
}

fn given_plane(resource: *mut c_void) -> Given {
    Given {
        resources: [resource],
        source: None,
        destination: None,
        color_space: 0,
    }
}

fn present_x(queue: &ComPtr<ID3D12CommandQueue>, planes: &[Given]) -> HRESULT {
    let rect = |r: &Option<[i32; 4]>| {
        r.as_ref()
            .map_or(std::ptr::null(), |r| r.as_ptr().cast::<c_void>())
    };
    let parameters: Vec<_> = planes
        .iter()
        .map(|p| D3D12XBOX_PRESENT_PLANE_PARAMETERS {
            resource_count: 1,
            pp_resources: p.resources.as_ptr(),
            p_source_rects: rect(&p.source),
            p_destination_rects: rect(&p.destination),
            color_space: p.color_space,
            ..Default::default()
        })
        .collect();
    // SAFETY: A live queue and `planes.len()` parameters that outlive the call.
    unsafe {
        present::xbox_queue_present_x(
            queue.as_void_ptr(),
            parameters.len(),
            parameters.as_ptr() as usize,
            0,
        )
    }
}

struct Window {
    stub: Arc<StubSwapchainHost>,
    host: Arc<dyn HostGpu>,
    queue: ComPtr<ID3D12CommandQueue>,
}

/// A queue presenting to a 1280x720 window on the recording host.
fn window() -> Window {
    let stub = StubSwapchainHost::new(true);
    let host: Arc<dyn HostGpu> = stub.clone();
    let presenter = NativeSwapchainPresenter::new(
        stub.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("presenter");
    let sink = Arc::new(FrameSink::new());
    sink.set_native_presenter(Some(Arc::new(presenter)));
    let queue = queue_on(&host);
    queue.set_frame_sink(Some(sink));
    Window { stub, host, queue }
}

/// Everything the recording host saw of the GPU work.
fn calls(window: &Window) -> String {
    format!(
        "{:?} {:?} {:?} draws={} copies={} textures={} views={}",
        window.stub.recorded_cmd_events.lock().unwrap(),
        window.stub.recorded_barriers.lock().unwrap(),
        window.stub.recorded_viewports.lock().unwrap(),
        window.stub.draw_calls.load(Ordering::Acquire),
        window.stub.copy_texture_calls.load(Ordering::Acquire),
        window.stub.live_textures.load(Ordering::Acquire),
        window.stub.live_views.load(Ordering::Acquire),
    )
}

#[test]
fn one_plane_makes_the_calls_of_a_direct_present_and_no_more() {
    let direct = window();
    let res = surface(&direct.host, 1920, 1080);
    assert_eq!(direct.queue.state.present_resource(&res), S_OK);

    let through = window();
    let res = surface(&through.host, 1920, 1080);
    assert_eq!(
        present_x(&through.queue, &[given_plane(res.as_void_ptr())]),
        S_OK
    );
    assert_eq!(calls(&through), calls(&direct));
    assert!(
        through
            .queue
            .state
            .plane_state
            .composer
            .lock()
            .unwrap()
            .is_none()
    );
}

#[test]
fn two_planes_are_drawn_bottom_first_into_one_image_made_once() {
    let window = window();
    let scene = surface(&window.host, 960, 540);
    let overlay = surface(&window.host, 1920, 1080);
    let mut top = given_plane(overlay.as_void_ptr());
    top.destination = Some(fractions([0.0, 0.0, 0.5, 0.5]));
    let planes = [given_plane(scene.as_void_ptr()), top];

    assert_eq!(present_x(&window.queue, &planes), S_OK);
    let textures = window.stub.live_textures.load(Ordering::Acquire);
    let viewports: Vec<_> = window
        .stub
        .recorded_viewports
        .lock()
        .unwrap()
        .iter()
        .take(2)
        .map(|v| (v.x, v.y, v.width, v.height))
        .collect();
    // Only the window takes the frame: composed at its 1280x720.
    assert_eq!(
        viewports,
        [(0.0, 0.0, 1280.0, 720.0), (0.0, 0.0, 640.0, 360.0)]
    );
    let draws = window.stub.draw_calls.load(Ordering::Acquire);
    assert!(draws >= 2, "one draw per plane: {draws}");
    let premultiplied = BlendState::separate(
        BlendFactor::One,
        BlendFactor::OneMinusSrcAlpha,
        BlendOp::Add,
        BlendFactor::One,
        BlendFactor::OneMinusSrcAlpha,
        BlendOp::Add,
    );
    assert!(
        window
            .stub
            .recorded_blend_states
            .lock()
            .unwrap()
            .contains(&premultiplied)
    );
    // Each plane is read as a shader resource and handed back as it was.
    {
        let barriers = window.stub.recorded_barriers.lock().unwrap();
        for plane in [&scene, &overlay] {
            let ResourceHandle::Texture { id, .. } = plane.state.inner.handle else {
                panic!("a texture");
            };
            let of_plane: Vec<_> = barriers
                .iter()
                .filter(|b| b.0 == id)
                .map(|b| (b.1, b.2))
                .collect();
            assert_eq!(
                of_plane,
                [
                    (ResourceState::Common, ResourceState::ShaderResource),
                    (ResourceState::ShaderResource, ResourceState::Common),
                ]
            );
        }
    }

    for _ in 0..4 {
        assert_eq!(present_x(&window.queue, &planes), S_OK);
    }
    // The composed image and whatever the presenter keeps were made by the first frame.
    assert_eq!(window.stub.live_textures.load(Ordering::Acquire), textures);
    assert_eq!(
        window
            .queue
            .state
            .plane_state
            .composer
            .lock()
            .unwrap()
            .as_ref()
            .and_then(PlaneComposer::output),
        Some((1280, 720, Format::R8G8B8A8Unorm))
    );
    assert_eq!(window.stub.draw_calls.load(Ordering::Acquire), 5 * draws);
    assert_eq!(
        window
            .queue
            .state
            .plane_state
            .skipped
            .load(Ordering::Relaxed),
        0
    );
    // Five alike frames are one change.
    let (said, changes) = window.queue.state.plane_state.note.lock().unwrap().clone();
    assert_eq!(changes, 1);
    assert!(
        said.ends_with(
            "-> composed plane0 plane1 at 1280x720 of 1920x1080 R8G8B8A8Unorm, bottom first"
        ),
        "{said}"
    );
}

#[test]
fn a_plane_that_cannot_be_shown_is_counted_and_the_frame_still_goes_out() {
    let direct = window();
    let res = surface(&direct.host, 1920, 1080);
    assert_eq!(direct.queue.state.present_resource(&res), S_OK);

    // A null upper plane leaves one whole plane: today's path.
    let left_out = window();
    let res = surface(&left_out.host, 1920, 1080);
    let planes = [
        given_plane(res.as_void_ptr()),
        given_plane(std::ptr::null_mut()),
    ];
    assert_eq!(present_x(&left_out.queue, &planes), S_OK);
    assert_eq!(calls(&left_out), calls(&direct));
    assert_eq!(
        left_out
            .queue
            .state
            .plane_state
            .skipped
            .load(Ordering::Relaxed),
        1
    );

    // A null or dead bottom plane leaves the one above it.
    let no_access = NoAccessRegion::new();
    let dead = no_access.as_mut_ptr();
    let planes = [given_plane(dead), given_plane(res.as_void_ptr())];
    assert_eq!(present_x(&left_out.queue, &planes), S_OK);
    assert_eq!(left_out.queue.presented_frame_count(), 2);

    // With no plane left the call does what a present of the first plane alone does.
    let planes = [given_plane(std::ptr::null_mut()), given_plane(dead)];
    assert_eq!(present_x(&left_out.queue, &planes), E_INVALIDARG);
    assert_eq!(left_out.queue.presented_frame_count(), 2);
    assert_eq!(
        left_out
            .queue
            .state
            .plane_state
            .skipped
            .load(Ordering::Relaxed),
        4
    );
}

#[test]
fn a_value_without_a_public_meaning_is_composed_and_said_to_be_a_guess() {
    let window = window();
    let res = surface(&window.host, 1920, 1080);
    let upper = surface(&window.host, 1920, 1080);
    let mut odd = given_plane(upper.as_void_ptr());
    odd.color_space = 200;
    assert_eq!(
        present_x(&window.queue, &[given_plane(res.as_void_ptr()), odd]),
        S_OK
    );
    assert!(window.stub.draw_calls.load(Ordering::Acquire) >= 2);
    let (said, _) = window.queue.state.plane_state.note.lock().unwrap().clone();
    assert!(
        said.ends_with(
            "-> composed plane0 plane1 at 1280x720 of 1920x1080 R8G8B8A8Unorm, bottom \
             first; NOT UNDERSTOOD, so this is a guess: plane1 color_space=200; colour spaces \
             differ and nothing converts them (plane0=0, plane1=200)"
        ),
        "{said}"
    );
}

#[test]
fn a_plane_without_a_usable_rectangle_is_left_out_alone() {
    let window = window();
    let res = surface(&window.host, 1920, 1080);
    let upper = surface(&window.host, 1920, 1080);
    let mut outside = given_plane(upper.as_void_ptr());
    outside.source = Some([1920, 0, 2000, 100]);
    assert_eq!(
        present_x(&window.queue, &[given_plane(res.as_void_ptr()), outside]),
        S_OK
    );
    // The first plane is left, whole: its own present, one blit.
    assert_eq!(window.stub.draw_calls.load(Ordering::Acquire), 1);
    assert_eq!(
        window
            .queue
            .state
            .plane_state
            .skipped
            .load(Ordering::Relaxed),
        1
    );
    let (said, _) = window.queue.state.plane_state.note.lock().unwrap().clone();
    assert!(
        said.contains("plane1 skipped: source=[1920,0,2000,100] covers nothing"),
        "{said}"
    );

    let rect = |left, right| {
        PlaneArea::Rect(PlaneRect {
            left,
            top: 0,
            right,
            bottom: 8,
        })
    };
    // A source that reaches outside is clipped.
    assert_eq!(
        source_rect(rect(-4, 12), (8, 8)).unwrap(),
        rect(0, 8).rect()
    );
    assert_eq!(source_rect(PlaneArea::Unreadable, (8, 8)), Ok(None));
}

#[test]
fn what_a_title_was_seen_to_pass_fills_the_window_with_both_planes() {
    let window = window();
    let scene = surface(&window.host, 1920, 1080);
    let overlay = surface(&window.host, 3840, 2160);
    let mut planes = [
        given_plane(scene.as_void_ptr()),
        given_plane(overlay.as_void_ptr()),
    ];
    planes[0].source = Some([0, 0, 1920, 1080]);
    planes[1].source = Some([0, 0, 3840, 2160]);
    for plane in &mut planes {
        // 1.0f is 0x3F800000.
        plane.destination = Some([0, 0, 0x3F80_0000, 0x3F80_0000]);
    }
    assert_eq!(present_x(&window.queue, &planes), S_OK);
    let viewports: Vec<_> = window
        .stub
        .recorded_viewports
        .lock()
        .unwrap()
        .iter()
        .take(2)
        .map(|v| (v.x, v.y, v.width, v.height))
        .collect();
    assert_eq!(viewports, [(0.0, 0.0, 1280.0, 720.0); 2]);
    assert_eq!(
        window
            .queue
            .state
            .plane_state
            .skipped
            .load(Ordering::Relaxed),
        0
    );
    let (said, _) = window.queue.state.plane_state.note.lock().unwrap().clone();
    assert!(said.contains("floats=[0,0,1,1]"), "{said}");
    assert!(
        said.ends_with(
            "-> composed plane0 plane1 at 1280x720 of 3840x2160 R8G8B8A8Unorm, bottom first"
        ),
        "{said}"
    );
}

#[test]
fn planes_that_would_all_be_left_out_are_drawn_over_the_whole_output() {
    let window = window();
    let scene = surface(&window.host, 1920, 1080);
    let overlay = surface(&window.host, 1920, 1080);
    let mut planes = [
        given_plane(scene.as_void_ptr()),
        given_plane(overlay.as_void_ptr()),
    ];
    for plane in &mut planes {
        plane.destination = Some([0; 4]);
    }
    assert_eq!(present_x(&window.queue, &planes), S_OK);
    assert!(window.stub.draw_calls.load(Ordering::Acquire) >= 2);
    let (said, _) = window.queue.state.plane_state.note.lock().unwrap().clone();
    assert!(
        said.contains("composed plane0 plane1")
            && said.ends_with("every plane was left out: all drawn over the whole output"),
        "{said}"
    );
}

#[test]
fn a_destination_is_fractions_of_the_output_unless_it_cannot_be() {
    let of = |values: [i32; 4]| {
        let [left, top, right, bottom] = values;
        let area = PlaneArea::Rect(PlaneRect {
            left,
            top,
            right,
            bottom,
        });
        destination_of(area, (3840, 2160))
    };
    assert_eq!(
        of(fractions([0.0, 0.0, 1.0, 1.0])),
        Some((WHOLE_OUTPUT, None))
    );
    assert_eq!(
        of(fractions([-0.5, 0.25, 2.0, 0.75])),
        Some(([-0.5, 0.25, 2.0, 0.75], None))
    );
    // Empty as fractions is the one destination that shows nothing.
    assert_eq!(of([0; 4]), None);
    assert_eq!(of(fractions([0.5, 0.0, 0.5, 1.0])), None);
    // Whole numbers of pixels are denormal or not numbers as floats.
    let (pixels, odd) = of([-384, 0, 1920, 1080]).unwrap();
    assert_eq!(pixels, [-0.1, 0.0, 0.5, 0.5]);
    assert!(odd.is_some());
    for garbage in [
        fractions([0.0, 0.0, 100.0, 1.0]),
        fractions([f32::NAN, 0.0, 1.0, 1.0]),
    ] {
        let (whole, odd) = of(garbage).unwrap();
        assert_eq!(whole, WHOLE_OUTPUT);
        assert!(odd.is_some());
    }
    assert_eq!(
        destination_of(PlaneArea::Null, (8, 8)),
        Some((WHOLE_OUTPUT, None))
    );

    // A composed image is never larger than the output, and keeps its aspect.
    assert_eq!(composed_size((3840, 2160), None), (3840, 2160));
    assert_eq!(composed_size((3840, 2160), Some((1600, 900))), (1600, 900));
    assert_eq!(composed_size((3840, 2160), Some((1600, 1200))), (1600, 900));
    assert_eq!(
        composed_size((1920, 1080), Some((3840, 2160))),
        (1920, 1080)
    );
    assert_eq!(composed_size((1920, 1080), Some((0, 0))), (1920, 1080));
}

#[test]
fn a_plane_is_placed_by_its_rectangles() {
    let rect = |left, top, right, bottom| {
        Some(PlaneRect {
            left,
            top,
            right,
            bottom,
        })
    };
    let place = |source, destination| {
        placement((1920, 1080), source, destination, (3840, 2160)).map(|(v, s)| {
            (
                [v.x, v.y, v.width, v.height],
                [s.x, s.y, s.width as i32, s.height as i32],
            )
        })
    };
    assert_eq!(
        place(None, WHOLE_OUTPUT),
        Some(([0.0, 0.0, 3840.0, 2160.0], [0, 0, 3840, 2160]))
    );
    // The top left quarter of the resource over the whole output.
    assert_eq!(
        place(rect(0, 0, 960, 540), WHOLE_OUTPUT),
        Some(([0.0, 0.0, 7680.0, 4320.0], [0, 0, 3840, 2160]))
    );
    // The right half into the lower right quarter.
    assert_eq!(
        place(rect(960, 0, 1920, 1080), [0.5, 0.5, 1.0, 1.0]),
        Some(([0.0, 1080.0, 3840.0, 1080.0], [1920, 1080, 1920, 1080]))
    );
    // Partly outside the output, and wholly outside it.
    assert_eq!(
        place(None, [-0.25, 0.0, 0.25, 0.5]),
        Some(([-960.0, 0.0, 1920.0, 1080.0], [0, 0, 960, 1080]))
    );
    assert_eq!(place(None, [2.0, 0.0, 3.0, 1.0]), None);
    // A viewport no device takes.
    assert_eq!(place(rect(0, 0, 1, 1), WHOLE_OUTPUT), None);

    let sources = [((1920, 1080), None), ((3840, 2160), None)];
    assert_eq!(output_size(sources.into_iter()), (3840, 2160));
    let clipped = [((3840, 2160), rect(0, 0, 1920, 1080))];
    assert_eq!(output_size(clipped.into_iter()), (1920, 1080));
    assert!(is_whole((8, 8), None, WHOLE_OUTPUT, (8, 8)));
    assert!(!is_whole((8, 8), rect(0, 0, 4, 4), WHOLE_OUTPUT, (8, 8)));
    assert!(!is_whole((8, 8), None, [0.0, 0.0, 0.5, 0.5], (8, 8)));
}

#[test]
fn the_words_of_a_plane_are_copied_and_no_pointer_is_printed() {
    let no_access = NoAccessRegion::new();
    let source = [0i32, 0, 960, 540];
    let parameters = [
        D3D12XBOX_PRESENT_PLANE_PARAMETERS {
            color_space: 12,
            p_source_rects: source.as_ptr().cast(),
            _reserved: [0x3f80_0000, 0x1234_5678, 0x0000_7ff6, 5, 0, 0, 0],
            ..Default::default()
        },
        // Not aligned, and reserved without read access.
        D3D12XBOX_PRESENT_PLANE_PARAMETERS {
            p_source_rects: std::ptr::without_provenance(3),
            p_destination_rects: no_access.as_ptr(),
            ..Default::default()
        },
    ];
    // SAFETY: Two elements; the one readable rectangle pointer leads to four integers.
    let planes = unsafe { read_planes(parameters.as_ptr() as usize, 2) };
    assert_eq!(planes[0].color_space, 12);
    assert_eq!(area_text(planes[0].source), "[0,0,960,540]");
    assert_eq!(
        reserved_text(&planes[0].reserved),
        "3f800000 pointer pointer 00000005 00000000 00000000 00000000"
    );
    assert_eq!(planes[1].source, PlaneArea::Unreadable);
    assert_eq!(planes[1].destination, PlaneArea::Unreadable);
}

#[test]
fn a_rectangle_that_is_not_vouched_for_is_not_followed() {
    let no_access = NoAccessRegion::new();
    let window = window();
    let scene = surface(&window.host, 1920, 1080);
    let overlay = surface(&window.host, 1920, 1080);
    let resources = [[scene.as_void_ptr()], [overlay.as_void_ptr()]];
    // Aligned, in user space, and reserved without read access.
    let nowhere = no_access.as_ptr();
    let parameters = resources
        .each_ref()
        .map(|r| D3D12XBOX_PRESENT_PLANE_PARAMETERS {
            resource_count: 1,
            pp_resources: r.as_ptr(),
            p_source_rects: nowhere,
            p_destination_rects: nowhere,
            ..Default::default()
        });
    // SAFETY: A live queue and two parameters that outlive the call.
    let hr = unsafe {
        present::xbox_queue_present_x(
            window.queue.as_void_ptr(),
            parameters.len(),
            parameters.as_ptr() as usize,
            0,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(window.stub.draw_calls.load(Ordering::Acquire) >= 2);
    assert_eq!(
        window
            .queue
            .state
            .plane_state
            .skipped
            .load(Ordering::Relaxed),
        0
    );
    let (said, _) = window.queue.state.plane_state.note.lock().unwrap().clone();
    assert!(
        said.contains("composed plane0 plane1")
            && said.contains("plane1 source is unreadable: the whole resource"),
        "{said}"
    );
}

#[test]
fn multi_plane_present_does_not_dereference_unreadable_resource_arrays_before_read_planes() {
    let no_access = NoAccessRegion::new();
    let window = window();
    let upper = surface(&window.host, 1920, 1080);
    let upper_resources = [upper.as_void_ptr()];
    let bad_pp = no_access.as_ptr().cast::<*mut c_void>();
    let parameters = [
        D3D12XBOX_PRESENT_PLANE_PARAMETERS {
            resource_count: 1,
            pp_resources: bad_pp,
            ..Default::default()
        },
        D3D12XBOX_PRESENT_PLANE_PARAMETERS {
            resource_count: 1,
            pp_resources: upper_resources.as_ptr(),
            ..Default::default()
        },
    ];
    // SAFETY: Two parameters; plane 0's `pp_resources` points to a `NoAccess` page that must not
    // be dereferenced by `xbox_queue_present_x` or `read_planes`.
    let hr = unsafe {
        present::xbox_queue_present_x(
            window.queue.as_void_ptr(),
            parameters.len(),
            parameters.as_ptr() as usize,
            0,
        )
    };
    assert_eq!(hr, S_OK);
    assert_eq!(window.queue.presented_frame_count(), 1);
    assert_eq!(
        window
            .queue
            .state
            .plane_state
            .skipped
            .load(Ordering::Relaxed),
        1
    );
    let (said, _) = window.queue.state.plane_state.note.lock().unwrap().clone();
    assert!(
        said.contains("plane0 skipped: resource pointer is unreadable")
            && said.ends_with("-> plane1 alone, as it is"),
        "{said}"
    );

    // Trace texture IDs come strictly from `read_planes`'s validated output, even when plane 1's
    // `pp_resources` is unreadable.
    let reversed = [parameters[1], parameters[0]];
    // SAFETY: Two readable parameter structs; `read_planes` guards `pp_resources`.
    let read = unsafe { read_planes(parameters.as_ptr() as usize, 2) };
    let read_reversed = unsafe { read_planes(reversed.as_ptr() as usize, 2) };
    let expected = live_resource_texture_id(upper.as_void_ptr());
    assert!(expected.is_some());
    assert_eq!(present::trace_plane_texture_ids(&read), (None, expected));
    assert_eq!(
        present::trace_plane_texture_ids(&read_reversed),
        (expected, None)
    );
}

#[test]
fn host_unsampleable_plane_is_skipped_and_usage_check_is_cached() {
    let direct = window();
    let res = surface(&direct.host, 1920, 1080);
    // `calls` counts the textures too, so both windows have the plane that is left out.
    let _left_out = surface_with_sampled(&direct.host, 1920, 1080, false);
    assert_eq!(direct.queue.state.present_resource(&res), S_OK);

    // Plane 1 has no D3D12 DENY_SHADER_RESOURCE flag, but its host texture lacks `sampled`.
    let left_out = window();
    let scene = surface(&left_out.host, 1920, 1080);
    let unsampleable = surface_with_sampled(&left_out.host, 1920, 1080, false);
    let planes = [
        given_plane(scene.as_void_ptr()),
        given_plane(unsampleable.as_void_ptr()),
    ];
    assert_eq!(present_x(&left_out.queue, &planes), S_OK);
    assert_eq!(calls(&left_out), calls(&direct));
    assert!(
        left_out
            .queue
            .state
            .plane_state
            .composer
            .lock()
            .unwrap()
            .is_none()
    );
    assert_eq!(
        left_out
            .queue
            .state
            .plane_state
            .skipped
            .load(Ordering::Relaxed),
        1
    );
    let (said, _) = left_out
        .queue
        .state
        .plane_state
        .note
        .lock()
        .unwrap()
        .clone();
    assert!(
        said.contains("plane1 skipped: host texture cannot be sampled")
            && said.ends_with("-> plane0 alone, as it is"),
        "{said}"
    );

    // Steady-state multi-plane presents query `host.texture_desc` at most once per texture.
    let stub = StubSwapchainHost::new(true);
    let host: Arc<dyn HostGpu> = stub.clone();
    let queue = queue_on(&host);
    let sink = Arc::new(FrameSink::new());
    let _readback = sink.acquire_continuous_readback();
    queue.set_frame_sink(Some(sink));
    let bottom = surface(&host, 960, 540);
    let top = surface(&host, 1920, 1080);
    let pair = [
        given_plane(bottom.as_void_ptr()),
        given_plane(top.as_void_ptr()),
    ];
    for _ in 0..5 {
        assert_eq!(present_x(&queue, &pair), S_OK);
    }
    assert_eq!(stub.texture_desc_calls.load(Ordering::Acquire), 2);
}

#[test]
fn output_size_ignores_left_out_planes_and_takes_direct_path_for_one_whole_plane() {
    let direct = window();
    let res = surface(&direct.host, 1920, 1080);
    // `calls` counts the textures too, so both windows have the plane that is left out.
    let _left_out = surface(&direct.host, 3840, 2160);
    assert_eq!(direct.queue.state.present_resource(&res), S_OK);

    // A larger upper plane that is left out (empty destination) must not inflate the output size
    // or force the smaller remaining whole plane through composition.
    let left_out = window();
    let scene = surface(&left_out.host, 1920, 1080);
    let skipped_big = surface(&left_out.host, 3840, 2160);
    let mut empty_top = given_plane(skipped_big.as_void_ptr());
    empty_top.destination = Some([0; 4]);
    let planes = [given_plane(scene.as_void_ptr()), empty_top];
    assert_eq!(present_x(&left_out.queue, &planes), S_OK);
    assert_eq!(calls(&left_out), calls(&direct));
    assert!(
        left_out
            .queue
            .state
            .plane_state
            .composer
            .lock()
            .unwrap()
            .is_none()
    );
    let (said, _) = left_out
        .queue
        .state
        .plane_state
        .note
        .lock()
        .unwrap()
        .clone();
    assert!(said.ends_with("-> plane0 alone, as it is"), "{said}");

    // Same when the larger plane is left out because it is never written (`Undefined`).
    let unwritten = window();
    let scene2 = surface(&unwritten.host, 1920, 1080);
    let big_undefined = surface(&unwritten.host, 3840, 2160);
    big_undefined
        .state
        .inner
        .set_tracked_texture_state(ResourceState::Undefined);
    assert_eq!(
        present_x(
            &unwritten.queue,
            &[
                given_plane(scene2.as_void_ptr()),
                given_plane(big_undefined.as_void_ptr()),
            ],
        ),
        S_OK
    );
    assert_eq!(calls(&unwritten), calls(&direct));
    assert!(
        unwritten
            .queue
            .state
            .plane_state
            .composer
            .lock()
            .unwrap()
            .is_none()
    );

    // With two drawn planes plus a larger skipped third plane, the composed output uses only the
    // drawn planes' size (1920x1080, not 3840x2160).
    let stub = StubSwapchainHost::new(true);
    let host: Arc<dyn HostGpu> = stub.clone();
    let queue = queue_on(&host);
    let sink = Arc::new(FrameSink::new());
    let _readback = sink.acquire_continuous_readback();
    queue.set_frame_sink(Some(sink));
    let p0 = surface(&host, 960, 540);
    let p1 = surface(&host, 1920, 1080);
    let p2 = surface_with_sampled(&host, 3840, 2160, false);
    assert_eq!(
        present_x(
            &queue,
            &[
                given_plane(p0.as_void_ptr()),
                given_plane(p1.as_void_ptr()),
                given_plane(p2.as_void_ptr()),
            ],
        ),
        S_OK
    );
    assert_eq!(
        queue
            .state
            .plane_state
            .composer
            .lock()
            .unwrap()
            .as_ref()
            .and_then(PlaneComposer::output),
        Some((1920, 1080, Format::R8G8B8A8Unorm))
    );
}

/// Pictures on a real Vulkan device: lavapipe in CI. Without a device there is nothing to
/// check.
#[test]
fn composed_pictures() {
    use gantry_host::context::{Context, validation_errors};
    use gantry_host::vkhost::VkHost;
    use gantry_host_api::command::{Barrier, CommandListKind, SubmitDesc};
    use gantry_host_api::resource::{SubresourceRange, TextureAspect, TextureViewDesc};

    let skipped = || {
        use std::io::Write as _;
        let _ = writeln!(
            std::io::stderr(),
            "composed_pictures: no Vulkan device, nothing was checked"
        );
    };
    // With the validation layer where the machine has it.
    let context = Context::new(true, None, None).or_else(|_| Context::new(false, None, None));
    let Ok(context) = context else {
        return skipped();
    };
    let Ok(host) = VkHost::new(context) else {
        return skipped();
    };
    let host: Arc<dyn HostGpu> = Arc::new(host);
    let errors = validation_errors();

    // A plane filled with one colour, alpha included.
    let filled = |width, height, color: [f32; 4]| {
        let resource = surface(&host, width, height);
        let ResourceHandle::Texture { id, format } = resource.state.inner.handle else {
            panic!("a texture");
        };
        let view = host
            .create_texture_view(&TextureViewDesc::level_zero(id, format))
            .expect("view");
        let list = host
            .create_command_list(CommandListKind::Graphics)
            .expect("list");
        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        let (common, target) = (ResourceState::Common, ResourceState::RenderTarget);
        host.begin_command_list(list).expect("begin");
        host.barriers(list, &[Barrier::texture(id, whole, common, target)])
            .expect("to target");
        host.clear_render_target(list, view, color).expect("clear");
        host.barriers(list, &[Barrier::texture(id, whole, target, common)])
            .expect("back");
        host.end_command_list(list).expect("end");
        host.submit(&SubmitDesc::new(&[list])).expect("submit");
        host.wait_idle().expect("idle");
        host.destroy_command_list(list);
        host.destroy_texture_view(view);
        resource
    };
    // What the readback path hands to screenshots and frame dumps.
    let picture = |planes: &[Given]| {
        let queue = queue_on(&host);
        let sink = Arc::new(FrameSink::new());
        queue.set_frame_sink(Some(Arc::clone(&sink)));
        let _readback = sink.acquire_continuous_readback();
        assert_eq!(present_x(&queue, planes), S_OK);
        queue.flush_readback().expect("flush");
        let frame = sink.latest_frame().expect("a frame");
        (frame.width, frame.height, frame.rgba8)
    };
    let assert_pixels = |picture: &(u32, u32, Vec<u8>), expected: &dyn Fn(u32, u32) -> [u8; 4]| {
        let (width, height, pixels) = picture;
        for (at, pixel) in (0u32..).zip(pixels.chunks_exact(4)) {
            let (x, y) = (at % width, at / width);
            let wanted = expected(x, y);
            assert!(
                pixel.iter().zip(wanted).all(|(a, b)| a.abs_diff(b) <= 1),
                "({x},{y}) of {width}x{height}: {pixel:?}, not {wanted:?}"
            );
        }
    };

    // The scene leaves alpha at zero: as the bottom plane it keeps its colour.
    let scene = filled(8, 8, [1.0, 0.0, 0.0, 0.0]);
    let clear = filled(8, 8, [0.0, 0.0, 0.0, 0.0]);
    let opaque = filled(8, 8, [0.0, 1.0, 0.0, 1.0]);
    let half = filled(8, 8, [0.0, 0.5, 0.0, 0.5]);
    for (upper, wanted) in [
        (&clear, [255, 0, 0, 255]),
        (&opaque, [0, 255, 0, 255]),
        // Premultiplied: the upper colour is added to half of the lower one.
        (&half, [128, 128, 0, 255]),
    ] {
        let composed = picture(&[
            given_plane(scene.as_void_ptr()),
            given_plane(upper.as_void_ptr()),
        ]);
        assert_eq!((composed.0, composed.1), (8, 8));
        assert_pixels(&composed, &|_, _| wanted);
    }

    // A smaller scene fills the output; the upper plane sits where its rectangle says.
    let small = filled(4, 4, [1.0, 0.0, 0.0, 1.0]);
    let mut corner = given_plane(opaque.as_void_ptr());
    corner.destination = Some(fractions([0.5, 0.5, 1.0, 1.0]));
    let composed = picture(&[given_plane(small.as_void_ptr()), corner]);
    assert_eq!((composed.0, composed.1), (8, 8));
    assert_pixels(&composed, &|x, y| {
        if x >= 4 && y >= 4 {
            [0, 255, 0, 255]
        } else {
            [255, 0, 0, 255]
        }
    });

    // What a title was seen to pass: a smaller scene under a plane of the output's size.
    let scene_hd = filled(1920, 1080, [1.0, 0.0, 0.0, 1.0]);
    let overlay_uhd = filled(3840, 2160, [0.0, 0.5, 0.0, 0.5]);
    let mut planes = [
        given_plane(scene_hd.as_void_ptr()),
        given_plane(overlay_uhd.as_void_ptr()),
    ];
    planes[0].source = Some([0, 0, 1920, 1080]);
    planes[1].source = Some([0, 0, 3840, 2160]);
    for plane in &mut planes {
        plane.destination = Some(fractions([0.0, 0.0, 1.0, 1.0]));
    }
    let composed = picture(&planes);
    assert_eq!((composed.0, composed.1), (3840, 2160));
    assert_pixels(&composed, &|_, _| [128, 128, 0, 255]);

    // One plane is presented as it is, alpha and all.
    let alone = picture(&[given_plane(scene.as_void_ptr())]);
    assert_pixels(&alone, &|_, _| [255, 0, 0, 0]);
    assert_eq!(validation_errors(), errors, "the validation layer objected");
    {
        use std::io::Write as _;
        let _ = writeln!(
            std::io::stderr(),
            "composed_pictures: checked on {}",
            host.adapter_info().name
        );
    }
}

#[test]
fn plane_access_cache_reuses_host_region_and_respects_tracked_noaccess_guest_range() {
    use crate::exports::{GuestVirtualAllocation, VirtualAllocationQueryCallback};
    use std::sync::atomic::AtomicUsize;

    let mut rects = [[0i32, 0, 100, 100], [10, 20, 30, 40]];
    let tracked_addr = std::ptr::from_mut(&mut rects[1]) as usize;
    let query_calls = Arc::new(AtomicUsize::new(0));
    let query_calls_cb = Arc::clone(&query_calls);
    // Mark `rects[1]` as tracked guest memory with PAGE_NOACCESS (0x01) even though it lies on
    // the same readable OS stack page as `rects[0]`.
    let query: VirtualAllocationQueryCallback = Arc::new(move |at| {
        query_calls_cb.fetch_add(1, Ordering::Relaxed);
        (at >= tracked_addr && at < tracked_addr + size_of::<[i32; 4]>()).then_some(
            GuestVirtualAllocation {
                allocation_base: tracked_addr,
                allocation_size: size_of::<[i32; 4]>(),
                region_base: tracked_addr,
                region_size: size_of::<[i32; 4]>(),
                committed: true,
                protection: 0x01, // PAGE_NOACCESS
                is_physical: false,
            },
        )
    });
    let no_access = NoAccessRegion::new();
    let mut access = super::read::PlaneAccessCache::with_query(Some(query));
    // First probe warms the host accessible region cache for the stack page.
    assert_eq!(
        access.access_of(
            std::ptr::from_ref(&rects[0]) as usize,
            size_of::<[i32; 4]>()
        ),
        Some(true)
    );
    // Second probe hits the host accessible region cache for another range on the same page.
    assert_eq!(
        access.access_of(
            std::ptr::from_ref(&rects[0]) as usize,
            size_of::<[i32; 4]>()
        ),
        Some(true)
    );
    // Tracked guest memory on that same OS page MUST still be rejected by guest page protection.
    assert_eq!(
        access.access_of(tracked_addr, size_of::<[i32; 4]>()),
        Some(false)
    );
    // Inaccessible host region is also cached for repeated probes.
    let bad = no_access.as_ptr() as usize;
    assert_eq!(access.access_of(bad, size_of::<[i32; 4]>()), Some(false));
    assert_eq!(
        access.access_of(bad + 16, size_of::<[i32; 4]>()),
        Some(false)
    );
    assert!(query_calls.load(Ordering::Relaxed) >= 5);
}
