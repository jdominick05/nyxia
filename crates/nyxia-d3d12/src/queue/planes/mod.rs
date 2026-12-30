//! The planes of a `PresentX` call with more than one: composing them into one image.
//!
//! The layout of a plane's parameters is the one in [`crate::queue`]'s
//! `D3D12XBOX_PRESENT_PLANE_PARAMETERS`. No
//! public document found describes how the console puts the planes together, so the rules here
//! come from Microsoft's public documentation of Windows multiplane overlays, from what a title
//! was seen to pass, and from inference where neither says anything.
//!
//! Documented for Windows multiplane overlays (learn.microsoft.com, "Multiplane overlay hardware
//! requirements" and `DXGI_DDI_MULTIPLANE_OVERLAY_BLEND`):
//! - A plane's source rectangle is clipped out of its resource, scaled to its destination
//!   rectangle with filtering, and then blended.
//! - Blending is source over destination with premultiplied alpha.
//! - Outside its destination rectangle a plane is transparent; what no plane covers is black.
//!
//! Inferred:
//! - The planes are listed bottom first ([`draw_order`]). A title passes a smaller first plane and
//!   a second one of the output's size, the usual scaled scene under a native overlay (compare
//!   DXGI's overlapping swap chains). Windows' driver interface numbers its layers the other way
//!   round, top first.
//! - A rectangle pointer leads to four values per resource, as the member names suggest. The
//!   source is a `D3D12_RECT` in pixels of the resource. The destination is left, top, right and
//!   bottom as `float` fractions of the output (a title was seen to pass `0, 0, 1, 1`).
//! - A missing rectangle means the whole resource, or the whole output.
//! - The output has the size of the largest source.
//! - Colour spaces need no conversion: each plane's values are blended as they are.
//!
//! What a plane carries that none of this explains is logged as not understood, and the planes are
//! still composed by the fields that are: the first plane alone is known to be wrong for a call
//! with several. The one exception is a plane naming several resources. A misreading must not end
//! in a black frame: a plane is not left out for its destination unless that is empty, and when
//! every plane would be left out they are all drawn over the whole output.
//!
//! A rectangle pointer is followed only when the title's memory or the host's mappings vouch for
//! it. One that is not vouched for counts as not given: the whole resource, or the whole output.
//!
//! A call with one plane does not come here.

mod place;
mod read;

// The tests pass rectangles on the stack, which only a host with a mapping query vouches for.
#[cfg(all(test, any(windows, target_os = "linux")))]
mod tests;

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use gantry_host_api::resource::{Format, ResourceState};
use gantry_host_api::{GpuError, TextureId};

use crate::com::{DXGI_ERROR_DEVICE_REMOVED, E_INVALIDARG, HRESULT};
use crate::frame_cost::{self, Category};
use crate::native_present::compose::{Layer, PlaneComposer};
use crate::resource::{ID3D12Resource, ResourceHandle};
use crate::types::D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;

use super::diag::emit_queue_diag_line;
use super::present::live_resource_texture_id;
use super::{CommandQueueState, validate_presentable_resource};

#[cfg(all(test, any(windows, target_os = "linux")))]
use place::destination_of;
use place::{
    Destination, Draw, WHOLE_OUTPUT, composed_size, is_whole, output_size, parse_destination,
    placement, source_rect,
};
pub(in crate::queue) use read::{Plane, read_planes};
use read::{PlaneArea, area_text, destination_text, reserved_text};

/// What a queue keeps for calls with more than one plane.
#[derive(Default)]
pub(super) struct PlaneState {
    /// Draws the planes into one image; made at the first such call.
    composer: Mutex<Option<PlaneComposer>>,
    /// Planes left out.
    skipped: AtomicU64,
    /// What the last call was said to be, and how often that changed.
    note: Mutex<(String, u64)>,
}

/// What the plane's resource is, without its address.
fn describe_resource(resource: *mut c_void) -> String {
    if resource.is_null() {
        return "resource=null".to_string();
    }
    let Some(texture) = live_resource_texture_id(resource) else {
        return "resource=dead_or_not_a_texture".to_string();
    };
    // SAFETY: `live_resource_texture_id` found it non-null, aligned and registered.
    let Some(live) = (unsafe { ID3D12Resource::from_raw(resource) }) else {
        return "resource=dead_or_not_a_texture".to_string();
    };
    let desc = live.state.inner.desc;
    let format = match live.state.inner.handle {
        ResourceHandle::Texture { format, .. } => format!("{format:?}"),
        ResourceHandle::Buffer(_) => "buffer".to_string(),
    };
    format!(
        "texture={texture} size={}x{} dxgi_format={} host_format={format} flags={:#x} mips={} \
         samples={} state={:?}",
        desc.width,
        desc.height,
        desc.format,
        desc.flags,
        desc.mip_levels,
        desc.sample_desc.count,
        live.state.inner.current_texture_state(),
    )
}

/// The planes in the order they are drawn, bottom first. Inferred: see the module notes.
fn draw_order(count: usize) -> impl Iterator<Item = usize> {
    0..count
}

/// A plane whose resource can be shown.
struct Shown<'a> {
    /// The plane's number in the call.
    index: usize,
    resource: &'a ID3D12Resource,
    texture: TextureId,
    width: u32,
    height: u32,
    format: Format,
    state: ResourceState,
}

/// `DXGI_COLOR_SPACE_TYPE` values that describe RGB, from its public documentation.
const RGB_COLOR_SPACES: [u32; 8] = [0, 1, 2, 3, 12, 14, 17, 18];

/// The values of a plane that nothing public gives a meaning.
fn strange_values(index: usize, plane: &Plane, strange: &mut Vec<String>) {
    if !RGB_COLOR_SPACES.contains(&plane.color_space) {
        strange.push(format!("plane{index} color_space={}", plane.color_space));
    }
    if plane.reserved != [0; 7] {
        strange.push(format!(
            "plane{index} words=[{}]",
            reserved_text(&plane.reserved)
        ));
    }
}

impl CommandQueueState {
    /// Count a plane that is left out, and note why.
    fn skip_plane(&self, plane: usize, reason: &str, notes: &mut Vec<String>) {
        self.plane_state.skipped.fetch_add(1, Ordering::Relaxed);
        notes.push(format!("plane{plane} skipped: {reason}"));
    }

    /// Say what the planes of a call were shown as, when that is not what was last said. Buffers
    /// that take turns read alike: no address and no texture number is part of it.
    fn note_planes(&self, notes: &[String], shown_as: &str) {
        let text = format!("{}; -> {shown_as}", notes.join("; "));
        let mut said = self
            .plane_state
            .note
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if said.0 == text {
            return;
        }
        said.1 += 1;
        if said.1 <= 32 || said.1.is_power_of_two() {
            emit_queue_diag_line(&format!(
                "[nyxia-d3d12] PresentX planes (change={}): {text}",
                said.1
            ));
        }
        said.0 = text;
    }

    /// The planes that can be shown, in drawing order.
    fn shown_planes<'a>(
        &self,
        planes: &[Plane],
        notes: &mut Vec<String>,
        strange: &mut Vec<String>,
    ) -> Vec<Shown<'a>> {
        let mut shown = Vec::with_capacity(planes.len());
        for index in draw_order(planes.len()) {
            let plane = &planes[index];
            if plane.unreadable {
                self.skip_plane(index, "resource pointer is unreadable", notes);
                continue;
            }
            if plane.resource.is_null() {
                self.skip_plane(index, "null", notes);
                continue;
            }
            if live_resource_texture_id(plane.resource).is_none() {
                self.skip_plane(index, "dead or not a texture", notes);
                continue;
            }
            // SAFETY: `live_resource_texture_id` found it non-null, aligned and registered, and
            // the title keeps a plane's resource alive for the call.
            let Some(resource) = (unsafe { ID3D12Resource::from_raw(plane.resource) }) else {
                self.skip_plane(index, "dead or not a texture", notes);
                continue;
            };
            let Ok((texture, width, height, format)) =
                validate_presentable_resource(&self.host, resource)
            else {
                let what = describe_resource(plane.resource);
                self.skip_plane(index, &format!("not presentable ({what})"), notes);
                continue;
            };
            strange_values(index, plane, strange);
            let state = resource.state.inner.current_texture_state();
            notes.push(format!(
                "plane{index} {width}x{height} {format:?} source={} destination={} \
                 color_space={}",
                area_text(plane.source),
                destination_text(plane.destination),
                plane.color_space,
            ));
            shown.push(Shown {
                index,
                resource,
                texture,
                width,
                height,
                format,
                state,
            });
        }
        shown
    }

    /// Say what a call's planes were shown as, and what about them was not understood.
    fn note_shown(&self, notes: &[String], strange: &[String], shown_as: &str) {
        if strange.is_empty() {
            self.note_planes(notes, shown_as);
        } else {
            self.note_planes(
                notes,
                &format!(
                    "{shown_as}; NOT UNDERSTOOD, so this is a guess: {}",
                    strange.join("; ")
                ),
            );
        }
    }

    /// No plane is left: do what a present of the first plane alone does.
    fn present_first_alone(&self, planes: &[Plane]) -> HRESULT {
        let first = planes.first().map_or(std::ptr::null_mut(), |p| p.resource);
        if live_resource_texture_id(first).is_none() {
            return E_INVALIDARG;
        }
        // SAFETY: `live_resource_texture_id` found it non-null, aligned and registered.
        unsafe { ID3D12Resource::from_raw(first) }
            .map_or(E_INVALIDARG, |resource| self.present_resource(resource))
    }

    /// The planes to draw, by the rules for their host usage and rectangles. If rectangle rules
    /// leave out every plane that can be sampled, all of those are drawn over the whole output
    /// instead.
    fn planes_to_draw(
        &self,
        planes: &[Plane],
        shown: &[Shown<'_>],
        notes: &mut Vec<String>,
        strange: &mut Vec<String>,
    ) -> Result<Vec<Draw>, HRESULT> {
        let mut draws = Vec::with_capacity(shown.len());
        let mut sampled = Vec::with_capacity(shown.len());
        for (at, plane) in shown.iter().enumerate() {
            if plane.state == ResourceState::Undefined {
                // Never written: there is nothing to sample.
                self.skip_plane(plane.index, "never written", notes);
                continue;
            }
            if plane.resource.state.inner.desc.flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE != 0
            {
                self.skip_plane(plane.index, "denies shader access", notes);
                continue;
            }
            match plane.resource.state.inner.is_host_texture_sampled() {
                Ok(true) => {}
                Ok(false) => {
                    self.skip_plane(plane.index, "host texture cannot be sampled", notes);
                    continue;
                }
                Err(GpuError::DeviceLost) => return Err(DXGI_ERROR_DEVICE_REMOVED),
                Err(err) => {
                    self.skip_plane(
                        plane.index,
                        &format!("host texture cannot be queried: {err}"),
                        notes,
                    );
                    continue;
                }
            }
            sampled.push(at);
            let given = &planes[plane.index];
            let source = match source_rect(given.source, (plane.width, plane.height)) {
                Ok(source) => source,
                Err(why) => {
                    self.skip_plane(plane.index, &why, notes);
                    continue;
                }
            };
            if given.source == PlaneArea::Unreadable {
                strange.push(format!(
                    "plane{} source is unreadable: the whole resource",
                    plane.index
                ));
            }
            let Some((destination, odd)) = parse_destination(given.destination) else {
                self.skip_plane(plane.index, "destination is empty", notes);
                continue;
            };
            if let Some(odd) = odd {
                strange.push(format!("plane{} {odd}", plane.index));
            }
            draws.push(Draw {
                at,
                source,
                destination,
            });
        }
        if draws.is_empty() && !sampled.is_empty() {
            strange.push("every plane was left out: all drawn over the whole output".to_string());
            draws.extend(sampled.into_iter().map(|at| Draw {
                at,
                source: None,
                destination: Destination::Fractions(WHOLE_OUTPUT),
            }));
        }
        Ok(draws)
    }

    /// Present the planes of one call as one image. A plane that cannot be shown is left out and
    /// counted, and the others are shown.
    pub(super) fn present_planes(&self, planes: &[Plane]) -> HRESULT {
        let mut notes = Vec::with_capacity(planes.len() + 1);
        let mut strange = Vec::new();
        let shown = self.shown_planes(planes, &mut notes, &mut strange);
        let Some(bottom) = shown.first() else {
            self.note_shown(&notes, &strange, "no plane is left: the first one alone");
            return self.present_first_alone(planes);
        };
        let _cost = frame_cost::scope(Category::Present);
        let alone = |plane: &Shown<'_>| {
            self.present_image(
                plane.texture,
                plane.width,
                plane.height,
                plane.format,
                plane.state,
                plane.resource,
            )
        };
        // Nothing to draw when nobody takes the pixels.
        let Some(sink) = self.resolve_frame_sink().filter(|sink| {
            (sink.native_presenter().is_some() || sink.needs_readback())
                && !sink.is_quiet_exit()
                && !sink.is_stop_requested()
        }) else {
            return alone(bottom);
        };
        if let Some(many) = shown.iter().find(|p| planes[p.index].resource_count > 1) {
            strange.push(format!(
                "plane{} resources={}",
                many.index, planes[many.index].resource_count
            ));
            self.note_shown(
                &notes,
                &strange,
                &format!("plane{} alone, not composed", bottom.index),
            );
            return alone(bottom);
        }
        let space = planes[bottom.index].color_space;
        if let Some(other) = shown.iter().find(|p| planes[p.index].color_space != space) {
            strange.push(format!(
                "colour spaces differ and nothing converts them (plane{}={space}, plane{}={})",
                bottom.index, other.index, planes[other.index].color_space
            ));
        }

        let mut draws = match self.planes_to_draw(planes, &shown, &mut notes, &mut strange) {
            Ok(draws) => draws,
            Err(hr) => return hr,
        };
        // A frame that is read back keeps the output's size; one only shown in a window need not.
        // Queried lazily at most once if composition is actually needed.
        let mut window: Option<Option<(u32, u32)>> = None;
        let (output, size, layers, layer_planes, format) = loop {
            if draws.is_empty() {
                let shown_as = format!("no plane can be drawn: plane{} alone", bottom.index);
                self.note_shown(&notes, &strange, &shown_as);
                return alone(bottom);
            }
            let output = output_size(draws.iter().map(|draw| {
                let plane = &shown[draw.at];
                ((plane.width, plane.height), draw.source)
            }));
            if let [only] = draws.as_slice() {
                let plane = &shown[only.at];
                let size = (plane.width, plane.height);
                if is_whole(
                    size,
                    only.source,
                    only.destination.fractions(output),
                    output,
                ) {
                    let shown_as = format!("plane{} alone, as it is", plane.index);
                    self.note_shown(&notes, &strange, &shown_as);
                    return alone(plane);
                }
            }
            let win = *window.get_or_insert_with(|| {
                sink.native_presenter()
                    .filter(|_| !sink.needs_readback())
                    .map(|presenter| {
                        // The answer can wait for a present on another thread.
                        let _lock = frame_cost::scope(Category::PresentLock);
                        let info = presenter.info();
                        (info.width, info.height)
                    })
            });
            let size = composed_size(output, win);
            let mut layers = Vec::with_capacity(draws.len());
            let mut layer_planes = Vec::with_capacity(draws.len());
            let mut kept = Vec::with_capacity(draws.len());
            let mut placement_strange = Vec::new();
            for &draw in &draws {
                let plane = &shown[draw.at];
                let of = (plane.width, plane.height);
                let destination = draw.destination.fractions(output);
                let mut placed = placement(of, draw.source, destination, size);
                if placed.is_none() {
                    placed = placement(of, draw.source, WHOLE_OUTPUT, size);
                    if placed.is_some() {
                        placement_strange.push(format!(
                            "plane{} destination cannot be drawn: the whole output",
                            plane.index
                        ));
                    }
                }
                let Some((viewport, scissor)) = placed else {
                    self.skip_plane(plane.index, "scale is beyond the device", &mut notes);
                    continue;
                };
                kept.push(draw);
                layer_planes.push(plane.index);
                layers.push(Layer {
                    texture: plane.texture,
                    sample_format: crate::native_present::linear_partner_format(plane.format),
                    state: plane.state,
                    viewport,
                    scissor,
                });
            }
            if kept.len() == draws.len() {
                strange.extend(placement_strange);
                let format = if kept
                    .iter()
                    .any(|draw| shown[draw.at].format == Format::R10G10B10A2Unorm)
                {
                    Format::R10G10B10A2Unorm
                } else {
                    Format::R8G8B8A8Unorm
                };
                break (output, size, layers, layer_planes, format);
            }
            draws = kept;
        };

        let composed = {
            let composer = &self.plane_state.composer;
            let mut guard = composer.lock().unwrap_or_else(|p| p.into_inner());
            let composer =
                guard.get_or_insert_with(|| PlaneComposer::new(std::sync::Arc::clone(&self.host)));
            composer.compose(&layers, size.0, size.1, format)
        };
        match composed {
            Ok((texture, failed)) => {
                for (layer, err) in &failed {
                    let why = format!("no descriptor for it: {err}");
                    self.skip_plane(layer_planes[*layer], &why, &mut notes);
                }
                let drawn: String = layer_planes
                    .iter()
                    .enumerate()
                    .filter(|(layer, _)| failed.iter().all(|(f, _)| f != layer))
                    .map(|(_, index)| format!(" plane{index}"))
                    .collect();
                self.note_shown(
                    &notes,
                    &strange,
                    &format!(
                        "composed{drawn} at {}x{} of {}x{} {format:?}, bottom first",
                        size.0, size.1, output.0, output.1
                    ),
                );
                self.present_image(
                    texture,
                    size.0,
                    size.1,
                    format,
                    ResourceState::ShaderResource,
                    // For the frame inspector, which reads resources: the bottom plane's.
                    bottom.resource,
                )
            }
            Err(GpuError::DeviceLost) => DXGI_ERROR_DEVICE_REMOVED,
            Err(err) => {
                let shown_as = format!("plane{} alone, composing failed: {err}", bottom.index);
                self.note_shown(&notes, &strange, &shown_as);
                alone(bottom)
            }
        }
    }
}
