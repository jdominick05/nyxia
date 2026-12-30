//! Copying a call's planes out of guest memory, and writing what they held.

use std::ffi::c_void;

use crate::device::xbox_slots::committed::may_access;
use crate::exports::D3D12RuntimeContext;
use crate::queue::D3D12XBOX_PRESENT_PLANE_PARAMETERS;

use super::place::MAX_EXTENT;

/// A source or destination rectangle of a plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PlaneRect {
    pub(super) left: i32,
    pub(super) top: i32,
    pub(super) right: i32,
    pub(super) bottom: i32,
}

impl PlaneRect {
    /// All of something of `size`.
    pub(super) fn of((width, height): (u32, u32)) -> Self {
        Self {
            left: 0,
            top: 0,
            right: width.min(MAX_EXTENT) as i32,
            bottom: height.min(MAX_EXTENT) as i32,
        }
    }

    /// The part inside `outer`, which may be empty.
    pub(super) fn within(self, outer: Self) -> Self {
        Self {
            left: self.left.max(outer.left),
            top: self.top.max(outer.top),
            right: self.right.min(outer.right),
            bottom: self.bottom.min(outer.bottom),
        }
    }

    pub(super) fn width(self) -> i64 {
        i64::from(self.right) - i64::from(self.left)
    }

    pub(super) fn height(self) -> i64 {
        i64::from(self.bottom) - i64::from(self.top)
    }
}

/// What a plane's rectangle pointer led to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PlaneArea {
    /// A null pointer.
    Null,
    /// A pointer that does not look like readable memory, so nothing was read.
    Unreadable,
    Rect(PlaneRect),
}

impl PlaneArea {
    pub(super) fn rect(self) -> Option<PlaneRect> {
        match self {
            Self::Rect(rect) => Some(rect),
            Self::Null | Self::Unreadable => None,
        }
    }
}

/// One plane of a call, copied out of guest memory.
#[derive(Clone, Copy, Debug)]
pub(in crate::queue) struct Plane {
    pub(super) resource_count: u32,
    /// The first resource, or null.
    pub(super) resource: *mut c_void,
    /// The array of resources could not be read.
    pub(super) unreadable: bool,
    pub(super) source: PlaneArea,
    pub(super) destination: PlaneArea,
    pub(super) color_space: u32,
    pub(super) reserved: [u32; 7],
}

/// Whether `len` bytes at `address` are user-space addresses.
fn in_user_space(address: usize, len: usize) -> bool {
    let last = address.saturating_add(len - 1);
    address >= 0x1_0000 && (last as u64) < 0x0000_8000_0000_0000
}

/// Whether the title's memory, or else the host's mappings, vouch for reading a range. Where
/// neither can say, it is not read.
fn vouched_readable(address: usize, len: usize) -> bool {
    let query =
        D3D12RuntimeContext::current().and_then(|context| context.virtual_allocation_query.clone());
    may_access(query.as_ref(), address, len, false) == Some(true)
}

/// Read a rectangle if `pointer` looks like readable memory.
///
/// The meaning of the pointer is inferred, so a wrong inference must not end in an access
/// violation: the address has to be an aligned user-space one that is vouched for as readable.
fn read_area(pointer: *const c_void) -> PlaneArea {
    if pointer.is_null() {
        return PlaneArea::Null;
    }
    let len = size_of::<[i32; 4]>();
    if !pointer.addr().is_multiple_of(align_of::<i32>())
        || !in_user_space(pointer.addr(), len)
        || !vouched_readable(pointer.addr(), len)
    {
        return PlaneArea::Unreadable;
    }
    // SAFETY: An aligned user-space address that is vouched for as readable over `len` bytes,
    // in memory the title keeps mapped for its own call.
    let [left, top, right, bottom] = unsafe { std::ptr::read(pointer.cast::<[i32; 4]>()) };
    PlaneArea::Rect(PlaneRect {
        left,
        top,
        right,
        bottom,
    })
}

/// Copy `count` planes starting at `parameters`.
///
/// # Safety
/// `parameters` must lead to `count` readable plane parameters whose non-null pointers lead to
/// at least one element each.
pub(in crate::queue) unsafe fn read_planes(parameters: usize, count: u32) -> Vec<Plane> {
    let first = parameters as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS;
    (0..count as usize)
        .map(|index| {
            // SAFETY: `index < count`; `read_unaligned` tolerates any alignment.
            let raw = unsafe { std::ptr::read_unaligned(first.wrapping_add(index)) };
            let named = raw.resource_count != 0 && !raw.pp_resources.is_null();
            // Read as a present of one plane reads it: only an address that cannot be one is
            // refused.
            let unreadable =
                named && !in_user_space(raw.pp_resources.addr(), size_of::<*mut c_void>());
            let resource = if !named || unreadable {
                std::ptr::null_mut()
            } else {
                // SAFETY: Non-null with at least one element.
                unsafe { std::ptr::read_unaligned(raw.pp_resources) }
            };
            Plane {
                resource_count: raw.resource_count,
                resource,
                unreadable,
                source: read_area(raw.p_source_rects),
                destination: read_area(raw.p_destination_rects),
                color_space: raw.color_space,
                reserved: raw._reserved,
            }
        })
        .collect()
}

pub(super) fn area_text(area: PlaneArea) -> String {
    match area {
        PlaneArea::Null => "null".to_string(),
        PlaneArea::Unreadable => "unreadable".to_string(),
        PlaneArea::Rect(r) => format!("[{},{},{},{}]", r.left, r.top, r.right, r.bottom),
    }
}

/// The four values of a rectangle read as floats.
pub(super) fn floats_of(rect: PlaneRect) -> [f32; 4] {
    [rect.left, rect.top, rect.right, rect.bottom].map(|v| f32::from_bits(v.cast_unsigned()))
}

/// A destination as it was passed, and as the floats it is read as.
pub(super) fn destination_text(area: PlaneArea) -> String {
    match area.rect() {
        Some(rect) => {
            let [left, top, right, bottom] = floats_of(rect);
            format!("{} floats=[{left},{top},{right},{bottom}]", area_text(area))
        }
        None => area_text(area),
    }
}

/// The words after the colour space, as hex. A pair that reads as a user-space pointer is not
/// printed.
pub(super) fn reserved_text(words: &[u32; 7]) -> String {
    let mut text: Vec<String> = words.iter().map(|w| format!("{w:08x}")).collect();
    // The pairs start at byte 0x30, the first 8-byte boundary after the colour space.
    for low in [1, 3, 5] {
        let value = u64::from(words[low]) | (u64::from(words[low + 1]) << 32);
        if (0x1_0000_0000..0x8000_0000_0000).contains(&value) {
            text[low] = "pointer".to_string();
            text[low + 1] = "pointer".to_string();
        }
    }
    text.join(" ")
}
