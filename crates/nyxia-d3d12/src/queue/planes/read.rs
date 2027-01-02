//! Copying a call's planes out of guest memory, and writing what they held.

use std::ffi::c_void;

use nyxia_os::access::{RangeAccessRegion, USER_SPACE_END, in_user_space, range_access_region};

use crate::exports::{D3D12RuntimeContext, VirtualAllocationQueryCallback};
use crate::queue::D3D12XBOX_PRESENT_PLANE_PARAMETERS;
use crate::resource::is_committed_readable_guest_range;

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

impl Plane {
    /// The first resource pointer, when the resource array was safely read.
    pub(in crate::queue) fn readable_resource(&self) -> Option<*mut c_void> {
        (!self.unreadable).then_some(self.resource)
    }
}

/// Fixed stack cache size for [`PlaneAccessCache`], covering typical multi-plane pointer origins
/// (stack, heap, static segment, guest region) across all planes without evicting.
const HOST_REGION_CACHE_LEN: usize = 4;

/// Per-call access checker for [`read_planes`] that hoists `D3D12RuntimeContext::current()` once
/// and caches up to [`HOST_REGION_CACHE_LEN`] enclosing OS regions returned by
/// `range_access_region` so pointers across distinct segments (for example `pp_resources`,
/// `p_source_rects`, and `p_destination_rects` in different allocations) avoid thrashing and
/// repeated `VirtualQuery` syscalls.
///
/// Never persisted across calls, so host unmaps/decommits between `PresentX` calls are always
/// observed fresh. Tracked guest memory is always queried before consulting the host region cache.
pub(super) struct PlaneAccessCache {
    query: Option<VirtualAllocationQueryCallback>,
    host_regions: [Option<RangeAccessRegion>; HOST_REGION_CACHE_LEN],
    next_evict: usize,
}

impl PlaneAccessCache {
    fn new() -> Self {
        let query = D3D12RuntimeContext::current()
            .and_then(|context| context.virtual_allocation_query.clone());
        Self::with_query(query)
    }

    pub(super) fn with_query(query: Option<VirtualAllocationQueryCallback>) -> Self {
        Self {
            query,
            host_regions: [None; HOST_REGION_CACHE_LEN],
            next_evict: 0,
        }
    }

    /// Ask tracked guest memory, or else host mappings, whether `[address, address + len)` may be
    /// read. `None` means this host has no mapping query and the range is not tracked guest memory.
    pub(super) fn access_of(&mut self, address: usize, len: usize) -> Option<bool> {
        self.access_of_with_probe(address, len, range_access_region)
    }

    fn access_of_with_probe<F>(&mut self, address: usize, len: usize, probe: F) -> Option<bool>
    where
        F: FnOnce(usize, usize, bool) -> Option<RangeAccessRegion>,
    {
        if let Some(query) = self.query.as_ref()
            && query(address).is_some()
        {
            return Some(is_committed_readable_guest_range(
                query,
                address as u64,
                len as u64,
            ));
        }
        let Some(end) = address.checked_add(len) else {
            return Some(false);
        };
        for region in self.host_regions.iter().flatten() {
            match *region {
                RangeAccessRegion::Accessible { base, end: r_end }
                    if address >= base && end <= r_end =>
                {
                    return Some(true);
                }
                RangeAccessRegion::Inaccessible {
                    span: Some((base, r_end)),
                } if address >= base && address < r_end => {
                    return Some(false);
                }
                _ => {}
            }
        }
        let region = probe(address, len, false)?;
        let accessible = matches!(region, RangeAccessRegion::Accessible { .. });
        if !matches!(region, RangeAccessRegion::Inaccessible { span: None })
            && !self.host_regions.contains(&Some(region))
        {
            self.host_regions[self.next_evict] = Some(region);
            self.next_evict = (self.next_evict + 1) % HOST_REGION_CACHE_LEN;
        }
        Some(accessible)
    }

    /// Whether the title's memory, or else the host's mappings, vouch for reading a range. Where
    /// neither can say, it is not read.
    fn vouched_readable(&mut self, address: usize, len: usize) -> bool {
        self.access_of(address, len) == Some(true)
    }
}

/// Read a rectangle if `pointer` looks like readable memory.
///
/// The meaning of the pointer is inferred, so a wrong inference must not end in an access
/// violation: the address has to be an aligned user-space one that is vouched for as readable.
fn read_area(pointer: *const c_void, access: &mut PlaneAccessCache) -> PlaneArea {
    if pointer.is_null() {
        return PlaneArea::Null;
    }
    let len = size_of::<[i32; 4]>();
    if !pointer.addr().is_multiple_of(align_of::<i32>())
        || !in_user_space(pointer.addr(), len)
        || !access.vouched_readable(pointer.addr(), len)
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
    let mut access = PlaneAccessCache::new();
    (0..count as usize)
        .map(|index| {
            // SAFETY: `index < count`; `read_unaligned` tolerates any alignment.
            let raw = unsafe { std::ptr::read_unaligned(first.wrapping_add(index)) };
            let named = raw.resource_count != 0 && !raw.pp_resources.is_null();
            // Refuse addresses outside user space or known not to be readable.
            let unreadable = named
                && (!in_user_space(raw.pp_resources.addr(), size_of::<*mut c_void>())
                    || access.access_of(raw.pp_resources.addr(), size_of::<*mut c_void>())
                        == Some(false));
            let resource = if !named || unreadable {
                std::ptr::null_mut()
            } else {
                // SAFETY: Non-null, in user space, not known unreadable, with at least one
                // element.
                unsafe { std::ptr::read_unaligned(raw.pp_resources) }
            };
            Plane {
                resource_count: raw.resource_count,
                resource,
                unreadable,
                source: read_area(raw.p_source_rects, &mut access),
                destination: read_area(raw.p_destination_rects, &mut access),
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

/// Lower bound for redacting an 8-byte pair in `_reserved` as a 64-bit user-space pointer:
/// keeps 32-bit scalars paired with a zero high word legible while hiding 64-bit pointers up to
/// [`USER_SPACE_END`].
const RESERVED_POINTER_START: u64 = 0x1_0000_0000;

/// The words after the colour space, as hex. A pair that reads as a user-space pointer is not
/// printed.
pub(super) fn reserved_text(words: &[u32; 7]) -> String {
    reserved_text_within(words, USER_SPACE_END)
}

fn reserved_text_within(words: &[u32; 7], user_space_end: u64) -> String {
    let mut text: Vec<String> = words.iter().map(|w| format!("{w:08x}")).collect();
    // The pairs start at byte 0x30, the first 8-byte boundary after the colour space.
    for low in [1, 3, 5] {
        let value = u64::from(words[low]) | (u64::from(words[low + 1]) << 32);
        if (RESERVED_POINTER_START..user_space_end).contains(&value) {
            text[low] = "pointer".to_string();
            text[low + 1] = "pointer".to_string();
        }
    }
    text.join(" ")
}

#[cfg(test)]
mod tests {
    use super::reserved_text_within;

    #[test]
    fn reserved_text_redacts_pointers_up_to_the_user_space_limit() {
        let pack = |value: u64| [0, value as u32, (value >> 32) as u32, 0, 0, 0, 0];

        // 48-bit Linux ARM64 pointer (above 0x0000_8000_0000_0000) is redacted under 48/52-bit
        // limits and preserved past the limit.
        let arm64_ptr = 0x0000_ffff_1234_5678u64;
        assert_eq!(
            reserved_text_within(&pack(arm64_ptr), 1u64 << 48),
            "00000000 pointer pointer 00000000 00000000 00000000 00000000"
        );
        assert_eq!(
            reserved_text_within(&pack(1u64 << 48), 1u64 << 48),
            "00000000 00000000 00010000 00000000 00000000 00000000 00000000"
        );

        // 5-level paging (LA57) x86-64 pointer is redacted under 1 << 56 and preserved at 1 << 56.
        let la57_ptr = 0x00ff_ffff_1234_5678u64;
        assert_eq!(
            reserved_text_within(&pack(la57_ptr), 1u64 << 56),
            "00000000 pointer pointer 00000000 00000000 00000000 00000000"
        );
        assert_eq!(
            reserved_text_within(&pack(1u64 << 56), 1u64 << 56),
            "00000000 00000000 01000000 00000000 00000000 00000000 00000000"
        );

        // Live target limit matches `nyxia_os::access::USER_SPACE_END`.
        #[cfg(target_pointer_width = "64")]
        {
            let near_end = super::USER_SPACE_END - 0x1000;
            assert_eq!(
                super::reserved_text(&pack(near_end)),
                "00000000 pointer pointer 00000000 00000000 00000000 00000000"
            );
            assert!(
                !super::reserved_text(&pack(super::USER_SPACE_END)).contains("pointer"),
                "exact USER_SPACE_END is outside user space"
            );
        }
    }

    #[test]
    fn plane_access_cache_holds_four_distinct_regions_without_thrashing() {
        use super::{PlaneAccessCache, RangeAccessRegion};
        use crate::exports::GuestVirtualAllocation;
        use std::cell::Cell;
        use std::sync::Arc;

        let r0 = RangeAccessRegion::Accessible {
            base: 0x10_0000,
            end: 0x10_1000,
        };
        let r1 = RangeAccessRegion::Accessible {
            base: 0x20_0000,
            end: 0x20_1000,
        };
        let r2 = RangeAccessRegion::Accessible {
            base: 0x30_0000,
            end: 0x30_1000,
        };
        let r3 = RangeAccessRegion::Inaccessible {
            span: Some((0x40_0000, 0x40_1000)),
        };
        let r4 = RangeAccessRegion::Accessible {
            base: 0x50_0000,
            end: 0x50_1000,
        };
        let regions = [r0, r1, r2, r3, r4];
        let probes = Cell::new(0usize);
        let probe = |addr: usize, _len: usize, _w: bool| {
            probes.set(probes.get() + 1);
            regions.into_iter().find(|r| match *r {
                RangeAccessRegion::Accessible { base, end } => addr >= base && addr < end,
                RangeAccessRegion::Inaccessible {
                    span: Some((base, end)),
                } => addr >= base && addr < end,
                RangeAccessRegion::Inaccessible { span: None } => false,
            })
        };

        // Tracked guest memory at 0x10_0080 overrides cached accessible host region r0.
        let query = Arc::new(|addr: usize| {
            (addr == 0x10_0080).then_some(GuestVirtualAllocation {
                allocation_base: 0x10_0080,
                allocation_size: 16,
                region_base: 0x10_0080,
                region_size: 16,
                committed: true,
                protection: 0x01, // PAGE_NOACCESS
                is_physical: false,
            })
        });
        let mut cache = PlaneAccessCache::with_query(Some(query));

        // Four rounds alternating across 4 distinct regions must issue exactly 4 probes total.
        for round in 0..4usize {
            let off = round * 16;
            assert_eq!(
                cache.access_of_with_probe(0x10_0000 + off, 16, probe),
                Some(true)
            );
            assert_eq!(
                cache.access_of_with_probe(0x20_0000 + off, 16, probe),
                Some(true)
            );
            assert_eq!(
                cache.access_of_with_probe(0x30_0000 + off, 16, probe),
                Some(true)
            );
            assert_eq!(
                cache.access_of_with_probe(0x40_0000 + off, 16, probe),
                Some(false)
            );
        }
        assert_eq!(probes.get(), 4);

        // Tracked guest NOACCESS page inside r0 must still be denied.
        assert_eq!(
            cache.access_of_with_probe(0x10_0080, 16, probe),
            Some(false)
        );
        assert_eq!(probes.get(), 4);

        // Uncached `Inaccessible { span: None }` is never inserted into the cache.
        assert_eq!(
            cache.access_of_with_probe(0x60_0000, 16, |_, _, _| {
                probes.set(probes.get() + 1);
                Some(RangeAccessRegion::Inaccessible { span: None })
            }),
            Some(false)
        );
        assert_eq!(probes.get(), 5);
        // Existing 4 cached entries remain intact.
        assert_eq!(cache.access_of_with_probe(0x10_0000, 16, probe), Some(true));
        assert_eq!(cache.access_of_with_probe(0x20_0000, 16, probe), Some(true));
        assert_eq!(cache.access_of_with_probe(0x30_0000, 16, probe), Some(true));
        assert_eq!(
            cache.access_of_with_probe(0x40_0000, 16, probe),
            Some(false)
        );
        assert_eq!(probes.get(), 5);

        // Probing a 5th region evicts slot 0 (r0) in round-robin order while keeping r1..r3.
        assert_eq!(cache.access_of_with_probe(0x50_0000, 16, probe), Some(true));
        assert_eq!(probes.get(), 6);
        assert_eq!(cache.access_of_with_probe(0x20_0000, 16, probe), Some(true));
        assert_eq!(cache.access_of_with_probe(0x30_0000, 16, probe), Some(true));
        assert_eq!(
            cache.access_of_with_probe(0x40_0000, 16, probe),
            Some(false)
        );
        assert_eq!(cache.access_of_with_probe(0x50_0000, 16, probe), Some(true));
        assert_eq!(probes.get(), 6);
        assert_eq!(cache.access_of_with_probe(0x10_0000, 16, probe), Some(true));
        assert_eq!(probes.get(), 7);
    }
}
