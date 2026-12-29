//! Xbox-origin device slot 76: committed creation in the short or the long argument shape.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::com::{E_POINTER, GUID, HRESULT, IID_ID3D12RESOURCE};
use crate::device::resources::{dev_create_committed_resource, dev_create_committed_resource3};
use crate::device::{ID3D12Device, is_active_device};
use crate::exports::VirtualAllocationQueryCallback;
use crate::resource::{is_committed_readable_guest_range, is_committed_writable_guest_range};
use crate::trace::{format_iid, trace_device_slot};
use crate::types::{
    D3D12_BARRIER_LAYOUT, D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DESC1, D3D12_RESOURCE_STATES, DXGI_FORMAT,
};

/// Lines of [`format_call`] written per process.
const CALL_LINES: u32 = 16;

nyxia_guest_fn! {
/// Xbox-origin `ID3D12Device` slot 76.
///
/// Guests have been seen to call it with the seven arguments of `CreateCommittedResource`
/// (heap, flags, descriptor, state, clear value, `riid`, out pointer). The long shape is
/// `CreateCommittedResource3`. The short one is taken only when argument 7 reads as
/// `IID_ID3D12Resource`, which a protected session (a COM object) cannot. Its out pointer,
/// argument 8, must then be writable, or the call is refused: the long shape would write
/// through argument 11, which a short caller never passed.
pub(in crate::device) unsafe extern "win64" fn dev_xbox_committed_resource_slot76(
    this: *mut c_void,
    p_heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    p_desc: *const D3D12_RESOURCE_DESC1,
    a5: D3D12_BARRIER_LAYOUT,
    a6: *const c_void,
    a7: *mut c_void,
    a8: usize,
    a9: *const DXGI_FORMAT,
    a10: *const GUID,
    a11: *mut *mut c_void,
) -> HRESULT {
    let device = is_active_device(this)
        .then(|| {
            // SAFETY: `this` is a live registered `ID3D12Device`.
            unsafe { ID3D12Device::from_raw(this) }
        })
        .flatten();
    let query = device
        .as_ref()
        .and_then(|device| device.state.virtual_allocation_query.as_ref());
    let riid = read_guid(query, a7 as usize);
    let short = riid == Some(IID_ID3D12RESOURCE);

    static LINES: AtomicU32 = AtomicU32::new(0);
    if LINES.fetch_add(1, Ordering::Relaxed) < CALL_LINES {
        let words = [
            a5 as u32 as usize,
            a6 as usize,
            a7 as usize,
            a8,
            a9 as usize,
            a10 as usize,
            a11 as usize,
        ];
        eprintln!("{}", format_call(words, riid.as_ref(), short));
    }

    if !short {
        // SAFETY: the arguments go on unchanged to the handler this slot had.
        return unsafe {
            dev_create_committed_resource3(
                this,
                p_heap_properties,
                heap_flags,
                p_desc,
                a5,
                a6,
                a7,
                a8,
                a9,
                a10,
                a11,
            )
        };
    }

    trace_device_slot(76, "CreateCommittedResource", this);
    let out = a8 as *mut *mut c_void;
    if !out.is_aligned() || !may_access(query, a8, size_of::<*mut c_void>(), true) {
        return E_POINTER;
    }
    // SAFETY: `a7` reads as a GUID and `out` is writable, as checked above.
    // The short shape takes the public `D3D12_RESOURCE_DESC`, which has no sampler-feedback tail.
    unsafe {
        dev_create_committed_resource(
            this,
            p_heap_properties,
            heap_flags,
            p_desc.cast::<D3D12_RESOURCE_DESC>(),
            a5 as D3D12_RESOURCE_STATES,
            a6,
            a7.cast::<GUID>(),
            out,
        )
    }
}
}

/// Whether a pointer argument may be accessed. Tracked guest memory answers from the guest's
/// own page protections, any other range (stacks, loaded images) from the host's mappings. A
/// host with no such query takes the guest at its word.
fn may_access(
    query: Option<&VirtualAllocationQueryCallback>,
    addr: usize,
    len: usize,
    writable: bool,
) -> bool {
    if let Some(query) = query
        && query(addr).is_some()
    {
        let check = if writable {
            is_committed_writable_guest_range
        } else {
            is_committed_readable_guest_range
        };
        return check(query, addr as u64, len as u64);
    }
    nyxia_os::access::range_access(addr, len, writable).unwrap_or(addr != 0)
}

/// The GUID at `addr`, if 16 bytes there may be read.
fn read_guid(query: Option<&VirtualAllocationQueryCallback>, addr: usize) -> Option<GUID> {
    may_access(query, addr, size_of::<GUID>(), false).then(|| {
        // SAFETY: the range was accepted for reading.
        unsafe { std::ptr::read_unaligned(addr as *const GUID) }
    })
}

/// One line with arguments 5 to 11 as they arrived and the GUID at argument 7.
fn format_call(words: [usize; 7], riid: Option<&GUID>, short: bool) -> String {
    let [a5, a6, a7, a8, a9, a10, a11] = words;
    let riid = riid.map_or_else(|| "unreadable".to_string(), |guid| format_iid(Some(guid)));
    let shape = if short { "short" } else { "long" };
    format!(
        "[nyxia-d3d12] xbox slot 76: a5={a5:#x} a6={a6:#x} a7={a7:#x} a8={a8:#x} a9={a9:#x} \
         a10={a10:#x} a11={a11:#x} a7_iid={riid} shape={shape}"
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{IID_ID3D12RESOURCE, format_call, may_access};
    use crate::exports::{GuestVirtualAllocation, VirtualAllocationQueryCallback};

    #[test]
    fn the_call_line_states_every_word_and_the_iid() {
        let line = format_call([8, 0, 0x10, 0x20, 0x30, 0x40, 0x50], None, false);
        assert_eq!(
            line,
            "[nyxia-d3d12] xbox slot 76: a5=0x8 a6=0x0 a7=0x10 a8=0x20 a9=0x30 a10=0x40 \
             a11=0x50 a7_iid=unreadable shape=long"
        );
        let line = format_call([0; 7], Some(&IID_ID3D12RESOURCE), true);
        assert!(line.contains("a7_iid=ID3D12Resource {696442be-"), "{line}");
        assert!(line.ends_with("shape=short"), "{line}");
    }

    #[test]
    fn tracked_guest_memory_answers_from_the_guest_protection() {
        let mut word = 0u64;
        let addr = std::ptr::from_mut(&mut word) as usize;
        // PAGE_READONLY as the guest set it, on memory the host would let us write.
        let query: VirtualAllocationQueryCallback = Arc::new(move |at| {
            (at >= addr && at < addr + 8).then_some(GuestVirtualAllocation {
                allocation_base: addr,
                allocation_size: 8,
                region_base: addr,
                region_size: 8,
                committed: true,
                protection: 0x02,
                is_physical: false,
            })
        });
        assert!(may_access(Some(&query), addr, 8, false));
        assert!(!may_access(Some(&query), addr, 8, true));
        assert!(may_access(None, addr, 8, true));
    }
}
