use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::gdk::{E_NOINTERFACE, S_OK};
use crate::win32_extra::GUID;

use super::helpers::format_guid;
use super::mmdevice::new_mm_device_enumerator;
use super::types::{CLSID_MM_DEVICE_ENUMERATOR, IID_IMM_DEVICE_ENUMERATOR, IID_IUNKNOWN};

const CO_CREATE_MISS_TRACE_LIMIT: usize = 16;

static CO_CREATE_MISS_TRACES: AtomicUsize = AtomicUsize::new(0);

// ============================================================================
// CoCreateInstance entry point
// ============================================================================

/// Attempt to instantiate a clean-room WASAPI COM class from `CoCreateInstance`.
///
/// Returns `Some(hr)` when `clsid` is handled by this module (including
/// `E_NOINTERFACE` mismatches), or `None` when `clsid` is unknown.
///
/// # Safety
///
/// `ppv` must be valid for writing a pointer if non-null.
pub(crate) unsafe fn try_co_create_instance(
    clsid: GUID,
    riid: GUID,
    ppv: *mut *mut c_void,
) -> Option<i32> {
    if clsid == CLSID_MM_DEVICE_ENUMERATOR {
        if riid == IID_IMM_DEVICE_ENUMERATOR || riid == IID_IUNKNOWN {
            // SAFETY: caller validated `ppv` non-null.
            unsafe { *ppv = new_mm_device_enumerator() };
            crate::trace::record_hle_call(format!(
                "CoCreateInstance(CLSID_MMDeviceEnumerator, {}) -> S_OK",
                format_guid(&riid)
            ));
            Some(S_OK)
        } else {
            crate::trace::record_hle_call(format!(
                "CoCreateInstance(CLSID_MMDeviceEnumerator, {}) -> E_NOINTERFACE",
                format_guid(&riid)
            ));
            Some(E_NOINTERFACE)
        }
    } else {
        if CO_CREATE_MISS_TRACES.fetch_add(1, Ordering::Relaxed) < CO_CREATE_MISS_TRACE_LIMIT {
            crate::trace::record_hle_call(format!(
                "CoCreateInstance({}, {}) -> REGDB_E_CLASSNOTREG",
                format_guid(&clsid),
                format_guid(&riid)
            ));
        }
        None
    }
}
