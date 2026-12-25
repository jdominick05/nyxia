use std::ffi::c_void;

use crate::gdk::{E_INVALIDARG, E_NOINTERFACE, E_POINTER, S_OK};
use crate::heap::HEAP_ZERO_MEMORY;
use crate::kernel::abi;
use crate::win32_extra::GUID;
use crate::xaudio2::{WAVE_FORMAT_EXTENSIBLE, WAVE_FORMAT_IEEE_FLOAT, WaveFormatEx};

use super::types::{
    DEFAULT_SAMPLE_RATE, IID_IUNKNOWN, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, WaveFormatExtensible,
};

const MAX_DEVICE_ID_UTF16_LEN: usize = 512;

// ============================================================================
// Helpers
// ============================================================================

pub(super) fn format_guid(g: &GUID) -> String {
    format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        g.data1,
        g.data2,
        g.data3,
        g.data4[0],
        g.data4[1],
        g.data4[2],
        g.data4[3],
        g.data4[4],
        g.data4[5],
        g.data4[6],
        g.data4[7],
    )
}

pub(super) unsafe fn read_guid(ptr: *const GUID) -> Option<GUID> {
    if ptr.is_null() {
        None
    } else {
        // SAFETY: caller ensures `ptr` points to a readable 16-byte `GUID`.
        Some(unsafe { std::ptr::read_unaligned(ptr) })
    }
}

pub(super) unsafe fn write_null_ppv(ppv: *mut *mut c_void) -> bool {
    if ppv.is_null() {
        false
    } else {
        // SAFETY: caller ensures `ppv` is writable when non-null.
        unsafe { *ppv = std::ptr::null_mut() };
        true
    }
}

pub(super) unsafe fn read_utf16_z(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..MAX_DEVICE_ID_UTF16_LEN {
        // SAFETY: bounded read of a guest NUL-terminated UTF-16 string.
        let ch = unsafe { std::ptr::read_unaligned(ptr.add(i)) };
        if ch == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(ch);
    }
    None
}

pub(super) unsafe fn alloc_guest_utf16_z(s: &str) -> *mut u16 {
    let mut units: Vec<u16> = s.encode_utf16().collect();
    units.push(0);
    let byte_len = units.len() * std::mem::size_of::<u16>();
    let heap = abi::win64_get_process_heap();
    let ptr = abi::win64_heap_alloc(heap, HEAP_ZERO_MEMORY, byte_len);
    if ptr == 0 {
        return std::ptr::null_mut();
    }
    let out = ptr as *mut u16;
    // SAFETY: `win64_heap_alloc` returned a writable buffer of at least `byte_len` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), out, units.len());
    }
    out
}

pub(super) fn default_mono_float_format() -> WaveFormatEx {
    WaveFormatEx {
        w_format_tag: WAVE_FORMAT_IEEE_FLOAT,
        n_channels: 1,
        n_samples_per_sec: DEFAULT_SAMPLE_RATE,
        n_avg_bytes_per_sec: DEFAULT_SAMPLE_RATE * 4,
        n_block_align: 4,
        w_bits_per_sample: 32,
        cb_size: 0,
    }
}

pub(super) fn default_stereo_float_extensible() -> WaveFormatExtensible {
    WaveFormatExtensible {
        format: WaveFormatEx {
            w_format_tag: WAVE_FORMAT_EXTENSIBLE,
            n_channels: 2,
            n_samples_per_sec: DEFAULT_SAMPLE_RATE,
            n_avg_bytes_per_sec: DEFAULT_SAMPLE_RATE * 8,
            n_block_align: 8,
            w_bits_per_sample: 32,
            cb_size: 22,
        },
        w_valid_bits_per_sample: 32,
        dw_channel_mask: 0x3,
        sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
    }
}

pub(super) unsafe fn is_supported_spatial_format(fmt_ptr: *const WaveFormatEx) -> bool {
    // SAFETY: caller verified `fmt_ptr` is non-null and points to a valid `WAVEFORMATEX`.
    let fmt = unsafe { std::ptr::read_unaligned(fmt_ptr) };
    let tag = fmt.w_format_tag;
    let channels = fmt.n_channels;
    let rate = fmt.n_samples_per_sec;
    let bits = fmt.w_bits_per_sample;
    let cb_size = fmt.cb_size;

    if channels != 1 || rate != DEFAULT_SAMPLE_RATE || bits != 32 {
        return false;
    }
    if tag == WAVE_FORMAT_IEEE_FLOAT {
        return true;
    }
    if tag == WAVE_FORMAT_EXTENSIBLE && cb_size >= 22 {
        // SAFETY: `cb_size >= 22` guarantees a full `WAVEFORMATEXTENSIBLE` follows.
        let ext = unsafe { std::ptr::read_unaligned(fmt_ptr.cast::<WaveFormatExtensible>()) };
        let sub = ext.sub_format;
        return sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
    }
    false
}

pub(super) unsafe fn query_interface_impl<F>(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
    add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    matches: F,
) -> i32
where
    F: FnOnce(GUID) -> bool,
{
    // SAFETY: writes null on non-null `ppv`.
    if !unsafe { write_null_ppv(ppv) } {
        return E_POINTER;
    }
    // SAFETY: checks null before reading.
    let Some(iid) = (unsafe { read_guid(riid) }) else {
        return E_INVALIDARG;
    };
    if iid == IID_IUNKNOWN || matches(iid) {
        // SAFETY: `this` is a valid COM object for `add_ref`.
        unsafe {
            add_ref(this);
            *ppv = this;
        }
        S_OK
    } else {
        E_NOINTERFACE
    }
}
