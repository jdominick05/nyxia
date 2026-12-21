use std::ffi::c_void;

use crate::kernel::{ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS};

use super::common::{
    ERROR_INSUFFICIENT_BUFFER, SYSTEMTIME, current_filetime_u64, filetime_to_systemtime, read_wstr,
    set_last_error, u64_to_filetime,
};
use super::fs::win64_local_alloc;

// --- Locale / Geo / Format / String ---

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_user_default_locale_name(
    lp_locale_name: *mut u16,
    cch_locale_name: i32,
) -> i32 {
    let name: [u16; 6] = [
        b'e' as u16,
        b'n' as u16,
        b'-' as u16,
        b'U' as u16,
        b'S' as u16,
        0,
    ];
    if lp_locale_name.is_null() || cch_locale_name <= 0 {
        return name.len() as i32;
    }
    if (cch_locale_name as usize) < name.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: bounds checked above.
    unsafe { std::ptr::copy_nonoverlapping(name.as_ptr(), lp_locale_name, name.len()) };
    name.len() as i32
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_user_default_geo_name(
    geo_name: *mut u16,
    geo_name_count: i32,
) -> i32 {
    let us: [u16; 3] = [b'U' as u16, b'S' as u16, 0];
    if geo_name.is_null() || geo_name_count <= 0 {
        return us.len() as i32;
    }
    if (geo_name_count as usize) < us.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: bounds checked above.
    unsafe { std::ptr::copy_nonoverlapping(us.as_ptr(), geo_name, us.len()) };
    us.len() as i32
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_locale_name_to_lcid(_lp_name: *const u16, _dw_flags: u32) -> u32 {
    0x0409 // en-US
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_lstrcmp_w(s1: *const u16, s2: *const u16) -> i32 {
    if s1.is_null() || s2.is_null() {
        return if s1 == s2 {
            0
        } else if s1.is_null() {
            -1
        } else {
            1
        };
    }
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated wide strings.
        let a = unsafe { *s1.add(i) };
        let b = unsafe { *s2.add(i) };
        if a != b || a == 0 {
            return (a as i32) - (b as i32);
        }
        i += 1;
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_format_message_a(
    _dw_flags: u32,
    _lp_source: *const c_void,
    dw_message_id: u32,
    _dw_language_id: u32,
    lp_buffer: *mut u8,
    n_size: u32,
    _arguments: *const c_void,
) -> u32 {
    if lp_buffer.is_null() || n_size == 0 {
        return 0;
    }
    let msg = format!("Win32 error {dw_message_id}");
    let bytes = msg.as_bytes();
    let copy_len = bytes.len().min((n_size as usize).saturating_sub(1));
    // SAFETY: bounds checked above.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), lp_buffer, copy_len);
        *lp_buffer.add(copy_len) = 0;
    }
    copy_len as u32
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_date_format_ex(
    _lp_locale_name: *const u16,
    _dw_flags: u32,
    lp_date: *const SYSTEMTIME,
    _lp_format: *const u16,
    lp_date_str: *mut u16,
    cch_date: i32,
    _lp_calendar: *const u16,
) -> i32 {
    let st = if lp_date.is_null() {
        filetime_to_systemtime(u64_to_filetime(current_filetime_u64()))
    } else {
        // SAFETY: non-null.
        unsafe { *lp_date }
    };
    let s = format!("{:04}-{:02}-{:02}\0", st.w_year, st.w_month, st.w_day);
    let utf16: Vec<u16> = s.encode_utf16().collect();
    if lp_date_str.is_null() || cch_date <= 0 {
        return utf16.len() as i32;
    }
    if (cch_date as usize) < utf16.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: bounds checked above.
    unsafe { std::ptr::copy_nonoverlapping(utf16.as_ptr(), lp_date_str, utf16.len()) };
    utf16.len() as i32
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_time_format_ex(
    _lp_locale_name: *const u16,
    _dw_flags: u32,
    lp_time: *const SYSTEMTIME,
    _lp_format: *const u16,
    lp_time_str: *mut u16,
    cch_time: i32,
) -> i32 {
    let st = if lp_time.is_null() {
        filetime_to_systemtime(u64_to_filetime(current_filetime_u64()))
    } else {
        // SAFETY: non-null.
        unsafe { *lp_time }
    };
    let s = format!("{:02}:{:02}:{:02}\0", st.w_hour, st.w_minute, st.w_second);
    let utf16: Vec<u16> = s.encode_utf16().collect();
    if lp_time_str.is_null() || cch_time <= 0 {
        return utf16.len() as i32;
    }
    if (cch_time as usize) < utf16.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: bounds checked above.
    unsafe { std::ptr::copy_nonoverlapping(utf16.as_ptr(), lp_time_str, utf16.len()) };
    utf16.len() as i32
}
}

// ============================================================================
// Milestone 6J: Loader / Resources / Locale / Strings (12)
// ============================================================================

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_disable_thread_library_calls(_h_lib_module: usize) -> i32 {
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_find_resource_ex_w(
    _h_module: usize,
    _lp_type: *const u16,
    _lp_name: *const u16,
    _w_language: u16,
) -> usize {
    const ERROR_RESOURCE_DATA_NOT_FOUND: u32 = 1812;
    set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
    0
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_load_resource(_h_module: usize, _h_res_info: usize) -> usize {
    set_last_error(ERROR_INVALID_HANDLE);
    0
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_format_message_w(
    dw_flags: u32,
    lp_source: *const c_void,
    dw_message_id: u32,
    _dw_language_id: u32,
    lp_buffer: *mut u16,
    n_size: u32,
    _arguments: *const c_void,
) -> u32 {
    const FORMAT_MESSAGE_ALLOCATE_BUFFER: u32 = 0x0000_0100;
    const FORMAT_MESSAGE_FROM_STRING: u32 = 0x0000_0400;

    if lp_buffer.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let msg = if (dw_flags & FORMAT_MESSAGE_FROM_STRING) != 0 && !lp_source.is_null() {
        unsafe { read_wstr(lp_source.cast::<u16>()) }
    } else {
        format!("Error 0x{dw_message_id:08X}")
    };
    let units: Vec<u16> = msg.encode_utf16().collect();
    if (dw_flags & FORMAT_MESSAGE_ALLOCATE_BUFFER) != 0 {
        let byte_len = (units.len() + 1) * std::mem::size_of::<u16>();
        let ptr = unsafe { win64_local_alloc(0x0040, byte_len) } as *mut u16;
        if ptr.is_null() {
            return 0;
        }
        // SAFETY: Newly allocated buffer of `units.len() + 1` `u16` elements.
        unsafe {
            std::ptr::copy_nonoverlapping(units.as_ptr(), ptr, units.len());
            *ptr.add(units.len()) = 0;
            *(lp_buffer as *mut *mut u16) = ptr;
        }
        set_last_error(ERROR_SUCCESS);
        return units.len() as u32;
    }
    if n_size == 0 {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let max_chars = (n_size as usize).saturating_sub(1);
    let copy_len = units.len().min(max_chars);
    // SAFETY: Caller guarantees `lp_buffer` has `n_size` `u16` elements.
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), lp_buffer, copy_len);
        *lp_buffer.add(copy_len) = 0;
    }
    set_last_error(ERROR_SUCCESS);
    copy_len as u32
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_user_default_ui_language() -> u16 {
    0x0409 // en-US
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_locale_info_ex(
    lp_locale_name: *const u16,
    lc_type: u32,
    lp_lc_data: *mut u16,
    cch_data: i32,
) -> i32 {
    const LOCALE_RETURN_NUMBER: u32 = 0x2000_0000;
    const LOCALE_ILANGUAGE: u32 = 0x0001;
    const LOCALE_SDECIMAL: u32 = 0x000E;
    const LOCALE_STHOUSAND: u32 = 0x000F;
    const LOCALE_SISO639LANGNAME: u32 = 0x0059;
    const LOCALE_SISO3166CTRYNAME: u32 = 0x005A;
    const LOCALE_SNAME: u32 = 0x005C;

    if cch_data < 0 || (cch_data > 0 && lp_lc_data.is_null()) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }

    let base_type = lc_type & 0x0FFF_FFFF;
    if (lc_type & LOCALE_RETURN_NUMBER) != 0 {
        if cch_data == 0 {
            set_last_error(ERROR_SUCCESS);
            return 2;
        }
        if cch_data < 2 {
            set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        let val: u32 = match base_type {
            LOCALE_ILANGUAGE => 0x0409,
            _ => 0,
        };
        // SAFETY: `cch_data >= 2` gives 4 bytes at `lp_lc_data`.
        unsafe { std::ptr::write_unaligned(lp_lc_data.cast::<u32>(), val) };
        set_last_error(ERROR_SUCCESS);
        return 2;
    }

    let locale = if lp_locale_name.is_null() {
        "en-US".to_string()
    } else {
        unsafe { read_wstr(lp_locale_name) }
    };
    let text = match base_type {
        LOCALE_SNAME => {
            if locale.is_empty() {
                ""
            } else {
                "en-US"
            }
        }
        LOCALE_SISO639LANGNAME => "en",
        LOCALE_SISO3166CTRYNAME => "US",
        LOCALE_SDECIMAL => ".",
        LOCALE_STHOUSAND => ",",
        LOCALE_ILANGUAGE => "0409",
        _ => "en-US",
    };

    let units: Vec<u16> = text.encode_utf16().collect();
    let needed = (units.len() + 1) as i32;
    if cch_data == 0 {
        set_last_error(ERROR_SUCCESS);
        return needed;
    }
    if cch_data < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: Caller guarantees `lp_lc_data` has `cch_data >= needed` `u16` elements.
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), lp_lc_data, units.len());
        *lp_lc_data.add(units.len()) = 0;
    }
    set_last_error(ERROR_SUCCESS);
    needed
}
}

unsafe fn read_utf16_slice(ptr: *const u16, count: i32) -> (Vec<u16>, bool) {
    if count < 0 {
        let mut units = Vec::new();
        let mut i = 0usize;
        loop {
            // SAFETY: Caller guarantees NUL-terminated string when `count < 0`.
            let u = unsafe { *ptr.add(i) };
            if u == 0 {
                break;
            }
            units.push(u);
            i += 1;
        }
        (units, true)
    } else {
        // SAFETY: Caller guarantees `count` readable `u16` elements.
        let slice = unsafe { std::slice::from_raw_parts(ptr, count as usize) };
        (slice.to_vec(), false)
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_lc_map_string_ex(
    _lp_locale_name: *const u16,
    dw_map_flags: u32,
    lp_src_str: *const u16,
    cch_src: i32,
    lp_dest_str: *mut u16,
    cch_dest: i32,
    _lp_version_information: *mut c_void,
    _lp_reserved: *mut c_void,
    _sort_handle: usize,
) -> i32 {
    const LCMAP_LOWERCASE: u32 = 0x0000_0100;
    const LCMAP_UPPERCASE: u32 = 0x0000_0200;

    if lp_src_str.is_null() || cch_src == 0 || cch_dest < 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let (src_units, has_nul) = unsafe { read_utf16_slice(lp_src_str, cch_src) };
    let src_str = String::from_utf16_lossy(&src_units);
    let mapped = if (dw_map_flags & LCMAP_LOWERCASE) != 0 {
        src_str.to_lowercase()
    } else if (dw_map_flags & LCMAP_UPPERCASE) != 0 {
        src_str.to_uppercase()
    } else {
        src_str
    };
    let mut out_units: Vec<u16> = mapped.encode_utf16().collect();
    if has_nul {
        out_units.push(0);
    }
    let needed = out_units.len() as i32;
    if cch_dest == 0 {
        set_last_error(ERROR_SUCCESS);
        return needed;
    }
    if lp_dest_str.is_null() || cch_dest < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: Caller guarantees `lp_dest_str` has `cch_dest >= needed` `u16` elements.
    unsafe { std::ptr::copy_nonoverlapping(out_units.as_ptr(), lp_dest_str, out_units.len()) };
    set_last_error(ERROR_SUCCESS);
    needed
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_compare_string_ex(
    _lp_locale_name: *const u16,
    dw_cmp_flags: u32,
    lp_string1: *const u16,
    cch_count1: i32,
    lp_string2: *const u16,
    cch_count2: i32,
    _lp_version_information: *mut c_void,
    _lp_reserved: *mut c_void,
    _l_param: usize,
) -> i32 {
    const NORM_IGNORECASE: u32 = 0x0000_0001;
    const LINGUISTIC_IGNORECASE: u32 = 0x0000_0010;
    const CSTR_LESS_THAN: i32 = 1;
    const CSTR_EQUAL: i32 = 2;
    const CSTR_GREATER_THAN: i32 = 3;

    if lp_string1.is_null() || lp_string2.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let (u1, _) = unsafe { read_utf16_slice(lp_string1, cch_count1) };
    let (u2, _) = unsafe { read_utf16_slice(lp_string2, cch_count2) };
    let s1 = String::from_utf16_lossy(&u1);
    let s2 = String::from_utf16_lossy(&u2);
    let ignore_case = (dw_cmp_flags & (NORM_IGNORECASE | LINGUISTIC_IGNORECASE)) != 0;
    let ord = if ignore_case {
        s1.to_lowercase().cmp(&s2.to_lowercase())
    } else {
        s1.cmp(&s2)
    };
    set_last_error(ERROR_SUCCESS);
    match ord {
        std::cmp::Ordering::Less => CSTR_LESS_THAN,
        std::cmp::Ordering::Equal => CSTR_EQUAL,
        std::cmp::Ordering::Greater => CSTR_GREATER_THAN,
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_string_type_w(
    dw_info_type: u32,
    lp_src_str: *const u16,
    cch_src: i32,
    lp_char_type: *mut u16,
) -> i32 {
    const CT_CTYPE1: u32 = 0x0001;
    const C1_UPPER: u16 = 0x0001;
    const C1_LOWER: u16 = 0x0002;
    const C1_DIGIT: u16 = 0x0004;
    const C1_SPACE: u16 = 0x0008;
    const C1_PUNCT: u16 = 0x0010;
    const C1_CNTRL: u16 = 0x0020;
    const C1_BLANK: u16 = 0x0040;
    const C1_XDIGIT: u16 = 0x0080;
    const C1_ALPHA: u16 = 0x0100;

    if lp_src_str.is_null() || lp_char_type.is_null() || cch_src == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let (units, has_nul) = unsafe { read_utf16_slice(lp_src_str, cch_src) };
    let total = units.len() + usize::from(has_nul);
    for i in 0..total {
        let code = if i < units.len() { units[i] } else { 0 };
        let val = if dw_info_type == CT_CTYPE1 {
            let mut flags = 0u16;
            if let Some(ch) = char::from_u32(u32::from(code)) {
                if ch.is_uppercase() {
                    flags |= C1_UPPER | C1_ALPHA;
                }
                if ch.is_lowercase() {
                    flags |= C1_LOWER | C1_ALPHA;
                }
                if ch.is_alphabetic() {
                    flags |= C1_ALPHA;
                }
                if ch.is_ascii_digit() {
                    flags |= C1_DIGIT | C1_XDIGIT;
                } else if ch.is_ascii_hexdigit() {
                    flags |= C1_XDIGIT;
                }
                if ch.is_whitespace() {
                    flags |= C1_SPACE;
                    if ch == ' ' || ch == '\t' {
                        flags |= C1_BLANK;
                    }
                }
                if ch.is_control() {
                    flags |= C1_CNTRL;
                }
                if ch.is_ascii_punctuation() {
                    flags |= C1_PUNCT;
                }
            }
            flags
        } else {
            0
        };
        // SAFETY: Caller guarantees `lp_char_type` has `total` writable `u16` elements.
        unsafe { *lp_char_type.add(i) = val };
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_string_type_ex_w(
    _locale: u32,
    dw_info_type: u32,
    lp_src_str: *const u16,
    cch_src: i32,
    lp_char_type: *mut u16,
) -> i32 {
    unsafe { win64_get_string_type_w(dw_info_type, lp_src_str, cch_src, lp_char_type) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_lstrcmpi_w(lp_string1: *const u16, lp_string2: *const u16) -> i32 {
    let s1 = unsafe { read_wstr(lp_string1) }.to_lowercase();
    let s2 = unsafe { read_wstr(lp_string2) }.to_lowercase();
    match s1.cmp(&s2) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_lstrlen_w(lp_string: *const u16) -> i32 {
    if lp_string.is_null() {
        return 0;
    }
    let mut len = 0i32;
    loop {
        // SAFETY: Caller guarantees NUL-terminated wide string.
        if unsafe { *lp_string.add(len as usize) } == 0 {
            break;
        }
        len = len.saturating_add(1);
    }
    len
}
}
