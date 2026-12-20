//! Clean-room UCRT `api-ms-win-crt-locale-*` tail HLE exports.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};

use crate::exports::ExportRegistry;

use super::{EINVAL, set_errno_val};

const LC_ALL: i32 = 0;
const LC_TIME: i32 = 5;

const C_UPPER: u16 = 0x0001;
const C_LOWER: u16 = 0x0002;
const C_DIGIT: u16 = 0x0004;
const C_SPACE: u16 = 0x0008;
const C_PUNCT: u16 = 0x0010;
const C_CONTROL: u16 = 0x0020;
const C_BLANK: u16 = 0x0040;
const C_HEX: u16 = 0x0080;

const fn build_c_ctype_table() -> [u16; 257] {
    let mut table = [0u16; 257];
    // index 0 is EOF (-1); indices 1..=256 correspond to byte values 0..=255.
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let mut mask = 0u16;
        if b.is_ascii_uppercase() {
            mask |= C_UPPER;
        }
        if b.is_ascii_lowercase() {
            mask |= C_LOWER;
        }
        if b.is_ascii_digit() {
            mask |= C_DIGIT | C_HEX;
        }
        if matches!(b, b'A'..=b'F' | b'a'..=b'f') {
            mask |= C_HEX;
        }
        if matches!(b, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r') {
            mask |= C_SPACE;
        }
        if b == b' ' || b == b'\t' {
            mask |= C_BLANK;
        }
        if b.is_ascii_control() {
            mask |= C_CONTROL;
        }
        if b.is_ascii_punctuation() {
            mask |= C_PUNCT;
        }
        table[i + 1] = mask;
        i += 1;
    }
    table
}

static C_CTYPE_TABLE: [u16; 257] = build_c_ctype_table();
static C_LOCALE_STR: &[u8] = b"C\0";

#[repr(transparent)]
struct SyncLocaleNames([*mut u16; 6]);

// SAFETY: array contains only null pointers for `"C"` locale.
unsafe impl Sync for SyncLocaleNames {}

static C_LOCALE_NAMES: SyncLocaleNames = SyncLocaleNames([std::ptr::null_mut(); 6]);

struct LocaleLockState {
    owner: u64,
    depth: u32,
}

static LOCALE_LOCK: Mutex<LocaleLockState> = Mutex::new(LocaleLockState { owner: 0, depth: 0 });
static LOCALE_CV: Condvar = Condvar::new();
static NEXT_THREAD_TAG: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static LOCAL_THREAD_TAG: u64 = NEXT_THREAD_TAG.fetch_add(1, Ordering::Relaxed);
}

fn current_thread_tag() -> u64 {
    LOCAL_THREAD_TAG.with(|tag| *tag)
}

unsafe fn read_cstr_bytes<'a>(s: *const u8) -> &'a [u8] {
    let mut len = 0usize;
    // SAFETY: caller guarantees NUL-terminated string.
    while unsafe { *s.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `s` is valid for `len` bytes.
    unsafe { std::slice::from_raw_parts(s, len) }
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_setlocale(category: i32, locale: *const u8) -> *mut u8 {
    if !(LC_ALL..=LC_TIME).contains(&category) {
        set_errno_val(EINVAL);
        return std::ptr::null_mut();
    }
    if locale.is_null() {
        return C_LOCALE_STR.as_ptr().cast_mut();
    }
    // SAFETY: caller guarantees NUL-terminated `locale`.
    let bytes = unsafe { read_cstr_bytes(locale) };
    if bytes.is_empty() || bytes == b"C" {
        C_LOCALE_STR.as_ptr().cast_mut()
    } else {
        std::ptr::null_mut()
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_lc_codepage_func() -> u32 {
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_lc_collate_cp_func() -> u32 {
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_lc_locale_name_func() -> *mut *mut u16 {
    C_LOCALE_NAMES.0.as_ptr().cast_mut()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_mb_cur_max_func() -> i32 {
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_pctype_func() -> *const u16 {
    // SAFETY: `C_CTYPE_TABLE` has 257 entries; index 1 corresponds to byte 0,
    // and index 0 (`ptr.sub(1)`) corresponds to EOF (-1).
    unsafe { C_CTYPE_TABLE.as_ptr().add(1) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_lock_locales() {
    let me = current_thread_tag();
    let mut state = LOCALE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    while state.owner != 0 && state.owner != me {
        state = LOCALE_CV.wait(state).unwrap_or_else(|e| e.into_inner());
    }
    state.owner = me;
    state.depth = state.depth.saturating_add(1);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_unlock_locales() {
    let me = current_thread_tag();
    let mut state = LOCALE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if state.owner != me {
        return;
    }
    state.depth = state.depth.saturating_sub(1);
    if state.depth == 0 {
        state.owner = 0;
        LOCALE_CV.notify_one();
    }
}
}

/// Register locale tail exports on `ucrtbase`.
pub(super) fn register(registry: &mut ExportRegistry) {
    let fns: [(&str, usize); 8] = [
        ("setlocale", win64_setlocale as *const () as usize),
        (
            "___lc_codepage_func",
            win64_lc_codepage_func as *const () as usize,
        ),
        (
            "___lc_collate_cp_func",
            win64_lc_collate_cp_func as *const () as usize,
        ),
        (
            "___lc_locale_name_func",
            win64_lc_locale_name_func as *const () as usize,
        ),
        (
            "___mb_cur_max_func",
            win64_mb_cur_max_func as *const () as usize,
        ),
        ("__pctype_func", win64_pctype_func as *const () as usize),
        ("_lock_locales", win64_lock_locales as *const () as usize),
        (
            "_unlock_locales",
            win64_unlock_locales as *const () as usize,
        ),
    ];
    for (name, addr) in fns {
        registry.register_fn("ucrtbase", name, addr);
    }
}
