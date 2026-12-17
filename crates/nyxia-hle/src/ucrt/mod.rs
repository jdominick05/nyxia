//! Clean-room Universal C Runtime (`ucrtbase.dll` & `api-ms-win-crt-*`) HLE exports.

pub mod convert;
pub mod filesystem;
pub mod heap;
pub mod locale;
pub mod math;
pub mod runtime;
pub mod stdio;
pub mod string;
pub mod time;

use std::cell::UnsafeCell;

use crate::exports::ExportRegistry;

pub(crate) const ENOENT: i32 = 2;
pub(crate) const EBADF: i32 = 9;
pub(crate) const EAGAIN: i32 = 11;
pub(crate) const ENOMEM: i32 = 12;
pub(crate) const EACCES: i32 = 13;
pub(crate) const ENOTDIR: i32 = 20;
pub(crate) const EINVAL: i32 = 22;
pub(crate) const EROFS: i32 = 30;
pub(crate) const ERANGE: i32 = 34;
pub(crate) const EILSEQ: i32 = 42;
pub(crate) const STRUNCATE: i32 = 80;

thread_local! {
    static TLS_ERRNO: UnsafeCell<i32> = const { UnsafeCell::new(0) };
}

pub(crate) fn errno_ptr() -> *mut i32 {
    TLS_ERRNO.with(|cell| cell.get())
}

pub(crate) fn set_errno_val(val: i32) {
    TLS_ERRNO.with(|cell| {
        // SAFETY: thread-local cell accessed only on this thread.
        unsafe { *cell.get() = val };
    });
}

/// Register all clean-room UCRT (`ucrtbase.dll` / `api-ms-win-crt-*`) exports.
pub fn register_ucrt_exports(registry: &mut ExportRegistry) {
    math::register(registry);
    string::register(registry);
    convert::register(registry);
    time::register(registry);
    stdio::register(registry);
    runtime::register(registry);
    filesystem::register(registry);
    heap::register(registry);
    locale::register(registry);
}
