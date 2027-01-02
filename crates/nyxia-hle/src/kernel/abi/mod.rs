//! Guest-callable `extern "win64"` HLE ABI thunks dispatching to the active [`KernelContext`].

mod crt;
mod fs;
mod memory;
mod misc;
mod sync;
mod threads;

pub use self::crt::*;
pub use self::fs::*;
pub use self::memory::*;
pub use self::misc::*;
pub use self::sync::*;
pub use self::threads::*;

use std::ffi::c_void;

use self::misc::{STD_ERROR_VAL, STD_INPUT_VAL, STD_OUTPUT_VAL};
use super::*;

const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

fn active_ctx() -> Option<Arc<KernelContext>> {
    let ctx = KernelContext::current();
    if let Some(ref c) = ctx {
        c.modules.sync_active_guest_static_tls();
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
    }
    ctx
}

/// Borrow the active [`KernelContext`] without cloning its [`Arc`].
///
/// Use only in leaf thunks that never call [`KernelContext::enter`] or drop a [`KernelGuard`].
#[inline]
fn with_active_ctx<R>(f: impl FnOnce(&KernelContext) -> R) -> Option<R> {
    let res = KernelContext::with_current(|ctx| {
        ctx.modules.sync_active_guest_static_tls();
        f(ctx)
    });
    if res.is_none() {
        set_last_error(ERROR_INVALID_HANDLE);
    }
    res
}

unsafe fn read_utf16_z(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut units = Vec::new();
    for idx in 0..4096usize {
        // SAFETY: caller passes a NUL-terminated UTF-16 string pointer.
        let ch = unsafe { *ptr.add(idx) };
        if ch == 0 {
            return String::from_utf16(&units).ok();
        }
        units.push(ch);
    }
    None
}
