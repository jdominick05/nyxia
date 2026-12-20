//! Clean-room UCRT `api-ms-win-crt-heap-*` tail HLE exports.

use std::ffi::c_void;

use crate::exports::ExportRegistry;
use crate::kernel::abi::{win64_crt_calloc, win64_crt_free, win64_crt_malloc};

use super::{EINVAL, ENOMEM, runtime, set_errno_val};

nyxia_guest_fn! {
unsafe extern "win64" fn win64_aligned_offset_malloc(
    size: usize,
    alignment: usize,
    offset: usize,
) -> *mut c_void {
    if size == 0 || alignment == 0 || !alignment.is_power_of_two() {
        set_errno_val(EINVAL);
        return std::ptr::null_mut();
    }

    let ptr_size = std::mem::size_of::<usize>();
    let align = alignment.max(ptr_size);
    let Some(total) = size
        .checked_add(align - 1)
        .and_then(|v| v.checked_add(ptr_size))
    else {
        set_errno_val(ENOMEM);
        return std::ptr::null_mut();
    };

    let raw = win64_crt_malloc(total);
    if raw == 0 {
        set_errno_val(ENOMEM);
        return std::ptr::null_mut();
    }

    let min_user = raw + ptr_size;
    let rem = min_user.wrapping_add(offset) & (align - 1);
    let user_addr = if rem == 0 {
        min_user
    } else {
        min_user + (align - rem)
    };

    // SAFETY: `user_addr >= raw + ptr_size`, so `(user_addr - ptr_size)` lies inside the
    // allocated block and is aligned for `usize` (`align >= ptr_size` and `offset` may shift
    // alignment, so use `write_unaligned` to handle arbitrary byte `offset` without UB).
    unsafe {
        ((user_addr - ptr_size) as *mut usize).write_unaligned(raw);
    }

    user_addr as *mut c_void
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_aligned_malloc(size: usize, alignment: usize) -> *mut c_void {
    // SAFETY: delegates to `_aligned_offset_malloc` with zero offset.
    unsafe { win64_aligned_offset_malloc(size, alignment, 0) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_aligned_free(memblock: *mut c_void) {
    if memblock.is_null() {
        return;
    }
    let ptr_size = std::mem::size_of::<usize>();
    // SAFETY: `memblock` was returned by `_aligned_malloc` / `_aligned_offset_malloc`,
    // which stored the original base pointer immediately before `memblock`.
    let raw = unsafe { ((memblock as usize - ptr_size) as *const usize).read_unaligned() };
    win64_crt_free(raw);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_callnewh(size: usize) -> i32 {
    let handler = runtime::get_new_handler();
    if handler == 0 || !crate::error::may_invoke_guest_callback(handler) {
        return 0;
    }
    // SAFETY: caller registered a valid Win64 `_PNH` (`int (*)(size_t)`) via `_set_new_handler`.
    let func: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize) -> i32)= unsafe { std::mem::transmute(handler) };
    // SAFETY: invoking registered Win64 new-handler callback.
    let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { func(size) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_calloc_base(num: usize, size: usize) -> usize {
    let ptr = win64_crt_calloc(num, size);
    if ptr == 0 && num != 0 && size != 0 {
        set_errno_val(ENOMEM);
    }
    ptr
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_free_base(ptr: usize) {
    win64_crt_free(ptr);
}
}

/// Register aligned and base heap UCRT exports on `ucrtbase`.
pub(super) fn register(registry: &mut ExportRegistry) {
    let fns: [(&str, usize); 6] = [
        (
            "_aligned_malloc",
            win64_aligned_malloc as *const () as usize,
        ),
        (
            "_aligned_offset_malloc",
            win64_aligned_offset_malloc as *const () as usize,
        ),
        ("_aligned_free", win64_aligned_free as *const () as usize),
        ("_callnewh", win64_callnewh as *const () as usize),
        ("_calloc_base", win64_calloc_base as *const () as usize),
        ("_free_base", win64_free_base as *const () as usize),
    ];
    for (name, addr) in fns {
        registry.register_fn("ucrtbase", name, addr);
    }
}
