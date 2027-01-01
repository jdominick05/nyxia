//! Win64 ABI thunks for virtual memory, Win32 heap, and `LocalFree` operations.

use super::*;

nyxia_guest_fn! {
/// Win64 ABI thunk for `VirtualAlloc`.
pub extern "win64" fn win64_virtual_alloc(
        lp_address: usize,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let addr = ctx.virtual_alloc(lp_address, dw_size, fl_allocation_type, fl_protect);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "VirtualAlloc(addr={lp_address:#x}, size={dw_size:#x}, type={fl_allocation_type:#x}, prot={fl_protect:#x}) -> {addr:#x}"
            ));
        }
        addr
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `VirtualProtect`.
///
/// # Safety
/// `lpfl_old_protect` must be non-null and point to writable `u32` storage.
pub unsafe extern "win64" fn win64_virtual_protect(
        lp_address: usize,
        dw_size: usize,
        fl_new_protect: u32,
        lpfl_old_protect: *mut u32,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if lpfl_old_protect.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        match ctx.virtual_protect(lp_address, dw_size, fl_new_protect) {
            Ok(old) => {
                // SAFETY: `lpfl_old_protect` is non-null and writable per Win64 contract.
                unsafe { *lpfl_old_protect = old };
                1
            }
            Err(_) => 0,
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `VirtualFree`.
pub extern "win64" fn win64_virtual_free(
        lp_address: usize,
        dw_size: usize,
        dw_free_type: u32,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        // Capture extent before `virtual_free` removes the allocation (never holding `XMEM_STATE`
        // across `virtual_free`).
        let prune_span = if dw_free_type == MEM_DECOMMIT && dw_size > 0 {
            lp_address
                .checked_add(dw_size)
                .map(|end| (lp_address, end))
        } else if (dw_free_type == MEM_RELEASE
            || dw_free_type == (MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER))
            && dw_size == 0
        {
            ctx.query_virtual_allocation(lp_address).and_then(|info| {
                (info.allocation_base == lp_address)
                    .then(|| info.allocation_base.checked_add(info.allocation_size))
                    .flatten()
                    .map(|end| (info.allocation_base, end))
            })
        } else {
            None
        };
        let freed = ctx.virtual_free(lp_address, dw_size, dw_free_type);
        if freed && let Some((start, end)) = prune_span {
            crate::gamecore::xmem_prune_va_pfn_range(start, end);
        }
        let result = i32::from(freed);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "VirtualFree(addr={lp_address:#x}, size={dw_size:#x}, type={dw_free_type:#x}) -> {result}"
            ));
        }
        result
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `GetProcessHeap`.
pub extern "win64" fn win64_get_process_heap() -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        set_last_error(ERROR_SUCCESS);
        ctx.heap.process_heap()
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `HeapCreate`.
pub extern "win64" fn win64_heap_create(
        fl_options: u32,
        dw_initial_size: usize,
        dw_maximum_size: usize,
    ) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        set_last_error(ERROR_SUCCESS);
        let heap = ctx.heap.create_heap();
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "HeapCreate(flags={fl_options:#x}, init={dw_initial_size}, max={dw_maximum_size}) -> {heap:#x}"
            ));
        }
        heap
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `HeapDestroy`.
pub extern "win64" fn win64_heap_destroy(h_heap: usize) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if ctx.heap.destroy_heap(h_heap) {
            set_last_error(ERROR_SUCCESS);
            1
        } else {
            set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `HeapAlloc`.
pub extern "win64" fn win64_heap_alloc(h_heap: usize, dw_flags: u32, dw_bytes: usize) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let ptr = ctx.heap.alloc(h_heap, dw_flags, dw_bytes);
        if ptr == 0 {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        } else {
            set_last_error(ERROR_SUCCESS);
        }
        if crate::trace::should_trace_capped_hle_call() {
            crate::trace::record_hle_call(format!(
                "HeapAlloc(heap={h_heap:#x}, flags={dw_flags:#x}, bytes={dw_bytes}) -> {ptr:#x}"
            ));
        }
        ptr
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `HeapReAlloc`.
pub extern "win64" fn win64_heap_realloc(
        h_heap: usize,
        dw_flags: u32,
        lp_mem: usize,
        dw_bytes: usize,
    ) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let ptr = ctx.heap.realloc(h_heap, dw_flags, lp_mem, dw_bytes);
        if ptr == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
        } else {
            set_last_error(ERROR_SUCCESS);
        }
        ptr
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `HeapFree`.
pub extern "win64" fn win64_heap_free(h_heap: usize, _dw_flags: u32, lp_mem: usize) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if ctx.heap.free(h_heap, lp_mem) {
            set_last_error(ERROR_SUCCESS);
            1
        } else {
            set_last_error(ERROR_INVALID_PARAMETER);
            0
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `HeapSize`.
pub extern "win64" fn win64_heap_size(h_heap: usize, _dw_flags: u32, lp_mem: usize) -> usize {
        let Some(ctx) = active_ctx() else {
            return usize::MAX;
        };
        match ctx.heap.size(h_heap, lp_mem) {
            Some(sz) => {
                set_last_error(ERROR_SUCCESS);
                sz
            }
            None => {
                set_last_error(ERROR_INVALID_PARAMETER);
                usize::MAX
            }
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!LocalFree`.
pub extern "win64" fn win64_local_free(h_mem: usize) -> usize {
        if h_mem == 0 {
            set_last_error(ERROR_SUCCESS);
            return 0;
        }
        let Some(ctx) = active_ctx() else {
            return h_mem;
        };
        if ctx.heap.free(ctx.heap.process_heap(), h_mem) {
            set_last_error(ERROR_SUCCESS);
            0
        } else {
            set_last_error(ERROR_INVALID_PARAMETER);
            h_mem
        }
    }
}
