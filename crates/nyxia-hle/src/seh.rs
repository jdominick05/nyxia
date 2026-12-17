//! Cross-platform `.pdata` (`RUNTIME_FUNCTION`) and mapped-module span registry.
//!
//! Tracks every live loaded guest module's `[base, base + image_size)` virtual address
//! range and its `.pdata` exception table pointer/count. On Windows x86-64, registers
//! validated `.pdata` tables with the OS unwinder via `RtlAddFunctionTable` and
//! balances every registration with `RtlDeleteFunctionTable` on drop/unload.

use std::sync::{Mutex, OnceLock};

use crate::loader::LoadedImage;

/// Raw Win64 `RUNTIME_FUNCTION` / `IMAGE_RUNTIME_FUNCTION_ENTRY` layout (12 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeFunctionRaw {
    /// RVA of the start of the function.
    pub begin_address: u32,
    /// RVA of the end of the function.
    pub end_address: u32,
    /// RVA of the `UNWIND_INFO` structure.
    pub unwind_info_address: u32,
}

const RUNTIME_FUNCTION_SIZE: usize = std::mem::size_of::<RuntimeFunctionRaw>();
const RUNTIME_FUNCTION_ALIGN: usize = std::mem::align_of::<RuntimeFunctionRaw>();

#[cfg(all(windows, target_arch = "x86_64"))]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn RtlAddFunctionTable(
        function_table: *mut RuntimeFunctionRaw,
        entry_count: u32,
        base_address: u64,
    ) -> u8;
    fn RtlDeleteFunctionTable(function_table: *mut RuntimeFunctionRaw) -> u8;
}

/// Snapshot of a live registered guest module span and optional `.pdata` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisteredModuleSpan {
    /// Mapped module base address (`HMODULE`).
    pub base: usize,
    /// Mapped `SizeOfImage` in bytes.
    pub image_size: usize,
    /// Mapped `.pdata` `RUNTIME_FUNCTION` table address, or `0` if none was registered.
    pub pdata_ptr: usize,
    /// Number of `.pdata` entries at `pdata_ptr`.
    pub entry_count: u32,
    /// Whether `RtlAddFunctionTable` succeeded on the host OS.
    pub os_registered: bool,
}

#[derive(Default)]
struct SpanRegistryState {
    next_id: u64,
    spans: Vec<(u64, RegisteredModuleSpan)>,
}

static SPAN_REGISTRY: OnceLock<Mutex<SpanRegistryState>> = OnceLock::new();

fn registry() -> &'static Mutex<SpanRegistryState> {
    SPAN_REGISTRY.get_or_init(|| Mutex::new(SpanRegistryState::default()))
}

/// RAII guard keeping a module's span and `.pdata` registration alive until dropped.
#[derive(Debug)]
pub struct SehRegistrationGuard {
    id: Option<u64>,
    span: RegisteredModuleSpan,
}

impl SehRegistrationGuard {
    /// Metadata snapshot for this registered module span.
    #[must_use]
    pub const fn span(&self) -> &RegisteredModuleSpan {
        &self.span
    }

    /// Explicitly unregister this span and balance any OS `RtlAddFunctionTable` call.
    pub fn unregister(mut self) {
        self.release();
    }

    fn release(&mut self) {
        let Some(id) = self.id.take() else {
            return;
        };
        let removed = {
            let mut guard = registry().lock().unwrap_or_else(|e| e.into_inner());
            guard
                .spans
                .iter()
                .position(|(entry_id, _)| *entry_id == id)
                .map(|idx| guard.spans.swap_remove(idx).1)
        };
        if let Some(span) = removed {
            unregister_os_function_table(&span);
        }
    }
}

impl Drop for SehRegistrationGuard {
    fn drop(&mut self) {
        self.release();
    }
}

/// Register a guest module's `[base, base + image_size)` span without an OS `.pdata` table.
#[must_use]
pub fn register_module_span(base: usize, image_size: usize) -> SehRegistrationGuard {
    insert_span(RegisteredModuleSpan {
        base,
        image_size,
        pdata_ptr: 0,
        entry_count: 0,
        os_registered: false,
    })
}

/// Register a guest module's `[base, base + image_size)` span and its mapped `.pdata` table.
///
/// On Windows x86-64, calls `RtlAddFunctionTable` when `pdata_ptr` is non-null, 4-byte aligned,
/// inside `[base, base + image_size)`, and `entry_count > 0`.
///
/// # Safety
///
/// If `pdata_ptr != 0 && entry_count > 0`, `pdata_ptr` must point to committed, readable
/// memory containing at least `entry_count` [`RuntimeFunctionRaw`] entries inside
/// `[base, base + image_size)` for the lifetime of the returned [`SehRegistrationGuard`].
#[must_use]
pub unsafe fn register_module_span_with_pdata(
    base: usize,
    image_size: usize,
    pdata_ptr: usize,
    entry_count: u32,
) -> SehRegistrationGuard {
    let valid_pdata = is_valid_pdata_range(base, image_size, pdata_ptr, entry_count);
    let (stored_ptr, stored_count, os_registered) = if valid_pdata {
        #[cfg(all(windows, target_arch = "x86_64"))]
        let os_ok = {
            // SAFETY: Caller guarantees `pdata_ptr` points to committed `entry_count`
            // `RuntimeFunctionRaw` entries within `[base, base + image_size)`.
            unsafe {
                RtlAddFunctionTable(
                    pdata_ptr as *mut RuntimeFunctionRaw,
                    entry_count,
                    base as u64,
                ) != 0
            }
        };
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        let os_ok = false;

        (pdata_ptr, entry_count, os_ok)
    } else {
        (0, 0, false)
    };

    insert_span(RegisteredModuleSpan {
        base,
        image_size,
        pdata_ptr: stored_ptr,
        entry_count: stored_count,
        os_registered,
    })
}

/// Validate and register a mapped [`LoadedImage`]'s virtual span and `.pdata` table.
#[must_use]
pub fn register_loaded_image(image: &LoadedImage) -> SehRegistrationGuard {
    let base = image.base();
    let image_size = image.image_size();
    if base == 0 || image_size == 0 {
        return register_module_span(base, image_size);
    }

    if let Some(dir) = image.pe().exception_directory {
        let pdata_rva = dir.virtual_address as usize;
        let pdata_size = dir.size as usize;
        if pdata_rva != 0
            && pdata_size >= RUNTIME_FUNCTION_SIZE
            && pdata_size.is_multiple_of(RUNTIME_FUNCTION_SIZE)
            && let Some(pdata_end) = pdata_rva.checked_add(pdata_size)
            && pdata_end <= image_size
            && let Some(pdata_ptr) = base.checked_add(pdata_rva)
            && pdata_ptr.is_multiple_of(RUNTIME_FUNCTION_ALIGN)
            && let Ok(entry_count) = u32::try_from(pdata_size / RUNTIME_FUNCTION_SIZE)
            && entry_count > 0
            && image.runtime_function_count() == entry_count as usize
        {
            // SAFETY: `LoadedImage` commits `[base, base + image_size)` for its lifetime,
            // and we verified `pdata_ptr..pdata_ptr + pdata_size` lies within it and is aligned.
            return unsafe {
                register_module_span_with_pdata(base, image_size, pdata_ptr, entry_count)
            };
        }
    }

    register_module_span(base, image_size)
}

/// Look up the mapped module base address (`HMODULE`) containing `pc`.
///
/// Returns `None` if `pc` does not fall inside any active `[base, base + image_size)` span.
#[must_use]
pub fn lookup_module_base_for_pc(pc: usize) -> Option<usize> {
    if pc == 0 {
        return None;
    }
    let guard = registry().lock().unwrap_or_else(|e| e.into_inner());
    guard
        .spans
        .iter()
        .find(|(_, span)| {
            span.base != 0
                && span.image_size != 0
                && pc >= span.base
                && pc < span.base.saturating_add(span.image_size)
        })
        .map(|(_, span)| span.base)
}

/// Return the number of currently active registered module spans across the process.
#[must_use]
pub fn active_span_count() -> usize {
    registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .spans
        .len()
}

fn insert_span(span: RegisteredModuleSpan) -> SehRegistrationGuard {
    let mut guard = registry().lock().unwrap_or_else(|e| e.into_inner());
    let id = guard.next_id;
    guard.next_id = guard.next_id.wrapping_add(1);
    guard.spans.push((id, span.clone()));
    SehRegistrationGuard { id: Some(id), span }
}

fn is_valid_pdata_range(
    base: usize,
    image_size: usize,
    pdata_ptr: usize,
    entry_count: u32,
) -> bool {
    if base == 0 || image_size == 0 || pdata_ptr == 0 || entry_count == 0 {
        return false;
    }
    if !pdata_ptr.is_multiple_of(RUNTIME_FUNCTION_ALIGN) {
        return false;
    }
    let Some(byte_len) = (entry_count as usize).checked_mul(RUNTIME_FUNCTION_SIZE) else {
        return false;
    };
    let Some(image_end) = base.checked_add(image_size) else {
        return false;
    };
    let Some(pdata_end) = pdata_ptr.checked_add(byte_len) else {
        return false;
    };
    pdata_ptr >= base && pdata_end <= image_end
}

fn unregister_os_function_table(span: &RegisteredModuleSpan) {
    #[cfg(all(windows, target_arch = "x86_64"))]
    if span.os_registered && span.pdata_ptr != 0 {
        // SAFETY: `span.pdata_ptr` was registered via `RtlAddFunctionTable` and has not
        // yet been deleted; `SehRegistrationGuard` is dropped before `LoadedImage` unmaps.
        unsafe {
            let _ = RtlDeleteFunctionTable(span.pdata_ptr as *mut RuntimeFunctionRaw);
        }
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    let _ = span;
}
