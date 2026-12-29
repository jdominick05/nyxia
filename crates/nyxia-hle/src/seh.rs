//! Cross-platform `.pdata` (`RUNTIME_FUNCTION`) and mapped-module span registry.
//!
//! Tracks every live loaded guest module's `[base, base + image_size)` virtual address
//! range and its `.pdata` exception table pointer/count. On Windows x86-64, registers
//! validated `.pdata` tables with the OS unwinder via `RtlAddFunctionTable` and
//! balances every registration with `RtlDeleteFunctionTable` on drop/unload.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::loader::LoadedImage;

/// Maximum number of module spans mirrored into the lock-free exception-path snapshot table.
///
/// The locked registry remains authoritative for all spans; when more than this many spans
/// are live, the lock-free lookup fails closed and the public lookup falls back to the mutex.
pub const MAX_LOCK_FREE_MODULE_SPANS: usize = 128;

const SPAN_SLOT_READ_RETRIES: usize = 4;

struct AtomicSpanSlot {
    seq: AtomicU32,
    id: AtomicU64,
    base: AtomicUsize,
    image_size: AtomicUsize,
    active: AtomicBool,
}

impl AtomicSpanSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU32::new(0),
            id: AtomicU64::new(0),
            base: AtomicUsize::new(0),
            image_size: AtomicUsize::new(0),
            active: AtomicBool::new(false),
        }
    }
}

static SPAN_SLOTS: [AtomicSpanSlot; MAX_LOCK_FREE_MODULE_SPANS] =
    [const { AtomicSpanSlot::new() }; MAX_LOCK_FREE_MODULE_SPANS];
static SPAN_TABLE_OVERFLOW: AtomicBool = AtomicBool::new(false);
static SPAN_TABLE_GENERATION: AtomicU64 = AtomicU64::new(0);

enum SpanSlotRead {
    StableInactive,
    Stable { base: usize, image_size: usize },
    Unstable,
}

fn publish_span_slot(slot: &AtomicSpanSlot, id: u64, base: usize, image_size: usize) {
    let start = slot.seq.load(Ordering::Relaxed);
    let odd = if start & 1 == 0 {
        start.wrapping_add(1)
    } else {
        start
    };
    let even = odd.wrapping_add(1);
    slot.seq.store(odd, Ordering::SeqCst);
    slot.id.store(id, Ordering::SeqCst);
    slot.base.store(base, Ordering::SeqCst);
    slot.image_size.store(image_size, Ordering::SeqCst);
    slot.active.store(true, Ordering::SeqCst);
    slot.seq.store(even, Ordering::SeqCst);
    SPAN_TABLE_GENERATION.fetch_add(1, Ordering::SeqCst);
}

fn clear_span_slot(slot: &AtomicSpanSlot) {
    let start = slot.seq.load(Ordering::Relaxed);
    let odd = if start & 1 == 0 {
        start.wrapping_add(1)
    } else {
        start
    };
    let even = odd.wrapping_add(1);
    slot.seq.store(odd, Ordering::SeqCst);
    slot.active.store(false, Ordering::SeqCst);
    slot.id.store(0, Ordering::SeqCst);
    slot.base.store(0, Ordering::SeqCst);
    slot.image_size.store(0, Ordering::SeqCst);
    slot.seq.store(even, Ordering::SeqCst);
    SPAN_TABLE_GENERATION.fetch_add(1, Ordering::SeqCst);
}

fn read_span_slot(slot: &AtomicSpanSlot) -> SpanSlotRead {
    for _ in 0..SPAN_SLOT_READ_RETRIES {
        let seq1 = slot.seq.load(Ordering::SeqCst);
        if seq1 & 1 != 0 {
            std::hint::spin_loop();
            continue;
        }
        let active = slot.active.load(Ordering::SeqCst);
        let base = slot.base.load(Ordering::SeqCst);
        let image_size = slot.image_size.load(Ordering::SeqCst);
        let seq2 = slot.seq.load(Ordering::SeqCst);
        if seq1 == seq2 {
            return if active {
                SpanSlotRead::Stable { base, image_size }
            } else {
                SpanSlotRead::StableInactive
            };
        }
        std::hint::spin_loop();
    }
    SpanSlotRead::Unstable
}

fn rebuild_span_table(state: &SpanRegistryState) {
    // Keep readers fail-closed while slots are cleared and republished.
    SPAN_TABLE_OVERFLOW.store(true, Ordering::SeqCst);
    for slot in &SPAN_SLOTS {
        clear_span_slot(slot);
    }
    if state.spans.len() > MAX_LOCK_FREE_MODULE_SPANS {
        return;
    }
    for (idx, (id, span)) in state.spans.iter().enumerate() {
        if let Some(slot) = SPAN_SLOTS.get(idx) {
            publish_span_slot(slot, *id, span.base, span.image_size);
        }
    }
    SPAN_TABLE_OVERFLOW.store(false, Ordering::SeqCst);
}

fn add_span_to_lock_free_table(state: &SpanRegistryState, id: u64, base: usize, image_size: usize) {
    if state.spans.len() > MAX_LOCK_FREE_MODULE_SPANS {
        SPAN_TABLE_OVERFLOW.store(true, Ordering::SeqCst);
        return;
    }
    if SPAN_TABLE_OVERFLOW.load(Ordering::SeqCst) {
        rebuild_span_table(state);
        return;
    }
    let Some(slot) = SPAN_SLOTS
        .iter()
        .find(|slot| !slot.active.load(Ordering::Relaxed))
    else {
        SPAN_TABLE_OVERFLOW.store(true, Ordering::SeqCst);
        return;
    };
    publish_span_slot(slot, id, base, image_size);
}

fn remove_span_from_lock_free_table(state: &SpanRegistryState, id: u64) {
    if SPAN_TABLE_OVERFLOW.load(Ordering::SeqCst) {
        if state.spans.len() <= MAX_LOCK_FREE_MODULE_SPANS {
            rebuild_span_table(state);
        }
        return;
    }
    let mut found = false;
    for slot in &SPAN_SLOTS {
        if slot.active.load(Ordering::Relaxed) && slot.id.load(Ordering::Relaxed) == id {
            clear_span_slot(slot);
            found = true;
            break;
        }
    }
    if !found && state.spans.len() <= MAX_LOCK_FREE_MODULE_SPANS {
        rebuild_span_table(state);
    }
}

const SPAN_TABLE_LOOKUP_RETRIES: usize = 4;

/// Lock-free, allocation-free module span lookup for the exception-dispatch path.
///
/// Returns `Some(base)` for a coherent active span covering `pc` verified by its per-slot
/// seqlock when table overflow is not observed before or after the scan; unrelated slot
/// churn or an unstable other slot does not discard a coherent match. Table generation
/// stability is required only for negative results (retried up to the bounded retry
/// count if an unstable slot or generation change was seen). Returns `None` for
/// `pc == 0`, not found, negative-scan retry exhaustion, or table overflow (fail closed).
/// Never takes a mutex.
pub fn lookup_module_base_for_pc_for_exception(pc: usize) -> Option<usize> {
    if pc == 0 {
        return None;
    }
    for _ in 0..SPAN_TABLE_LOOKUP_RETRIES {
        let generation_before = SPAN_TABLE_GENERATION.load(Ordering::SeqCst);
        if SPAN_TABLE_OVERFLOW.load(Ordering::SeqCst) {
            return None;
        }
        let mut matched = None;
        let mut unstable = false;
        for slot in &SPAN_SLOTS {
            match read_span_slot(slot) {
                SpanSlotRead::Stable { base, image_size } => {
                    if base != 0
                        && image_size != 0
                        && pc
                            .checked_sub(base)
                            .is_some_and(|offset| offset < image_size)
                    {
                        matched = Some(base);
                        break;
                    }
                }
                SpanSlotRead::StableInactive => {}
                SpanSlotRead::Unstable => {
                    unstable = true;
                }
            }
        }
        if SPAN_TABLE_OVERFLOW.load(Ordering::SeqCst) {
            return None;
        }
        if let Some(base) = matched {
            return Some(base);
        }
        if unstable || SPAN_TABLE_GENERATION.load(Ordering::SeqCst) != generation_before {
            std::hint::spin_loop();
            continue;
        }
        return None;
    }
    None
}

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
            let removed = guard
                .spans
                .iter()
                .position(|(entry_id, _)| *entry_id == id)
                .map(|idx| guard.spans.swap_remove(idx));
            if let Some((removed_id, _)) = removed.as_ref() {
                remove_span_from_lock_free_table(&guard, *removed_id);
            }
            removed.map(|(_, span)| span)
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
            && image.runtime_function_count() > 0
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
/// Tries the lock-free snapshot table first, then falls back to the authoritative locked
/// registry when the lock-free table is unavailable, overflowed, or does not match.
#[must_use]
pub fn lookup_module_base_for_pc(pc: usize) -> Option<usize> {
    if pc == 0 {
        return None;
    }
    if let Some(base) = lookup_module_base_for_pc_for_exception(pc) {
        return Some(base);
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

/// Hold the lock that [`lookup_module_base_for_pc`] falls back to, so that a test can show
/// that a path never takes it.
#[doc(hidden)]
#[must_use]
pub fn hold_module_spans_for_test() -> impl Drop {
    registry().lock().unwrap_or_else(|e| e.into_inner())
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
    let base = span.base;
    let image_size = span.image_size;
    guard.spans.push((id, span.clone()));
    add_span_to_lock_free_table(&guard, id, base, image_size);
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
