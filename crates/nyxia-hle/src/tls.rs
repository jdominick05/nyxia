//! Clean-room PE static TLS callback dispatch and dynamic TLS slots (`TlsAlloc`/`TlsFree`/`TlsGetValue`/`TlsSetValue`).

use std::alloc::{Layout, dealloc};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{HleError, HleResult};
use crate::pe::{IMAGE_DIRECTORY_ENTRY_TLS, PeImage};

/// Win32 `DLL_PROCESS_DETACH` notification reason.
pub const DLL_PROCESS_DETACH: u32 = 0;
/// Win32 `DLL_PROCESS_ATTACH` notification reason.
pub const DLL_PROCESS_ATTACH: u32 = 1;
/// Win32 `DLL_THREAD_ATTACH` notification reason.
pub const DLL_THREAD_ATTACH: u32 = 2;
/// Win32 `DLL_THREAD_DETACH` notification reason.
pub const DLL_THREAD_DETACH: u32 = 3;

/// Win32 `TLS_OUT_OF_INDEXES` sentinel returned by `TlsAlloc` when all slots are in use.
pub const TLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;

/// Default maximum dynamic TLS slot count per [`TlsManager`].
pub const DEFAULT_TLS_CAPACITY: usize = 1088;

const MAX_TLS_CALLBACKS: usize = 256;

static NEXT_TLS_MANAGER_ID: AtomicUsize = AtomicUsize::new(1);

thread_local! {
    static THREAD_TLS_SLOTS: RefCell<HashMap<(usize, u32), (u64, usize)>> = RefCell::new(HashMap::new());
}

#[derive(Debug, Clone, Copy, Default)]
struct TlsSlotMeta {
    in_use: bool,
    generation: u64,
}

/// Thread-safe dynamic TLS slot allocator with per-thread slot storage.
#[derive(Debug)]
pub struct TlsManager {
    id: usize,
    slots: Mutex<Vec<TlsSlotMeta>>,
}

impl Default for TlsManager {
    fn default() -> Self {
        Self::new(DEFAULT_TLS_CAPACITY)
    }
}

impl TlsManager {
    /// Create a [`TlsManager`] supporting up to `capacity` concurrent TLS indices.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            id: NEXT_TLS_MANAGER_ID.fetch_add(1, Ordering::Relaxed),
            slots: Mutex::new(vec![TlsSlotMeta::default(); capacity]),
        }
    }

    /// Maximum number of concurrent dynamic TLS slots.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Number of currently allocated dynamic TLS slots.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|s| s.in_use)
            .count()
    }

    /// Allocate the lowest available TLS slot index, or [`TLS_OUT_OF_INDEXES`] if full.
    pub fn alloc(&self) -> u32 {
        let mut guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        for (idx, slot) in guard.iter_mut().enumerate() {
            if !slot.in_use {
                slot.in_use = true;
                slot.generation = slot.generation.wrapping_add(1);
                return u32::try_from(idx).unwrap_or(TLS_OUT_OF_INDEXES);
            }
        }
        TLS_OUT_OF_INDEXES
    }

    /// Free a previously allocated TLS slot index. Returns `false` if invalid or not allocated.
    pub fn free(&self, index: u32) -> bool {
        let Ok(idx) = usize::try_from(index) else {
            return false;
        };
        let mut guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot) = guard.get_mut(idx) else {
            return false;
        };
        if !slot.in_use {
            return false;
        }
        slot.in_use = false;
        slot.generation = slot.generation.wrapping_add(1);
        true
    }

    /// Read the calling thread's value for TLS `index`.
    ///
    /// Returns `Err(())` if `index` is invalid or not currently allocated.
    pub fn get_value(&self, index: u32) -> Result<usize, ()> {
        let generation = {
            let idx = usize::try_from(index).map_err(|_| ())?;
            let guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            let slot = guard.get(idx).ok_or(())?;
            if !slot.in_use {
                return Err(());
            }
            slot.generation
        };

        let val = THREAD_TLS_SLOTS.with(|map| {
            map.borrow()
                .get(&(self.id, index))
                .and_then(|&(g, v)| (g == generation).then_some(v))
                .unwrap_or(0)
        });
        Ok(val)
    }

    /// Store `value` in the calling thread's slot for TLS `index`.
    ///
    /// Returns `false` if `index` is invalid or not currently allocated.
    pub fn set_value(&self, index: u32, value: usize) -> bool {
        let generation = {
            let Ok(idx) = usize::try_from(index) else {
                return false;
            };
            let guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            let Some(slot) = guard.get(idx) else {
                return false;
            };
            if !slot.in_use {
                return false;
            }
            slot.generation
        };

        THREAD_TLS_SLOTS.with(|map| {
            map.borrow_mut()
                .insert((self.id, index), (generation, value));
        });
        true
    }
}

/// Count static TLS callbacks in a raw (unmapped) PE32+ image without executing them.
pub fn count_tls_callbacks_in_pe(pe: &PeImage, bytes: &[u8]) -> HleResult<usize> {
    let Some(tls_dir) = pe.data_directory(IMAGE_DIRECTORY_ENTRY_TLS) else {
        return Ok(0);
    };
    if !tls_dir.is_present() {
        return Ok(0);
    }
    let Some(tls) = &pe.tls else {
        return Ok(0);
    };
    if tls.address_of_callbacks == 0 {
        return Ok(0);
    }

    let rva_u64 = tls
        .address_of_callbacks
        .checked_sub(pe.optional.image_base)
        .ok_or_else(|| {
            HleError::BoundsViolation(format!(
                "TLS AddressOfCallBacks ({:#x}) is below ImageBase ({:#x})",
                tls.address_of_callbacks, pe.optional.image_base
            ))
        })?;
    let base_rva = u32::try_from(rva_u64).map_err(|_| {
        HleError::BoundsViolation(format!(
            "TLS AddressOfCallBacks RVA ({rva_u64:#x}) overflows u32"
        ))
    })?;
    let image_base = pe.optional.image_base;
    let image_end = image_base.saturating_add(u64::from(pe.optional.size_of_image));

    let mut count = 0usize;
    for idx in 0..MAX_TLS_CALLBACKS {
        let slot_rva = base_rva
            .checked_add((idx * 8) as u32)
            .ok_or_else(|| HleError::BoundsViolation("TLS callback RVA overflow".into()))?;
        let off = pe.rva_to_file_offset(bytes, slot_rva, 8)?;
        let cb_va = u64::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]);
        if cb_va == 0 {
            break;
        }
        if cb_va < image_base || cb_va >= image_end {
            return Err(HleError::BoundsViolation(format!(
                "TLS callback entry ({cb_va:#x}) outside image {image_base:#x}..{image_end:#x}"
            )));
        }
        count += 1;
    }

    Ok(count)
}

/// Extract runtime static TLS callback addresses from a mapped PE32+ image.
///
/// Validates that `AddressOfCallBacks` and every non-zero callback entry fall
/// inside `[base, base + SizeOfImage)`.
///
/// # Safety
///
/// `[base, base + pe.optional.size_of_image)` must be readable mapped image memory.
pub unsafe fn collect_tls_callbacks(pe: &PeImage, base: usize) -> HleResult<Vec<usize>> {
    let Some(tls_dir) = pe.data_directory(IMAGE_DIRECTORY_ENTRY_TLS) else {
        return Ok(Vec::new());
    };
    if !tls_dir.is_present() || pe.tls.is_none() {
        return Ok(Vec::new());
    }

    let image_size = pe.optional.size_of_image as usize;
    let image_end = base
        .checked_add(image_size)
        .ok_or_else(|| HleError::BoundsViolation("mapped image end overflow".into()))?;

    let dir_rva = tls_dir.virtual_address as usize;
    let dir_end = dir_rva
        .checked_add(40)
        .ok_or_else(|| HleError::BoundsViolation("TLS directory RVA overflow".into()))?;
    if dir_end > image_size {
        return Err(HleError::BoundsViolation(
            "TLS directory extends past SizeOfImage".into(),
        ));
    }

    // Read relocated `AddressOfCallBacks` (offset 24 in IMAGE_TLS_DIRECTORY64).
    // SAFETY: `base + dir_rva + 24 .. + 32` is within `[base, base + image_size)`.
    let callbacks_va =
        unsafe { std::ptr::read_unaligned((base + dir_rva + 24) as *const u64) } as usize;
    if callbacks_va == 0 {
        return Ok(Vec::new());
    }

    if callbacks_va < base || callbacks_va >= image_end {
        return Err(HleError::BoundsViolation(format!(
            "TLS AddressOfCallBacks ({callbacks_va:#x}) outside mapped image {base:#x}..{image_end:#x}"
        )));
    }

    let mut callbacks = Vec::new();
    for idx in 0..MAX_TLS_CALLBACKS {
        let slot_addr = callbacks_va
            .checked_add(idx * 8)
            .ok_or_else(|| HleError::BoundsViolation("TLS callback array overflow".into()))?;
        let slot_end = slot_addr
            .checked_add(8)
            .ok_or_else(|| HleError::BoundsViolation("TLS callback slot overflow".into()))?;
        if slot_end > image_end {
            return Err(HleError::BoundsViolation(
                "TLS callback array extends past SizeOfImage without NULL terminator".into(),
            ));
        }

        // SAFETY: `slot_addr..slot_end` lies within `[base, image_end)`.
        let cb_va = unsafe { std::ptr::read_unaligned(slot_addr as *const u64) } as usize;
        if cb_va == 0 {
            break;
        }
        if cb_va < base || cb_va >= image_end {
            return Err(HleError::BoundsViolation(format!(
                "TLS callback entry ({cb_va:#x}) outside mapped image {base:#x}..{image_end:#x}"
            )));
        }
        callbacks.push(cb_va);
    }

    Ok(callbacks)
}

/// Invoke all static TLS callbacks for a mapped PE32+ image with `reason`.
///
/// # Safety
///
/// All callback pointers in the image's TLS callback table must point to valid
/// `extern "win64" fn(usize, u32, usize)` machine code.
pub unsafe fn run_tls_callbacks(pe: &PeImage, base: usize, reason: u32) -> HleResult<usize> {
    // SAFETY: caller guarantees mapped image memory is valid and callbacks are executable Win64 code.
    let callbacks = unsafe { collect_tls_callbacks(pe, base)? };
    if !callbacks.is_empty() {
        crate::error::require_x86_64_guest_execution()?;
    }
    let count = callbacks.len();
    if count > 0 {
        let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
        for cb_addr in callbacks {
            // SAFETY: `cb_addr` is a validated in-image Win64 TLS callback pointer.
            let func: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, u32, usize)) =
                unsafe { std::mem::transmute(cb_addr) };
            unsafe { func(base, reason, 0) };
        }
    }
    Ok(count)
}

/// Default minimum static TLS slot index reserved for guest PE32+ modules
/// (above the 1,088-slot standard Windows TLS range and the 256-slot host copy window).
pub const GUEST_STATIC_TLS_BASE_INDEX: u32 = 1088;

/// Maximum permitted total size (`raw_data.len() + size_of_zero_fill`) of a single
/// guest module's static TLS block (16 MiB).
pub const MAX_STATIC_TLS_BLOCK_SIZE: usize = 16 * 1024 * 1024;

/// Maximum permitted `gs:[0x58]` table length for guest static TLS guards.
pub const MAX_STATIC_TLS_SLOTS: usize = 4096;

/// Extracted PE32+ static TLS template from `IMAGE_TLS_DIRECTORY64`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticTlsTemplate {
    /// Initialized static TLS template bytes (`StartAddressOfRawData..EndAddressOfRawData`).
    pub raw_data: Vec<u8>,
    /// Trailing zero-fill byte count (`SizeOfZeroFill`).
    pub size_of_zero_fill: usize,
    /// Required block alignment in bytes (power of two, `16..=4096`).
    pub alignment: usize,
    /// RVA of the 4-byte `AddressOfIndex` slot within the mapped image.
    pub address_of_index_rva: usize,
}

/// Extract and validate [`StaticTlsTemplate`] from a mapped PE32+ image.
///
/// Returns `Ok(None)` if `pe.tls` (`IMAGE_DIRECTORY_ENTRY_TLS`) is absent.
///
/// # Safety
///
/// `[base, base + pe.optional.size_of_image)` must be readable mapped image memory.
pub unsafe fn extract_static_tls_template(
    pe: &PeImage,
    base: usize,
) -> HleResult<Option<StaticTlsTemplate>> {
    let Some(tls) = &pe.tls else {
        return Ok(None);
    };

    let image_size = pe.optional.size_of_image as usize;
    let index_rva_u64 = tls
        .address_of_index
        .checked_sub(pe.optional.image_base)
        .ok_or_else(|| {
            HleError::BoundsViolation(format!(
                "TLS AddressOfIndex ({:#x}) is below ImageBase ({:#x})",
                tls.address_of_index, pe.optional.image_base
            ))
        })?;
    let address_of_index_rva = usize::try_from(index_rva_u64).map_err(|_| {
        HleError::BoundsViolation(format!(
            "TLS AddressOfIndex RVA ({index_rva_u64:#x}) overflows usize"
        ))
    })?;
    if address_of_index_rva
        .checked_add(4)
        .is_none_or(|end| end > image_size)
    {
        return Err(HleError::BoundsViolation(format!(
            "TLS AddressOfIndex RVA ({address_of_index_rva:#x}) exceeds SizeOfImage ({image_size:#x})"
        )));
    }

    let raw_data = if tls.start_address_of_raw_data == 0 && tls.end_address_of_raw_data == 0 {
        Vec::new()
    } else {
        if tls.end_address_of_raw_data < tls.start_address_of_raw_data {
            return Err(HleError::BoundsViolation(format!(
                "TLS EndAddressOfRawData ({:#x}) < StartAddressOfRawData ({:#x})",
                tls.end_address_of_raw_data, tls.start_address_of_raw_data
            )));
        }
        let start_rva_u64 = tls
            .start_address_of_raw_data
            .checked_sub(pe.optional.image_base)
            .ok_or_else(|| {
                HleError::BoundsViolation(format!(
                    "TLS StartAddressOfRawData ({:#x}) is below ImageBase ({:#x})",
                    tls.start_address_of_raw_data, pe.optional.image_base
                ))
            })?;
        let end_rva_u64 = tls
            .end_address_of_raw_data
            .checked_sub(pe.optional.image_base)
            .ok_or_else(|| {
                HleError::BoundsViolation(format!(
                    "TLS EndAddressOfRawData ({:#x}) is below ImageBase ({:#x})",
                    tls.end_address_of_raw_data, pe.optional.image_base
                ))
            })?;
        let start_rva = usize::try_from(start_rva_u64).map_err(|_| {
            HleError::BoundsViolation("TLS StartAddressOfRawData RVA overflows usize".into())
        })?;
        let end_rva = usize::try_from(end_rva_u64).map_err(|_| {
            HleError::BoundsViolation("TLS EndAddressOfRawData RVA overflows usize".into())
        })?;
        if end_rva > image_size {
            return Err(HleError::BoundsViolation(format!(
                "TLS raw data range ({start_rva:#x}..{end_rva:#x}) exceeds SizeOfImage ({image_size:#x})"
            )));
        }
        let len = end_rva - start_rva;
        let mut buf = vec![0u8; len];
        if len > 0 {
            // SAFETY: `start_rva..end_rva` is within `[0, image_size)` of mapped `base`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (base + start_rva) as *const u8,
                    buf.as_mut_ptr(),
                    len,
                );
            }
        }
        buf
    };

    let align_bits = (tls.characteristics >> 20) & 0xF;
    let alignment = if align_bits != 0 {
        (1usize << (align_bits - 1)).clamp(16, 4096)
    } else {
        16
    };

    let size_of_zero_fill = tls.size_of_zero_fill as usize;
    let total_size = raw_data
        .len()
        .checked_add(size_of_zero_fill)
        .ok_or_else(|| HleError::BoundsViolation("TLS static block size overflows usize".into()))?;
    if total_size > MAX_STATIC_TLS_BLOCK_SIZE {
        return Err(HleError::BoundsViolation(format!(
            "TLS static block size ({total_size:#x}) exceeds maximum ({MAX_STATIC_TLS_BLOCK_SIZE:#x})"
        )));
    }

    Ok(Some(StaticTlsTemplate {
        raw_data,
        size_of_zero_fill,
        alignment,
        address_of_index_rva,
    }))
}

struct AlignedTlsBlock {
    ptr: *mut u8,
    layout: Layout,
}

impl Drop for AlignedTlsBlock {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated with `alloc_zeroed(self.layout)`.
            unsafe { dealloc(self.ptr, self.layout) };
        }
    }
}

/// RAII guard installing per-thread guest static TLS blocks into `gs:[0x58]`
/// (`ThreadLocalStoragePointer`) while preserving all host TLS slots.
///
/// Restores the previous `gs:[0x58]` pointer on [`Drop`], safely unlinking even if
/// nested guards are dropped out of LIFO order. Calling `mem::forget` on an active
/// guard will leave `gs:[0x58]` pointing to the guest table for the remainder of that
/// thread's lifetime. On non-Windows-x86_64 targets or when no guest modules have static
/// TLS templates, this is an inert no-op guard.
pub struct GuestStaticTlsGuard {
    #[cfg(all(windows, target_arch = "x86_64"))]
    id: u64,
    #[cfg(all(windows, target_arch = "x86_64"))]
    _not_send: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl std::fmt::Debug for GuestStaticTlsGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            f.debug_struct("GuestStaticTlsGuard")
                .field("active", &(self.id != 0))
                .field("id", &self.id)
                .finish()
        }
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        {
            f.debug_struct("GuestStaticTlsGuard")
                .field("active", &false)
                .finish()
        }
    }
}

impl GuestStaticTlsGuard {
    /// Create an inert no-op guard.
    #[must_use]
    pub fn inert() -> Self {
        Self {
            #[cfg(all(windows, target_arch = "x86_64"))]
            id: 0,
            #[cfg(all(windows, target_arch = "x86_64"))]
            _not_send: std::marker::PhantomData,
        }
    }

    /// Install per-thread guest static TLS blocks for `(static_tls_index, template)` pairs.
    pub fn enter(templates: &[(u32, StaticTlsTemplate)]) -> HleResult<Self> {
        if templates.is_empty() {
            return Ok(Self::inert());
        }
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            win_tls::enter_guest_static_tls(templates)
        }
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        {
            Ok(Self::inert())
        }
    }

    /// Install per-thread guest static TLS blocks for `(static_tls_index, template)` pairs,
    /// or a lightweight upgradeable placeholder if `templates` is empty (so a later
    /// [`Self::refresh_active`] on this thread can install blocks in place).
    pub fn enter_upgradeable(templates: &[(u32, StaticTlsTemplate)]) -> HleResult<Self> {
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            win_tls::enter_guest_static_tls(templates)
        }
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        {
            let _ = templates;
            Ok(Self::inert())
        }
    }

    /// Returns `true` if a [`GuestStaticTlsGuard`] is currently active on the calling thread,
    /// and if so, refreshes its `gs:[0x58]` table in-place to include any newly loaded
    /// `(static_tls_index, template)` pairs while preserving all existing host and guest slots.
    pub fn refresh_active(templates: &[(u32, StaticTlsTemplate)]) -> HleResult<bool> {
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            win_tls::refresh_active_guest_static_tls(templates)
        }
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        {
            let _ = templates;
            Ok(false)
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
impl Drop for GuestStaticTlsGuard {
    fn drop(&mut self) {
        if self.id != 0 {
            win_tls::drop_guard_by_id(self.id);
        }
    }
}

/// Query the current host thread's readable `gs:[0x58]` TLS slot count.
#[must_use]
pub fn host_tls_slot_count() -> usize {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        // SAFETY: Reads `gs:[0x58]` on Windows x86_64 and bounds-checks via `HeapSize`/`VirtualQuery`.
        let ptr = unsafe { win_tls::read_gs_tls_pointer() };
        win_tls::probe_host_tls_slot_count(ptr)
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        0
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) unsafe fn read_gs_tls_pointer() -> *mut *mut u8 {
    // SAFETY: Caller is on a Windows x86-64 thread; `gs:[0x58]` is always readable.
    unsafe { win_tls::read_gs_tls_pointer() }
}

#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) unsafe fn write_gs_tls_pointer(ptr: *mut *mut u8) {
    // SAFETY: Caller ensures `ptr` is a valid Win64 `ThreadLocalStoragePointer`.
    unsafe { win_tls::write_gs_tls_pointer(ptr) };
}

/// Query `(base_address, region_size, state, protect)` for the committed/readable-probe
/// `VirtualQuery` path shared by exception-dispatch argument validation.
#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) fn query_memory_region(addr: usize) -> Option<(usize, usize, u32, u32)> {
    win_tls::query_memory_region(addr)
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod win_tls {
    use core::ffi::c_void;
    use std::alloc::{Layout, alloc_zeroed};
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{
        AlignedTlsBlock, GUEST_STATIC_TLS_BASE_INDEX, GuestStaticTlsGuard,
        MAX_STATIC_TLS_BLOCK_SIZE, MAX_STATIC_TLS_SLOTS, StaticTlsTemplate,
    };
    use crate::error::{HleError, HleResult};

    static NEXT_GUARD_ID: AtomicU64 = AtomicU64::new(1);

    thread_local! {
        static ACTIVE_GUEST_TLS_LEN: Cell<usize> = const { Cell::new(0) };
        static GUARD_STACK: RefCell<Vec<ActiveTlsTable>> = const { RefCell::new(Vec::new()) };
    }

    pub struct ActiveTlsTable {
        pub id: u64,
        pub swapped: bool,
        pub old_ptr: *mut *mut u8,
        pub prev_len: usize,
        pub table: Box<[*mut u8]>,
        pub blocks: Vec<AlignedTlsBlock>,
        pub swap_frame: Option<Box<crate::tls_bridge::win64::ThreadTlsSwapFrame>>,
        pub prev_swap_frame: *mut crate::tls_bridge::win64::ThreadTlsSwapFrame,
    }

    pub fn drop_guard_by_id(id: u64) {
        let use_bridge = crate::tls_bridge::slot0_bridge_available();
        let removed = GUARD_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            let Some(pos) = stack.iter().position(|entry| entry.id == id) else {
                return None;
            };
            if pos + 1 == stack.len() {
                let entry = stack.pop().unwrap();
                if use_bridge {
                    if entry.swap_frame.is_some() {
                        crate::tls_bridge::win64::set_thread_swap_frame(entry.prev_swap_frame);
                    }
                } else if entry.swapped {
                    // SAFETY: `entry` was the innermost swapped guard; restoring `old_ptr`
                    // before `entry.table` and `entry.blocks` drop.
                    unsafe { write_gs_tls_pointer(entry.old_ptr) };
                    set_active_guest_tls_len(entry.prev_len);
                }
                Some(entry)
            } else {
                // Out-of-order drop: splice `swapped`/`old_ptr`/`prev_len` and transfer
                // block ownership into the next inner guard so surviving tables stay valid
                // and the innermost guard restores the original `gs:[0x58]` when it drops.
                let mut entry = stack.remove(pos);
                if entry.swap_frame.is_some() && stack[pos].swap_frame.is_none() {
                    stack[pos].prev_swap_frame = entry.prev_swap_frame;
                    stack[pos].swap_frame = entry.swap_frame.take();
                } else if entry.swap_frame.is_some() {
                    stack[pos].prev_swap_frame = entry.prev_swap_frame;
                }
                if entry.swapped && !stack[pos].swapped {
                    stack[pos].swapped = true;
                    stack[pos].old_ptr = entry.old_ptr;
                    stack[pos].prev_len = entry.prev_len;
                    stack[pos].table = std::mem::take(&mut entry.table);
                } else if entry.swapped {
                    stack[pos].old_ptr = entry.old_ptr;
                    stack[pos].prev_len = entry.prev_len;
                }
                stack[pos].blocks.append(&mut entry.blocks);
                Some(entry)
            }
        });
        drop(removed);
    }

    #[repr(C)]
    struct MemoryBasicInformation {
        base_address: *mut c_void,
        allocation_base: *mut c_void,
        allocation_protect: u32,
        partition_id: u16,
        _pad: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        type_: u32,
    }

    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_GUARD: u32 = 0x100;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32EnumProcessModules(
            h_process: *mut c_void,
            lph_module: *mut *mut c_void,
            cb: u32,
            lpcb_needed: *mut u32,
        ) -> i32;
        fn VirtualQuery(
            lp_address: *const c_void,
            lp_buffer: *mut MemoryBasicInformation,
            dw_length: usize,
        ) -> usize;
    }

    #[inline]
    pub unsafe fn read_gs_tls_pointer() -> *mut *mut u8 {
        let ptr: *mut *mut u8;
        // SAFETY: `gs:[0x58]` is the Win64 TEB `ThreadLocalStoragePointer` field.
        unsafe {
            core::arch::asm!(
                "mov {}, gs:[0x58]",
                out(reg) ptr,
                options(nostack, readonly, preserves_flags)
            );
        }
        ptr
    }

    #[inline]
    pub unsafe fn write_gs_tls_pointer(ptr: *mut *mut u8) {
        // SAFETY: Restores or installs `gs:[0x58]` `ThreadLocalStoragePointer` on Win64.
        unsafe {
            core::arch::asm!(
                "mov gs:[0x58], {}",
                in(reg) ptr,
                options(nostack, preserves_flags)
            );
        }
    }

    pub fn set_active_guest_tls_len(len: usize) {
        ACTIVE_GUEST_TLS_LEN.with(|c| c.set(len));
    }

    pub fn query_memory_region(addr: usize) -> Option<(usize, usize, u32, u32)> {
        let mut mbi = MemoryBasicInformation {
            base_address: std::ptr::null_mut(),
            allocation_base: std::ptr::null_mut(),
            allocation_protect: 0,
            partition_id: 0,
            _pad: 0,
            region_size: 0,
            state: 0,
            protect: 0,
            type_: 0,
        };
        // SAFETY: `mbi` is valid writable stack storage of `size_of::<MemoryBasicInformation>()`.
        let queried = unsafe {
            VirtualQuery(
                addr as *const c_void,
                &mut mbi,
                std::mem::size_of::<MemoryBasicInformation>(),
            )
        };
        if queried < std::mem::size_of::<MemoryBasicInformation>() {
            return None;
        }
        Some((
            mbi.base_address as usize,
            mbi.region_size,
            mbi.state,
            mbi.protect,
        ))
    }

    fn is_readable_range(addr: usize, len: usize) -> bool {
        if addr == 0 || len == 0 {
            return false;
        }
        let mut mbi = MemoryBasicInformation {
            base_address: std::ptr::null_mut(),
            allocation_base: std::ptr::null_mut(),
            allocation_protect: 0,
            partition_id: 0,
            _pad: 0,
            region_size: 0,
            state: 0,
            protect: 0,
            type_: 0,
        };
        // SAFETY: `mbi` is valid writable stack storage of `size_of::<MemoryBasicInformation>()`.
        let queried = unsafe {
            VirtualQuery(
                addr as *const c_void,
                &mut mbi,
                std::mem::size_of::<MemoryBasicInformation>(),
            )
        };
        if queried == 0
            || mbi.state != MEM_COMMIT
            || (mbi.protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0
        {
            return false;
        }
        let region_end = (mbi.base_address as usize).saturating_add(mbi.region_size);
        addr.checked_add(len).is_some_and(|end| end <= region_end)
    }

    fn host_module_static_tls_slot_count() -> Option<usize> {
        let mut mods = [std::ptr::null_mut::<c_void>(); 512];
        let mut needed: u32 = 0;
        // SAFETY: `mods` is a valid writable buffer of `size_of_val(&mods)` bytes.
        let ok = unsafe {
            K32EnumProcessModules(
                GetCurrentProcess(),
                mods.as_mut_ptr(),
                std::mem::size_of_val(&mods) as u32,
                &mut needed,
            )
        };
        if ok == 0 {
            return None;
        }
        let count = ((needed as usize) / std::mem::size_of::<*mut c_void>()).min(mods.len());
        let mut max_index: Option<u32> = None;

        for &hmod in &mods[..count] {
            let base = hmod as usize;
            if base == 0 || (base & 0x3) != 0 || !is_readable_range(base, 0x40) {
                continue;
            }
            // SAFETY: `base..base+0x40` was verified readable via `VirtualQuery`.
            let dos_magic = unsafe { std::ptr::read_unaligned(base as *const u16) };
            if dos_magic != 0x5A4D {
                continue;
            }
            // SAFETY: `e_lfanew` at offset `0x3C` is within the verified 0x40-byte DOS header.
            let e_lfanew =
                unsafe { std::ptr::read_unaligned((base + 0x3C) as *const u32) } as usize;
            if !(0x40..0x1000).contains(&e_lfanew)
                || !is_readable_range(base + e_lfanew, 24 + 112 + 10 * 8)
            {
                continue;
            }
            let nt = base + e_lfanew;
            // SAFETY: `nt..nt+24+112+80` was verified readable via `VirtualQuery`.
            let pe_sig = unsafe { std::ptr::read_unaligned(nt as *const u32) };
            let opt = nt + 24;
            let opt_magic = unsafe { std::ptr::read_unaligned(opt as *const u16) };
            if pe_sig != 0x0000_4550 || opt_magic != 0x020B {
                continue;
            }
            // SAFETY: `SizeOfImage` (offset 56) and `NumberOfRvaAndSizes` (offset 108) in PE32+ optional header.
            let size_of_image =
                unsafe { std::ptr::read_unaligned((opt + 56) as *const u32) } as usize;
            let num_dirs = unsafe { std::ptr::read_unaligned((opt + 108) as *const u32) };
            if num_dirs <= 9 {
                continue;
            }
            // `DataDirectory[9]` = `IMAGE_DIRECTORY_ENTRY_TLS` at `opt + 112 + 9 * 8`.
            let tls_dd = opt + 112 + 9 * 8;
            let tls_rva = unsafe { std::ptr::read_unaligned(tls_dd as *const u32) } as usize;
            let tls_size = unsafe { std::ptr::read_unaligned((tls_dd + 4) as *const u32) };
            if tls_rva == 0 || tls_size < 40 || tls_rva.saturating_add(40) > size_of_image {
                continue;
            }
            let tls_dir = base + tls_rva;
            if !is_readable_range(tls_dir, 40) {
                continue;
            }
            // `AddressOfIndex` is at offset 16 in `IMAGE_TLS_DIRECTORY64`.
            let addr_of_index =
                unsafe { std::ptr::read_unaligned((tls_dir + 16) as *const u64) } as usize;
            if addr_of_index < base
                || addr_of_index.saturating_add(4) > base.saturating_add(size_of_image)
                || !is_readable_range(addr_of_index, 4)
            {
                continue;
            }
            let tls_index = unsafe { std::ptr::read_unaligned(addr_of_index as *const u32) };
            if tls_index < 1024 {
                max_index = Some(max_index.map_or(tls_index, |m| m.max(tls_index)));
            }
        }

        Some(max_index.map_or(0, |m| (m as usize) + 1))
    }

    pub fn probe_host_tls_slot_count(old_ptr: *mut *mut u8) -> usize {
        if old_ptr.is_null() {
            return 0;
        }

        let mut mbi = MemoryBasicInformation {
            base_address: std::ptr::null_mut(),
            allocation_base: std::ptr::null_mut(),
            allocation_protect: 0,
            partition_id: 0,
            _pad: 0,
            region_size: 0,
            state: 0,
            protect: 0,
            type_: 0,
        };
        // SAFETY: `mbi` is valid writable stack storage of `size_of::<MemoryBasicInformation>()`.
        let queried = unsafe {
            VirtualQuery(
                old_ptr as *const c_void,
                &mut mbi,
                std::mem::size_of::<MemoryBasicInformation>(),
            )
        };
        if queried == 0
            || mbi.state != MEM_COMMIT
            || (mbi.protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0
        {
            return 0;
        }
        let region_end = (mbi.base_address as usize).saturating_add(mbi.region_size);
        let region_slots = region_end.saturating_sub(old_ptr as usize) / 8;

        // Derive the true host `gs:[0x58]` array length (`LdrpNumberOfTlsEntries`) from
        // loaded host modules' `IMAGE_TLS_DIRECTORY64::AddressOfIndex` slots, clamped to
        // the `VirtualQuery`-verified committed region.
        host_module_static_tls_slot_count()
            .unwrap_or(0)
            .min(region_slots)
    }

    /// Copy `count` pointer slots from `src` (`gs:[0x58]`) into `dst` without requiring 8-byte
    /// alignment on `src`.
    ///
    /// # Safety
    ///
    /// `src` must be readable for `count` `usize`-sized slots (guaranteed either by
    /// `ACTIVE_GUEST_TLS_LEN` for an outer `ActiveTlsTable.table` allocation or by
    /// `probe_host_tls_slot_count`'s `VirtualQuery` `MEM_COMMIT` region bound).
    unsafe fn copy_host_tls_slots(src: *const *mut u8, dst: &mut [*mut u8], count: usize) {
        for (i, slot) in dst[..count].iter_mut().enumerate() {
            // SAFETY: Caller guarantees `src.add(i)` is within the readable `count`-slot range.
            *slot = unsafe { std::ptr::read_unaligned(src.add(i)) };
        }
    }

    pub fn enter_guest_static_tls(
        templates: &[(u32, StaticTlsTemplate)],
    ) -> HleResult<GuestStaticTlsGuard> {
        let id = NEXT_GUARD_ID.fetch_add(1, Ordering::Relaxed);
        let use_bridge = crate::tls_bridge::slot0_bridge_available();
        let Some(max_guest_index) = templates.iter().map(|(idx, _)| *idx as usize).max() else {
            let (swap_frame, prev_swap_frame) =
                if use_bridge && crate::tls_bridge::win64::current_thread_swap_frame().is_null() {
                    // Install a pass-through swap frame (`guest_tls_ptr = host_tls_ptr`) so
                    // `GuestTlsExecScope` tracks `in_guest == 1` across `LoadLibrary` calls that
                    // upgrade this placeholder via `refresh_active_guest_static_tls`.
                    // SAFETY: Reads current thread's `gs:[0x58]` (host pointer).
                    let host_tls_ptr = unsafe { read_gs_tls_pointer() };
                    let mut frame = Box::new(crate::tls_bridge::win64::ThreadTlsSwapFrame::new(
                        host_tls_ptr,
                        host_tls_ptr,
                    ));
                    let frame_ptr: *mut crate::tls_bridge::win64::ThreadTlsSwapFrame = &mut *frame;
                    crate::tls_bridge::win64::set_thread_swap_frame(frame_ptr);
                    (Some(frame), std::ptr::null_mut())
                } else {
                    (None, std::ptr::null_mut())
                };
            GUARD_STACK.with(|stack| {
                stack.borrow_mut().push(ActiveTlsTable {
                    id,
                    swapped: false,
                    old_ptr: std::ptr::null_mut(),
                    prev_len: 0,
                    table: Box::new([]),
                    blocks: Vec::new(),
                    swap_frame,
                    prev_swap_frame,
                });
            });
            return Ok(GuestStaticTlsGuard {
                id,
                _not_send: std::marker::PhantomData,
            });
        };

        if !use_bridge
            && let Some((bad_idx, _)) = templates
                .iter()
                .find(|(idx, _)| *idx < GUEST_STATIC_TLS_BASE_INDEX)
        {
            return Err(HleError::BoundsViolation(format!(
                "guest static TLS index ({bad_idx}) is below GUEST_STATIC_TLS_BASE_INDEX ({GUEST_STATIC_TLS_BASE_INDEX})"
            )));
        }

        if use_bridge {
            let outer_len = GUARD_STACK.with(|stack| {
                stack
                    .borrow()
                    .iter()
                    .rev()
                    .find(|e| e.swapped)
                    .map_or(0, |e| e.table.len())
            });
            let table_len = max_guest_index
                .checked_add(1)
                .ok_or_else(|| {
                    HleError::BoundsViolation("guest static TLS table length overflow".into())
                })?
                .max(outer_len);
            if table_len > MAX_STATIC_TLS_SLOTS {
                return Err(HleError::BoundsViolation(format!(
                    "guest static TLS table length ({table_len}) exceeds maximum ({MAX_STATIC_TLS_SLOTS})"
                )));
            }
            let mut new_table = vec![std::ptr::null_mut::<u8>(); table_len].into_boxed_slice();
            if outer_len > 0 {
                GUARD_STACK.with(|stack| {
                    if let Some(outer) = stack.borrow().iter().rev().find(|e| e.swapped) {
                        new_table[..outer.table.len()].copy_from_slice(&outer.table);
                    }
                });
            }
            let mut blocks = Vec::with_capacity(templates.len());
            populate_missing_blocks(templates, &mut new_table, &mut blocks)?;

            let prev_swap_frame = crate::tls_bridge::win64::current_thread_swap_frame();
            // SAFETY: If `prev_swap_frame` is non-null, it holds the true `host_tls_ptr`;
            // otherwise `gs:[0x58]` is the untouched Windows `host_tls_ptr`.
            let host_tls_ptr = if !prev_swap_frame.is_null() {
                unsafe { (*prev_swap_frame).host_tls_ptr }
            } else {
                unsafe { read_gs_tls_pointer() }
            };
            let mut swap_frame = Box::new(crate::tls_bridge::win64::ThreadTlsSwapFrame::new(
                host_tls_ptr,
                new_table.as_mut_ptr(),
            ));
            let frame_ptr: *mut crate::tls_bridge::win64::ThreadTlsSwapFrame = &mut *swap_frame;
            crate::tls_bridge::win64::set_thread_swap_frame(frame_ptr);

            GUARD_STACK.with(|stack| {
                stack.borrow_mut().push(ActiveTlsTable {
                    id,
                    swapped: true,
                    old_ptr: std::ptr::null_mut(),
                    prev_len: 0,
                    table: new_table,
                    blocks,
                    swap_frame: Some(swap_frame),
                    prev_swap_frame,
                });
            });

            return Ok(GuestStaticTlsGuard {
                id,
                _not_send: std::marker::PhantomData,
            });
        }

        // SAFETY: Reads current thread's `gs:[0x58]` on Windows x86_64.
        let old_ptr = unsafe { read_gs_tls_pointer() };
        let prev_len = ACTIVE_GUEST_TLS_LEN.with(Cell::get);
        let copy_slots = if prev_len > 0 && !old_ptr.is_null() {
            prev_len
        } else {
            probe_host_tls_slot_count(old_ptr)
        };

        let table_len = max_guest_index
            .checked_add(1)
            .ok_or_else(|| {
                HleError::BoundsViolation("guest static TLS table length overflow".into())
            })?
            .max(copy_slots);
        if table_len > MAX_STATIC_TLS_SLOTS {
            return Err(HleError::BoundsViolation(format!(
                "guest static TLS table length ({table_len}) exceeds maximum ({MAX_STATIC_TLS_SLOTS})"
            )));
        }
        let mut new_table = vec![std::ptr::null_mut::<u8>(); table_len].into_boxed_slice();
        if copy_slots > 0 && !old_ptr.is_null() {
            // SAFETY: `copy_slots` is bounded by `ACTIVE_GUEST_TLS_LEN` (for an outer Rust
            // `ActiveTlsTable.table`) or by `probe_host_tls_slot_count` (derived from loaded
            // host modules' `IMAGE_DIRECTORY_ENTRY_TLS::AddressOfIndex` slots, clamped to the
            // `VirtualQuery` `MEM_COMMIT` region).
            unsafe { copy_host_tls_slots(old_ptr, &mut new_table, copy_slots) };
        }

        let mut blocks = Vec::with_capacity(templates.len());
        populate_missing_blocks(templates, &mut new_table, &mut blocks)?;

        let new_ptr = new_table.as_mut_ptr();
        GUARD_STACK.with(|stack| {
            stack.borrow_mut().push(ActiveTlsTable {
                id,
                swapped: true,
                old_ptr,
                prev_len,
                table: new_table,
                blocks,
                swap_frame: None,
                prev_swap_frame: std::ptr::null_mut(),
            });
        });
        // SAFETY: `new_ptr` points to the pushed `ActiveTlsTable.table` pinned in `GUARD_STACK`
        // until `drop_guard_by_id(id)` restores `old_ptr`.
        unsafe { write_gs_tls_pointer(new_ptr) };
        set_active_guest_tls_len(table_len);

        Ok(GuestStaticTlsGuard {
            id,
            _not_send: std::marker::PhantomData,
        })
    }

    pub fn refresh_active_guest_static_tls(
        templates: &[(u32, StaticTlsTemplate)],
    ) -> HleResult<bool> {
        let use_bridge = crate::tls_bridge::slot0_bridge_available();
        GUARD_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            let Some(stack_len) = stack.len().checked_sub(1) else {
                return Ok(false);
            };
            if templates.is_empty() {
                return Ok(true);
            }
            let Some(max_guest_index) = templates.iter().map(|(idx, _)| *idx as usize).max() else {
                return Ok(true);
            };
            if !use_bridge
                && let Some((bad_idx, _)) = templates
                    .iter()
                    .find(|(idx, _)| *idx < GUEST_STATIC_TLS_BASE_INDEX)
            {
                return Err(HleError::BoundsViolation(format!(
                    "guest static TLS index ({bad_idx}) is below GUEST_STATIC_TLS_BASE_INDEX ({GUEST_STATIC_TLS_BASE_INDEX})"
                )));
            }

            let needs_new_slot = {
                let active = &stack[stack_len];
                templates.iter().any(|(idx, _)| {
                    let slot = *idx as usize;
                    slot >= active.table.len() || active.table[slot].is_null()
                })
            };
            if !needs_new_slot {
                return Ok(true);
            }

            if use_bridge {
                let outer_len = if stack[stack_len].swapped {
                    stack[stack_len].table.len()
                } else {
                    stack[..stack_len]
                        .iter()
                        .rev()
                        .find(|e| e.swapped)
                        .map_or(0, |e| e.table.len())
                };
                let new_len = max_guest_index
                    .checked_add(1)
                    .ok_or_else(|| {
                        HleError::BoundsViolation("guest static TLS table length overflow".into())
                    })?
                    .max(outer_len);
                if new_len > MAX_STATIC_TLS_SLOTS {
                    return Err(HleError::BoundsViolation(format!(
                        "guest static TLS table length ({new_len}) exceeds maximum ({MAX_STATIC_TLS_SLOTS})"
                    )));
                }
                let mut new_table = vec![std::ptr::null_mut::<u8>(); new_len].into_boxed_slice();
                if stack[stack_len].swapped {
                    let len = stack[stack_len].table.len();
                    new_table[..len].copy_from_slice(&stack[stack_len].table);
                } else if outer_len > 0 {
                    if let Some(outer) = stack[..stack_len].iter().rev().find(|e| e.swapped) {
                        new_table[..outer.table.len()].copy_from_slice(&outer.table);
                    }
                }
                let active = &mut stack[stack_len];
                populate_missing_blocks(templates, &mut new_table, &mut active.blocks)?;
                let new_ptr = new_table.as_mut_ptr();
                if let Some(ref mut frame) = active.swap_frame {
                    frame.guest_tls_ptr = new_ptr;
                    active.swapped = true;
                } else {
                    let prev_swap_frame = crate::tls_bridge::win64::current_thread_swap_frame();
                    let host_tls_ptr = if !prev_swap_frame.is_null() {
                        // SAFETY: `prev_swap_frame` is valid on the calling thread.
                        unsafe { (*prev_swap_frame).host_tls_ptr }
                    } else {
                        // SAFETY: `gs:[0x58]` is the untouched host pointer.
                        unsafe { read_gs_tls_pointer() }
                    };
                    let mut frame = Box::new(crate::tls_bridge::win64::ThreadTlsSwapFrame::new(
                        host_tls_ptr,
                        new_ptr,
                    ));
                    let frame_ptr: *mut crate::tls_bridge::win64::ThreadTlsSwapFrame = &mut *frame;
                    crate::tls_bridge::win64::set_thread_swap_frame(frame_ptr);
                    active.prev_swap_frame = prev_swap_frame;
                    active.swap_frame = Some(frame);
                    active.swapped = true;
                }
                active.table = new_table;
                return Ok(true);
            }

            let active = &mut stack[stack_len];
            let (copy_slots, old_ptr_for_copy) = if active.swapped {
                (active.table.len(), std::ptr::null_mut())
            } else {
                // Upgrade an unswapped placeholder guard in-place by snapshotting host `gs:[0x58]`.
                // SAFETY: Reads current thread's `gs:[0x58]` on Windows x86_64.
                let cur_ptr = unsafe { read_gs_tls_pointer() };
                let prev_len = ACTIVE_GUEST_TLS_LEN.with(Cell::get);
                let slots = if prev_len > 0 && !cur_ptr.is_null() {
                    prev_len
                } else {
                    probe_host_tls_slot_count(cur_ptr)
                };
                active.old_ptr = cur_ptr;
                active.prev_len = prev_len;
                (slots, cur_ptr)
            };

            let new_len = max_guest_index
                .checked_add(1)
                .ok_or_else(|| {
                    HleError::BoundsViolation("guest static TLS table length overflow".into())
                })?
                .max(copy_slots);
            if new_len > MAX_STATIC_TLS_SLOTS {
                return Err(HleError::BoundsViolation(format!(
                    "guest static TLS table length ({new_len}) exceeds maximum ({MAX_STATIC_TLS_SLOTS})"
                )));
            }

            let mut new_table = vec![std::ptr::null_mut::<u8>(); new_len].into_boxed_slice();
            if active.swapped {
                new_table[..active.table.len()].copy_from_slice(&active.table);
            } else if copy_slots > 0 && !old_ptr_for_copy.is_null() {
                // SAFETY: `copy_slots` is bounded by `ACTIVE_GUEST_TLS_LEN` (for an outer Rust
                // `ActiveTlsTable.table`) or by `probe_host_tls_slot_count` (derived from loaded
                // host modules' `IMAGE_DIRECTORY_ENTRY_TLS::AddressOfIndex` slots, clamped to the
                // `VirtualQuery` `MEM_COMMIT` region).
                unsafe { copy_host_tls_slots(old_ptr_for_copy, &mut new_table, copy_slots) };
            }
            populate_missing_blocks(templates, &mut new_table, &mut active.blocks)?;

            let new_ptr = new_table.as_mut_ptr();
            // SAFETY: `new_ptr` points to `new_table` which replaces `active.table` before old
            // `active.table` is dropped.
            unsafe { write_gs_tls_pointer(new_ptr) };
            set_active_guest_tls_len(new_len);
            active.swapped = true;
            active.table = new_table;
            Ok(true)
        })
    }

    fn populate_missing_blocks(
        templates: &[(u32, StaticTlsTemplate)],
        table: &mut [*mut u8],
        blocks: &mut Vec<AlignedTlsBlock>,
    ) -> HleResult<()> {
        for (idx, tpl) in templates {
            let slot = *idx as usize;
            // Preserve an already-populated guest TLS block when nesting or refreshing guards.
            if !table[slot].is_null() {
                continue;
            }
            let raw_plus_zero = tpl
                .raw_data
                .len()
                .checked_add(tpl.size_of_zero_fill)
                .ok_or_else(|| {
                    HleError::BoundsViolation("guest static TLS block size overflow".into())
                })?;
            if raw_plus_zero > MAX_STATIC_TLS_BLOCK_SIZE {
                return Err(HleError::BoundsViolation(format!(
                    "guest static TLS block size ({raw_plus_zero:#x}) exceeds maximum ({MAX_STATIC_TLS_BLOCK_SIZE:#x})"
                )));
            }
            let total_size = raw_plus_zero.max(16);
            let align = tpl.alignment.max(16).next_power_of_two();
            let layout = Layout::from_size_align(total_size, align).map_err(|e| {
                HleError::BoundsViolation(format!("invalid guest static TLS layout: {e}"))
            })?;
            // SAFETY: `layout.size() >= 16` and `layout.align()` is a power of two.
            let block_ptr = unsafe { alloc_zeroed(layout) };
            if block_ptr.is_null() {
                return Err(HleError::BoundsViolation(format!(
                    "failed to allocate guest static TLS block ({total_size} bytes)"
                )));
            }
            if !tpl.raw_data.is_empty() {
                // SAFETY: `block_ptr` has `total_size >= tpl.raw_data.len()` writable bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tpl.raw_data.as_ptr(),
                        block_ptr,
                        tpl.raw_data.len(),
                    );
                }
            }
            table[slot] = block_ptr;
            blocks.push(AlignedTlsBlock {
                ptr: block_ptr,
                layout,
            });
        }
        Ok(())
    }
}
