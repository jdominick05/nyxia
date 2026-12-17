//! Clean-room PE static TLS callback dispatch and dynamic TLS slots (`TlsAlloc`/`TlsFree`/`TlsGetValue`/`TlsSetValue`).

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
    let count = callbacks.len();
    for cb_addr in callbacks {
        // SAFETY: `cb_addr` is a validated in-image Win64 TLS callback pointer.
        let func: unsafe extern "win64" fn(usize, u32, usize) =
            unsafe { std::mem::transmute(cb_addr) };
        unsafe { func(base, reason, 0) };
    }
    Ok(count)
}
