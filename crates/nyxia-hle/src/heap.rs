//! Clean-room Win64 process heap HLE (`GetProcessHeap`, `HeapCreate`, `HeapAlloc`,
//! `HeapReAlloc`, `HeapFree`, `HeapSize`, `HeapDestroy`).

use std::alloc::{Layout, alloc, alloc_zeroed, dealloc, realloc};
use std::collections::HashMap;
use std::sync::Mutex;

/// Win32 `HEAP_ZERO_MEMORY` flag (`0x0000_0008`).
pub const HEAP_ZERO_MEMORY: u32 = 0x0000_0008;

/// Required alignment for all guest heap allocations (16-byte Win64 ABI alignment).
pub const HEAP_ALIGNMENT: usize = 16;

#[derive(Debug, Default)]
struct HeapInstance {
    /// Maps guest allocation pointer -> (requested_size, actual_layout_size).
    allocations: HashMap<usize, (usize, usize)>,
}

#[derive(Debug)]
struct HeapManagerState {
    next_heap_id: usize,
    process_heap: usize,
    heaps: HashMap<usize, HeapInstance>,
}

/// Thread-safe guest heap manager backing Win64 `Heap*` HLE exports.
///
/// Automatically frees all remaining allocations when dropped.
#[derive(Debug)]
pub struct HeapManager {
    state: Mutex<HeapManagerState>,
}

impl Default for HeapManager {
    fn default() -> Self {
        Self::new()
    }
}

impl HeapManager {
    /// Create a [`HeapManager`] with a default process heap.
    #[must_use]
    pub fn new() -> Self {
        let process_heap = 0x0010_0000usize;
        let mut heaps = HashMap::new();
        heaps.insert(process_heap, HeapInstance::default());
        Self {
            state: Mutex::new(HeapManagerState {
                next_heap_id: process_heap + 0x10,
                process_heap,
                heaps,
            }),
        }
    }

    /// Return the default process heap handle (`GetProcessHeap`).
    #[must_use]
    pub fn process_heap(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .process_heap
    }

    /// Create a new private heap handle (`HeapCreate`).
    #[must_use]
    pub fn create_heap(&self) -> usize {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let id = guard.next_heap_id;
        guard.next_heap_id = guard.next_heap_id.wrapping_add(0x10);
        if guard.next_heap_id == 0 {
            guard.next_heap_id = 0x0010_0010;
        }
        guard.heaps.insert(id, HeapInstance::default());
        id
    }

    /// Destroy a private heap (`HeapDestroy`). Refuses to destroy the process heap.
    pub fn destroy_heap(&self, heap: usize) -> bool {
        let removed = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if heap == guard.process_heap {
                return false;
            }
            guard.heaps.remove(&heap)
        };

        let Some(instance) = removed else {
            return false;
        };
        for (ptr, (_, actual_len)) in instance.allocations {
            if let Ok(layout) = Layout::from_size_align(actual_len, HEAP_ALIGNMENT) {
                // SAFETY: `ptr` was allocated with `layout` in `alloc` / `realloc`.
                unsafe { dealloc(ptr as *mut u8, layout) };
            }
        }
        true
    }

    /// Allocate `bytes` from `heap` (`HeapAlloc`), 16-byte aligned.
    pub fn alloc(&self, heap: usize, flags: u32, bytes: usize) -> usize {
        let actual_len = bytes.max(1);
        let Ok(layout) = Layout::from_size_align(actual_len, HEAP_ALIGNMENT) else {
            return 0;
        };

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(instance) = guard.heaps.get_mut(&heap) else {
            return 0;
        };

        // SAFETY: `layout` has non-zero size (`actual_len >= 1`) and power-of-two alignment `16`.
        let ptr = unsafe {
            if (flags & HEAP_ZERO_MEMORY) != 0 {
                alloc_zeroed(layout)
            } else {
                alloc(layout)
            }
        };
        if ptr.is_null() {
            return 0;
        }
        let addr = ptr as usize;
        instance.allocations.insert(addr, (bytes, actual_len));
        addr
    }

    /// Reallocate `ptr` in `heap` to `new_bytes` (`HeapReAlloc`).
    pub fn realloc(&self, heap: usize, flags: u32, ptr: usize, new_bytes: usize) -> usize {
        if ptr == 0 {
            return 0;
        }
        let new_actual = new_bytes.max(1);
        let Ok(new_layout) = Layout::from_size_align(new_actual, HEAP_ALIGNMENT) else {
            return 0;
        };

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(instance) = guard.heaps.get_mut(&heap) else {
            return 0;
        };
        let Some(&(old_requested, old_actual)) = instance.allocations.get(&ptr) else {
            return 0;
        };
        let Ok(old_layout) = Layout::from_size_align(old_actual, HEAP_ALIGNMENT) else {
            return 0;
        };

        // SAFETY: `ptr` was allocated with `old_layout`, and `new_layout.size() >= 1`.
        let new_ptr = unsafe { realloc(ptr as *mut u8, old_layout, new_layout.size()) };
        if new_ptr.is_null() {
            return 0;
        }

        if (flags & HEAP_ZERO_MEMORY) != 0 && new_bytes > old_requested {
            // SAFETY: `new_ptr` has `new_actual >= new_bytes` writable bytes.
            unsafe {
                std::ptr::write_bytes(new_ptr.add(old_requested), 0, new_bytes - old_requested);
            }
        }

        let new_addr = new_ptr as usize;
        if new_addr != ptr {
            instance.allocations.remove(&ptr);
        }
        instance
            .allocations
            .insert(new_addr, (new_bytes, new_actual));
        new_addr
    }

    /// Free `ptr` in `heap` (`HeapFree`). `ptr == 0` is a no-op returning `true`.
    pub fn free(&self, heap: usize, ptr: usize) -> bool {
        if ptr == 0 {
            return true;
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(instance) = guard.heaps.get_mut(&heap) else {
            return false;
        };
        let Some((_, actual_len)) = instance.allocations.remove(&ptr) else {
            return false;
        };
        if let Ok(layout) = Layout::from_size_align(actual_len, HEAP_ALIGNMENT) {
            // SAFETY: `ptr` was allocated with `layout` and just removed from `allocations`.
            unsafe { dealloc(ptr as *mut u8, layout) };
        }
        true
    }

    /// Query the requested byte size of `ptr` in `heap` (`HeapSize`).
    #[must_use]
    pub fn size(&self, heap: usize, ptr: usize) -> Option<usize> {
        if ptr == 0 {
            return None;
        }
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let instance = guard.heaps.get(&heap)?;
        instance.allocations.get(&ptr).map(|&(req, _)| req)
    }

    /// Total number of active allocations across all heaps.
    #[must_use]
    pub fn total_allocations(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .heaps
            .values()
            .map(|h| h.allocations.len())
            .sum()
    }
}

impl Drop for HeapManager {
    fn drop(&mut self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for (_, instance) in guard.heaps.drain() {
            for (ptr, (_, actual_len)) in instance.allocations {
                if let Ok(layout) = Layout::from_size_align(actual_len, HEAP_ALIGNMENT) {
                    // SAFETY: `ptr` was allocated with `layout` and not yet freed.
                    unsafe { dealloc(ptr as *mut u8, layout) };
                }
            }
        }
    }
}
