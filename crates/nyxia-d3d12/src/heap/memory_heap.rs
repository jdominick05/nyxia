//! `ID3D12Heap` COM object, active-heap registry, and vtable.

use crate::device_child::{DeviceChild, DeviceLink};
use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use gantry_host_api::resource::MemoryClass;
use gantry_host_api::{HeapId, HostGpu};

use crate::com::{
    ComImpl, ComObject, ComPtr, GUID, HRESULT, IID_ID3D12DEVICE_CHILD, IID_ID3D12HEAP,
    IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IUnknownVtbl, unknown_vtbl,
};
use crate::types::D3D12_HEAP_DESC;

use super::descriptor_heap::{
    stub_get_private_data, stub_set_name, stub_set_private_data, stub_set_private_data_interface,
};

/// Process-wide registry of live `ID3D12Heap` COM object pointers.
///
/// Stores only integer addresses; pointers are never dereferenced while the lock is held.
static ACTIVE_MEMORY_HEAPS: OnceLock<RwLock<HashSet<usize>>> = OnceLock::new();

fn active_memory_heaps() -> &'static RwLock<HashSet<usize>> {
    ACTIVE_MEMORY_HEAPS.get_or_init(|| RwLock::new(HashSet::new()))
}

fn register_memory_heap(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_memory_heaps()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key);
}

fn unregister_memory_heap(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_memory_heaps()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
}

/// Return `true` if `this` currently refers to a live registered `ID3D12Heap`.
#[must_use]
pub fn is_active_memory_heap(this: *const c_void) -> bool {
    let key = this as usize;
    if key == 0 {
        return false;
    }
    active_memory_heaps()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
}

/// `ID3D12Heap` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12HeapVtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData`.
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData`.
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface`.
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName`.
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice`.
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12Heap::GetDesc` (dual-convention sret).
    ///
    /// Accepts both `(this, result)` (MSVC member order) and `(result, this)` (guest sret-first
    /// order) on live heaps, resolving roles by live-heap registry membership.
    pub get_desc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void) -> *mut D3D12_HEAP_DESC
    ),
}

/// Inner state of `ID3D12Heap`.
pub struct MemoryHeapState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Gantry heap ID.
    pub heap_id: HeapId,
    /// D3D12 heap description.
    pub desc: D3D12_HEAP_DESC,
    /// Resolved Gantry memory class.
    pub memory_class: MemoryClass,
    /// Registered COM object pointer cleared from `ACTIVE_MEMORY_HEAPS` on drop.
    com_this: AtomicUsize,
    /// The device that made the object, for `GetDevice`.
    pub(crate) device: DeviceLink,
}

impl DeviceChild for MemoryHeapState {
    fn device_link(&self) -> &DeviceLink {
        &self.device
    }
}

impl Drop for MemoryHeapState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            unregister_memory_heap(this as *mut c_void);
        }
        self.host.destroy_heap(self.heap_id);
    }
}

impl ComImpl for MemoryHeapState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12HEAP,
    ];
}

/// `ID3D12Heap` COM object type.
pub type ID3D12Heap = ComObject<ID3D12HeapVtbl, MemoryHeapState>;

static MEMORY_HEAP_VTBL: ID3D12HeapVtbl = ID3D12HeapVtbl {
    unknown: unknown_vtbl::<ID3D12HeapVtbl, MemoryHeapState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: ID3D12Heap::get_device,
    get_desc: memory_heap_get_desc,
};

/// Construct a new `ID3D12Heap` COM object.
pub fn new_memory_heap(
    host: Arc<dyn HostGpu>,
    heap_id: HeapId,
    desc: D3D12_HEAP_DESC,
    memory_class: MemoryClass,
) -> ComPtr<ID3D12Heap> {
    let ptr = ComObject::new(
        &MEMORY_HEAP_VTBL,
        MemoryHeapState {
            host,
            heap_id,
            desc,
            memory_class,
            com_this: AtomicUsize::new(0),
            device: Default::default(),
        },
    );
    let this = ptr.as_void_ptr();
    ptr.state.com_this.store(this as usize, Ordering::Release);
    register_memory_heap(this);
    ptr
}

#[derive(Clone, Copy, Debug)]
struct ResolvedMemoryHeapSret {
    this: *mut c_void,
    result: *mut c_void,
    this_is_heap: bool,
    result_refused_heap: bool,
}

fn resolve_memory_heap_sret(arg1: *mut c_void, arg2: *mut c_void) -> ResolvedMemoryHeapSret {
    let a1 = arg1 as usize;
    let a2 = arg2 as usize;
    let (a1_is_heap, a2_is_heap) = {
        let guard = active_memory_heaps()
            .read()
            .unwrap_or_else(|p| p.into_inner());
        (
            a1 != 0 && guard.contains(&a1),
            a2 != 0 && guard.contains(&a2),
        )
    };
    if a1_is_heap {
        if a2_is_heap {
            ResolvedMemoryHeapSret {
                this: arg1,
                result: std::ptr::null_mut(),
                this_is_heap: true,
                result_refused_heap: true,
            }
        } else {
            ResolvedMemoryHeapSret {
                this: arg1,
                result: arg2,
                this_is_heap: true,
                result_refused_heap: false,
            }
        }
    } else if a2_is_heap {
        ResolvedMemoryHeapSret {
            this: arg2,
            result: arg1,
            this_is_heap: true,
            result_refused_heap: false,
        }
    } else {
        ResolvedMemoryHeapSret {
            this: arg2,
            result: arg1,
            this_is_heap: false,
            result_refused_heap: false,
        }
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn memory_heap_get_desc(
    arg1: *mut c_void,
    arg2: *mut c_void,
) -> *mut D3D12_HEAP_DESC {
    let call = resolve_memory_heap_sret(arg1, arg2);
    if !call.this_is_heap
        || call.result_refused_heap
        || call.result.is_null()
        || (call.result as usize) % align_of::<D3D12_HEAP_DESC>() != 0
    {
        return std::ptr::null_mut();
    }
    // SAFETY: `this_is_heap` was confirmed by live-heap registry membership above.
    let Some(obj) = (unsafe { ID3D12Heap::from_raw(call.this) }) else {
        return std::ptr::null_mut();
    };
    let result = call.result.cast::<D3D12_HEAP_DESC>();
    // SAFETY: `result` is a non-null, aligned out pointer that is not a registered live heap
    // pointer; the caller provides writable storage for one descriptor.
    unsafe { std::ptr::write(result, obj.state.desc) };
    result
}
}
