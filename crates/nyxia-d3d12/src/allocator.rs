//! `ID3D12CommandAllocator` COM object.

use crate::device_child::{DeviceChild, DeviceLink};
use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_INVALIDARG, E_NOTIMPL, GUID, HRESULT,
    IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE,
    IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::device::DeviceOrigin;
use crate::trace::d3d12_trace_enabled;
use crate::types::D3D12_COMMAND_LIST_TYPE;

/// First vtable slot index of the nyxia-owned Xbox command-allocator extension tail.
pub const XBOX_ALLOCATOR_EXT_BASE_SLOT: u32 = 9;

/// Number of Xbox extension slots on `ID3D12CommandAllocatorVtbl` (slots `9..=15`).
pub const XBOX_ALLOCATOR_EXT_SLOT_COUNT: usize = 7;

/// Win64 ABI signature shared by all `ID3D12CommandAllocator` Xbox extension slots (`9..=15`).
///
/// Only `this` (`rcx`) and up to three register arguments (`rdx`, `r8`, `r9`) are passed;
/// discovery stubs never dereference any pointer or print raw guest addresses.
pub type XboxCommandAllocatorExtFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT);

/// Process-wide registry of live `ID3D12CommandAllocator` COM object pointers.
///
/// Stores only integer addresses; pointers are never dereferenced while the lock is held.
static ACTIVE_ALLOCATORS: OnceLock<RwLock<HashSet<usize>>> = OnceLock::new();

fn active_allocators() -> &'static RwLock<HashSet<usize>> {
    ACTIVE_ALLOCATORS.get_or_init(|| RwLock::new(HashSet::new()))
}

fn register_allocator(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_allocators()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key);
}

fn unregister_allocator(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_allocators()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
}

fn is_active_allocator(this: *const c_void) -> bool {
    let key = this as usize;
    if key == 0 {
        return false;
    }
    active_allocators()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
}

fn classify_this(this: *const c_void) -> &'static str {
    if this.is_null() {
        "null"
    } else if is_active_allocator(this) {
        "live"
    } else {
        "unregistered"
    }
}

fn classify_arg(arg: usize) -> &'static str {
    if arg == 0 { "null" } else { "present" }
}

/// `ID3D12CommandAllocator` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12CommandAllocatorVtbl {
    /// `IUnknown` base (slots `0..=2`).
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData` (slot `3`).
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData` (slot `4`).
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface` (slot `5`).
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName` (slot `6`).
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice` (slot `7`).
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12CommandAllocator::Reset` (slot `8`).
    pub reset: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> HRESULT),
    /// Nyxia-owned Xbox extension tail (slots `9..=15`, byte offset `0x48`).
    pub xbox_ext: [XboxCommandAllocatorExtFn; XBOX_ALLOCATOR_EXT_SLOT_COUNT],
}

/// Inner state of `ID3D12CommandAllocator`.
pub struct CommandAllocatorState {
    /// Memory ledger count.
    _live: crate::mem_ledger::LiveObject,
    /// Command list type this allocator serves.
    pub ty: D3D12_COMMAND_LIST_TYPE,
    /// Creation origin of the parent device.
    pub device_origin: DeviceOrigin,
    /// Registered COM object pointer cleared from `ACTIVE_ALLOCATORS` on drop.
    com_this: AtomicUsize,
    /// Opaque `(callback, context)` pair registered via Xbox-origin slot 9.
    allocation_callback: Mutex<Option<(usize, usize)>>,
    /// The device that made the object, for `GetDevice`.
    pub(crate) device: DeviceLink,
}

impl DeviceChild for CommandAllocatorState {
    fn device_link(&self) -> &DeviceLink {
        &self.device
    }
}

impl CommandAllocatorState {
    /// Return the currently registered Xbox-origin slot-9 `(callback, context)` pair, if any.
    #[must_use]
    pub fn allocation_callback(&self) -> Option<(usize, usize)> {
        *self
            .allocation_callback
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }
}

impl Drop for CommandAllocatorState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            unregister_allocator(this as *mut c_void);
        }
    }
}

impl ComImpl for CommandAllocatorState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12COMMAND_ALLOCATOR,
    ];
}

/// `ID3D12CommandAllocator` COM object type.
pub type ID3D12CommandAllocator = ComObject<ID3D12CommandAllocatorVtbl, CommandAllocatorState>;

static ALLOCATOR_VTBL: ID3D12CommandAllocatorVtbl = ID3D12CommandAllocatorVtbl {
    unknown: unknown_vtbl::<ID3D12CommandAllocatorVtbl, CommandAllocatorState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: ID3D12CommandAllocator::get_device,
    reset: allocator_reset,
    xbox_ext: [win_allocator_ext_notimpl; XBOX_ALLOCATOR_EXT_SLOT_COUNT],
};

static ALLOCATOR_VTBL_XBOX: ID3D12CommandAllocatorVtbl = ID3D12CommandAllocatorVtbl {
    unknown: unknown_vtbl::<ID3D12CommandAllocatorVtbl, CommandAllocatorState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: ID3D12CommandAllocator::get_device,
    reset: allocator_reset,
    xbox_ext: [
        xbox_allocator_set_allocation_callbacks,
        xbox_allocator_ext_slot_10,
        xbox_allocator_ext_slot_11,
        xbox_allocator_ext_slot_12,
        xbox_allocator_ext_slot_13,
        xbox_allocator_ext_slot_14,
        xbox_allocator_ext_slot_15,
    ],
};

/// Create an `ID3D12CommandAllocator` COM object with the specified parent device origin.
pub fn new_command_allocator_for_origin(
    ty: D3D12_COMMAND_LIST_TYPE,
    origin: DeviceOrigin,
) -> ComPtr<ID3D12CommandAllocator> {
    let vtbl = match origin {
        DeviceOrigin::Windows => &ALLOCATOR_VTBL,
        DeviceOrigin::Xbox => &ALLOCATOR_VTBL_XBOX,
    };
    let ptr = ComObject::new(
        vtbl,
        CommandAllocatorState {
            _live: crate::mem_ledger::LiveObject::command_allocator(),
            ty,
            device_origin: origin,
            com_this: AtomicUsize::new(0),
            allocation_callback: Mutex::new(None),
            device: Default::default(),
        },
    );
    let this = ptr.as_void_ptr();
    ptr.state.com_this.store(this as usize, Ordering::Release);
    register_allocator(this);
    ptr
}

/// Create a Windows-origin `ID3D12CommandAllocator` COM object.
pub fn new_command_allocator(ty: D3D12_COMMAND_LIST_TYPE) -> ComPtr<ID3D12CommandAllocator> {
    new_command_allocator_for_origin(ty, DeviceOrigin::Windows)
}

nyxia_guest_fn! {
unsafe extern "win64" fn allocator_reset(this: *mut c_void) -> HRESULT {
    // SAFETY: Caller passes a valid `ID3D12CommandAllocator`.
    let Some(_obj) = (unsafe { ID3D12CommandAllocator::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win_allocator_ext_notimpl(
    _this: *mut c_void,
    _a1: usize,
    _a2: usize,
    _a3: usize,
) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xbox_allocator_set_allocation_callbacks(
    this: *mut c_void,
    callback: usize,
    context: usize,
    _a3: usize,
) -> HRESULT {
    if !is_active_allocator(this) {
        if d3d12_trace_enabled() {
            static EMITTED: AtomicU32 = AtomicU32::new(0);
            if EMITTED.fetch_add(1, Ordering::Relaxed) < 64 {
                eprintln!(
                    "[nyxia-d3d12] ID3D12CommandAllocator.ext_slot[9] (this={}, callback={}, context={}) -> hr=0x80070057 (E_INVALIDARG)",
                    classify_this(this),
                    classify_arg(callback),
                    classify_arg(context),
                );
            }
        }
        return E_INVALIDARG;
    }
    // SAFETY: `this` is registered in `ACTIVE_ALLOCATORS`, so it refers to a live object.
    let Some(obj) = (unsafe { ID3D12CommandAllocator::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if obj.state.device_origin != DeviceOrigin::Xbox {
        if d3d12_trace_enabled() {
            static EMITTED: AtomicU32 = AtomicU32::new(0);
            if EMITTED.fetch_add(1, Ordering::Relaxed) < 64 {
                eprintln!(
                    "[nyxia-d3d12] ID3D12CommandAllocator.ext_slot[9] (this=live, origin=windows, callback={}, context={}) -> hr=0x80004001 (E_NOTIMPL)",
                    classify_arg(callback),
                    classify_arg(context),
                );
            }
        }
        return E_NOTIMPL;
    }
    let next = if callback == 0 {
        None
    } else {
        Some((callback, context))
    };
    {
        let mut guard = obj
            .state
            .allocation_callback
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = next;
    }
    if d3d12_trace_enabled() {
        static EMITTED: AtomicU32 = AtomicU32::new(0);
        if EMITTED.fetch_add(1, Ordering::Relaxed) < 64 {
            eprintln!(
                "[nyxia-d3d12] ID3D12CommandAllocator.ext_slot[9] (this=live, callback={}, context={}) -> hr=0x00000000 (S_OK)",
                classify_arg(callback),
                classify_arg(context),
            );
        }
    }
    S_OK
}
}

macro_rules! xbox_allocator_discovery_stub {
    ($name:ident, $slot:expr) => {
        nyxia_guest_fn! {
        /// Traced `E_NOTIMPL` discovery stub that never dereferences pointers or logs raw addresses.
        unsafe extern "win64" fn $name(
            this: *mut c_void,
            a1: usize,
            a2: usize,
            a3: usize,
        ) -> HRESULT {
            if d3d12_trace_enabled() {
                static EMITTED: AtomicU32 = AtomicU32::new(0);
                if EMITTED.fetch_add(1, Ordering::Relaxed) < 1 {
                    eprintln!(
                        "[nyxia-d3d12] ID3D12CommandAllocator.ext_slot[{}] (this={}, a1={}, a2={}, a3={}) -> hr=0x80004001 (E_NOTIMPL)",
                        $slot,
                        classify_this(this),
                        classify_arg(a1),
                        classify_arg(a2),
                        classify_arg(a3),
                    );
                }
            }
            E_NOTIMPL
        }
        }
    };
}

xbox_allocator_discovery_stub!(xbox_allocator_ext_slot_10, 10);
xbox_allocator_discovery_stub!(xbox_allocator_ext_slot_11, 11);
xbox_allocator_discovery_stub!(xbox_allocator_ext_slot_12, 12);
xbox_allocator_discovery_stub!(xbox_allocator_ext_slot_13, 13);
xbox_allocator_discovery_stub!(xbox_allocator_ext_slot_14, 14);
xbox_allocator_discovery_stub!(xbox_allocator_ext_slot_15, 15);

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}
}
