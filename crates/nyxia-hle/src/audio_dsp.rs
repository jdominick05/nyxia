//! Clean-room Xbox hardware audio / DSP HLE (`acphal.dll`, `xapu.dll`, `chad.dll`).
//!
//! Implemented strictly from public Xbox GDK audio/APU documentation.
//! `acphal` provides a clean-room APU heap manager (`ApuCreateHeap`,
//! `ApuAlloc`, `ApuFree`, `ApuIsVirtualAddressValid`, `ApuMapVirtualAddress`,
//! `ApuMapApuAddress`), shape context allocation
//! (`AcpHalAllocateShapeContexts`, `AcpHalReleaseShapeContexts`), and the
//! non-`IUnknown` `IAcpHal` C++ interface (`AcpHalCreate`, wrapped with the
//! Slot-0 TLS bridge). The five publicly documented `IAcpHal` methods occupy
//! slots 0–4 (`Connect`, `Disconnect`, `SubmitCommand`, `PopMessage`,
//! `GetNumMessages`), with an assumed clean-room teardown slot at slot 5.
//! `xapu` provides a clean-room opaque session lifecycle (`XApuConnect`,
//! `XApuDisconnect`, `XApuEnqueueCommand`, `XApuGetResultCount`,
//! `XApuDequeueResult`).
//! `chad` provides a clean-room headless silent-DSP session lifecycle
//! (`XDspConnectWithMaximumStreamLimit`, `XDspDisconnect`, `XDspActivate`,
//! `XDspDeactivate`, `XDspSubmitCommand`).
//!
//! `IAcpHal` models the Audio Coprocessor as a **headless silent DSP sink**:
//! `SubmitCommand` validates `this`, connection state, and non-zero command
//! queue capacity, records command metadata into a bounded software ring log
//! capped at `command_queue_capacity.min(256)`, retires each command
//! immediately so long-running titles never stall waiting for hardware DMA,
//! and returns `S_OK`. `GetNumMessages` and `PopMessage` expose a bounded
//! software message queue that remains empty in silent-sink mode (leaving
//! caller output buffers untouched). `xapu.dll` similarly tracks live opaque
//! session handles in silent-sink mode (`XApuGetResultCount` returns `0` and
//! `XApuDequeueResult` leaves caller buffers untouched and returns `E_PENDING`,
//! `0x8000_000A`). `chad.dll` tracks live opaque session handles and accepts
//! activation, deactivation, and command submission without touching caller
//! buffer payloads or hardware state. Unmodeled hardware execution
//! (`XApuEnqueueCommand`) returns honest `E_NOTIMPL` (`0x8000_4001`).

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use crate::dstorage::E_NOTIMPL;
use crate::exports::ExportRegistry;
use crate::gdk::{E_FAIL, E_INVALIDARG, E_PENDING, E_POINTER, S_OK};
use crate::kernel::KernelContext;
use crate::trace::HleTraceCategory;

const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;
const APU_BASE_ADDR: u32 = 0x4000_0000;

/// Returned by `AcpHalAllocateShapeContexts` when any slot already references a
/// live allocation in the registry (`ACP_E_ALREADY_ALLOCATED`).
pub const ACP_E_ALREADY_ALLOCATED: i32 = 0x8AC8_0007u32 as i32;

/// Number of ACP shape context slots in [`AcpHalShapeContexts`].
pub const SHAPE_CONTEXT_TYPE_COUNT: usize = 6;
/// Conservative clean-room upper bound per shape slot (not a hardware constant).
pub const MAX_SHAPE_CONTEXT_COUNT: u32 = 65_536;
/// Conservative clean-room upper bound for `IAcpHal::Connect` queue lengths.
pub const MAX_ACP_HAL_QUEUE_LENGTH: u32 = 65_536;
/// Maximum number of recent commands retained in the per-instance
/// `IAcpHal::SubmitCommand` software ring buffer.
pub const MAX_ACP_HAL_RECENT_COMMANDS: usize = 256;
/// Byte size of one queued message slot in the clean-room `IAcpHal` message queue.
pub const ACP_HAL_MESSAGE_BYTES: usize = 64;
/// Maximum number of `IAcpHal::SubmitCommand` calls traced per process.
const ACP_HAL_SUBMIT_TRACE_LIMIT: u32 = 64;

static ACP_HAL_SUBMIT_TRACE_COUNT: AtomicU32 = AtomicU32::new(0);
/// Conservative clean-room byte stride allocated per ACP shape context entry.
/// Per-shape context sizes vary across DMA/SRC/EQComp/FiltVol/XMA/PCM shapes,
/// so this fixed stride is chosen to safely cover common public context sizes
/// rather than represent an exact hardware constant.
pub const SHAPE_CONTEXT_STRIDE_BYTES: usize = 256;
/// Alignment in bytes for each ACP shape context array and synthetic `APU_ADDRESS`.
pub const SHAPE_CONTEXT_ALIGN_BYTES: usize = 64;
/// Maximum allowed `base_data_length` accepted by `XApuConnect`.
pub const MAX_XAPU_BASE_DATA_BYTES: u32 = 64 * 1024 * 1024;
/// Maximum allowed `base_buffer_length` accepted by `XDspConnectWithMaximumStreamLimit`.
pub const MAX_XDSP_BASE_BUFFER_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of `XApuEnqueueCommand` calls traced per process.
const XAPU_ENQUEUE_TRACE_LIMIT: u32 = 64;
/// Maximum number of `XDspActivate` calls traced per process.
const XDSP_ACTIVATE_TRACE_LIMIT: u32 = 64;
/// Maximum number of `XDspSubmitCommand` calls traced per process.
const XDSP_SUBMIT_TRACE_LIMIT: u32 = 64;

static XAPU_ENQUEUE_TRACE_COUNT: AtomicU32 = AtomicU32::new(0);
static XDSP_ACTIVATE_TRACE_COUNT: AtomicU32 = AtomicU32::new(0);
static XDSP_SUBMIT_TRACE_COUNT: AtomicU32 = AtomicU32::new(0);
/// Option bit corresponding to the documented `EnableResultReadyEvent` enum
/// member in `xapu.h` (the numeric bit position `0x8` is clean-room assumed).
pub const XAPU_CONNECT_OPTION_ENABLE_RESULT_READY_EVENT: u32 = 0x8;

/// Public Xbox GDK `SHAPE_CONTEXTS` layout (`acphal.h`, 18 fields / `0x60` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AcpHalShapeContexts {
    /// Requested context counts for each of the 6 shape types:
    /// DMA, SRC, EQComp, FiltVol, XMA, PCM (`+0x00..+0x18`).
    pub counts: [u32; SHAPE_CONTEXT_TYPE_COUNT],
    /// Output CPU pointers to 64-byte-aligned zeroed context arrays (`+0x18..+0x48`).
    pub contexts: [*mut c_void; SHAPE_CONTEXT_TYPE_COUNT],
    /// Output `APU_ADDRESS` values corresponding to each allocated slot (`+0x48..+0x60`).
    pub apu_contexts: [u32; SHAPE_CONTEXT_TYPE_COUNT],
}

/// Public Xbox GDK `XApuConnectInputParameters` layout (`xapu.h`, 24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XApuConnectInputParameters {
    /// Target XAPU process type (`+0x00`).
    pub process_type: u32,
    /// Maximum number of concurrent streams (`+0x04`).
    pub max_stream_count: u32,
    /// Maximum queued commands per stream (`+0x08`).
    pub max_queued_commands_per_stream: u32,
    /// Requested shared base data buffer length in bytes (`+0x0C`).
    pub base_data_length: u32,
    /// Maximum frame count per output buffer (`+0x10`).
    pub max_frame_count_per_output: u32,
    /// Connection option flags (`+0x14`); see
    /// [`XAPU_CONNECT_OPTION_ENABLE_RESULT_READY_EVENT`].
    pub options: u32,
}

/// Public Xbox GDK `XApuConnectOutputParameters` layout (`xapu.h`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XApuConnectOutputParameters {
    /// Allocated zeroed base data buffer when `base_data_length > 0` (`+0x00`).
    pub base_data: *mut c_void,
    /// Optional guest event `HANDLE` populated when `EnableResultReadyEvent` is set (`+0x08`).
    pub result_ready_event: usize,
}

struct XApuSessionState {
    _options: u32,
    base_data: Option<(usize, Layout)>,
    result_ready_event: Option<(Arc<KernelContext>, u64)>,
}

struct XApuSessionRegistry {
    next_id: usize,
    sessions: HashMap<usize, XApuSessionState>,
}

impl XApuSessionRegistry {
    fn new() -> Self {
        Self {
            next_id: 0x1000_0001,
            sessions: HashMap::new(),
        }
    }

    fn insert(&mut self, state: XApuSessionState) -> usize {
        let mut id = self.next_id;
        while id == 0 || self.sessions.contains_key(&id) {
            id = id.wrapping_add(1);
        }
        self.next_id = id.wrapping_add(1);
        self.sessions.insert(id, state);
        id
    }
}

static SHAPE_CONTEXT_ALLOCS: LazyLock<Mutex<HashMap<usize, Layout>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static XAPU_SESSIONS: LazyLock<Mutex<XApuSessionRegistry>> =
    LazyLock::new(|| Mutex::new(XApuSessionRegistry::new()));

struct XDspSessionState {
    max_stream_limit: u32,
    flags: u32,
    active_count: u32,
    submitted_commands: u64,
}

struct XDspSessionRegistry {
    next_id: usize,
    sessions: HashMap<usize, XDspSessionState>,
}

impl XDspSessionRegistry {
    fn new() -> Self {
        Self {
            next_id: 0x2000_0001,
            sessions: HashMap::new(),
        }
    }

    fn insert(&mut self, state: XDspSessionState) -> usize {
        let mut id = self.next_id;
        while id == 0 || self.sessions.contains_key(&id) {
            id = id.wrapping_add(1);
        }
        self.next_id = id.wrapping_add(1);
        self.sessions.insert(id, state);
        id
    }
}

static XDSP_SESSIONS: LazyLock<Mutex<XDspSessionRegistry>> =
    LazyLock::new(|| Mutex::new(XDspSessionRegistry::new()));

fn should_trace_limited(counter: &AtomicU32, limit: u32) -> bool {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        if cur >= limit {
            return false;
        }
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(next) => cur = next,
        }
    }
}

struct ApuAllocation {
    ptr: usize,
    size: usize,
    layout: Layout,
    apu_addr: u32,
}

struct ApuHeapState {
    initialized: bool,
    cached_size: u32,
    non_cached_size: u32,
    next_apu_offset: u32,
    allocations: HashMap<usize, ApuAllocation>,
}

impl ApuHeapState {
    fn new() -> Self {
        Self {
            initialized: false,
            cached_size: 0,
            non_cached_size: 0,
            next_apu_offset: 0,
            allocations: HashMap::new(),
        }
    }
}

static APU_HEAP: LazyLock<Mutex<ApuHeapState>> = LazyLock::new(|| Mutex::new(ApuHeapState::new()));

// ============================================================================
// acphal.dll — APU Heap Manager & ACP HAL
// ============================================================================

nyxia_guest_fn! {
/// `ApuCreateHeap(cachedSizeInBytes, nonCachedSizeInBytes)`.
pub unsafe extern "win64" fn win64_apu_create_heap(
    cached_size_in_bytes: u32,
    non_cached_size_in_bytes: u32,
) -> i32 {
    if cached_size_in_bytes == 0 && non_cached_size_in_bytes == 0 {
        return E_INVALIDARG;
    }
    let mut heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    heap.initialized = true;
    heap.cached_size = heap.cached_size.saturating_add(cached_size_in_bytes);
    heap.non_cached_size = heap
        .non_cached_size
        .saturating_add(non_cached_size_in_bytes);
    S_OK
}
}

nyxia_guest_fn! {
/// `ApuAlloc(ppVirtualAddress, pHeapAddress, sizeInBytes, alignmentInBytes, flags)`.
pub unsafe extern "win64" fn win64_apu_alloc(
    pp_virtual_address: *mut *mut c_void,
    p_heap_address: *mut u32,
    size_in_bytes: u32,
    alignment_in_bytes: u32,
    _flags: u32,
) -> i32 {
    if pp_virtual_address.is_null() {
        return E_POINTER;
    }
    // SAFETY: Non-null output pointer checked above.
    unsafe { *pp_virtual_address = ptr::null_mut() };
    if !p_heap_address.is_null() {
        unsafe { *p_heap_address = 0 };
    }
    if size_in_bytes == 0 {
        return E_INVALIDARG;
    }
    let align = if alignment_in_bytes == 0 {
        16usize
    } else if !alignment_in_bytes.is_power_of_two() {
        return E_INVALIDARG;
    } else {
        alignment_in_bytes as usize
    };
    let size = size_in_bytes as usize;
    let Ok(layout) = Layout::from_size_align(size, align) else {
        return E_INVALIDARG;
    };

    // SAFETY: `size > 0` and `layout` is valid.
    let raw = unsafe { alloc_zeroed(layout) };
    if raw.is_null() {
        return E_OUTOFMEMORY;
    }
    let ptr_addr = raw as usize;

    let mut heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    let apu_align = (align as u32).max(16);
    let aligned_off = (heap.next_apu_offset.saturating_add(apu_align - 1)) & !(apu_align - 1);
    let apu_addr = APU_BASE_ADDR.saturating_add(aligned_off);
    heap.next_apu_offset = aligned_off.saturating_add(size_in_bytes);
    heap.allocations.insert(
        ptr_addr,
        ApuAllocation {
            ptr: ptr_addr,
            size,
            layout,
            apu_addr,
        },
    );

    unsafe { *pp_virtual_address = raw as *mut c_void };
    if !p_heap_address.is_null() {
        unsafe { *p_heap_address = apu_addr };
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `ApuFree(pVirtualAddress)`.
pub unsafe extern "win64" fn win64_apu_free(p_virtual_address: *mut c_void) -> i32 {
    if p_virtual_address.is_null() {
        return S_OK;
    }
    let key = p_virtual_address as usize;
    let alloc = {
        let mut heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
        heap.allocations.remove(&key)
    };
    let Some(alloc) = alloc else {
        return E_INVALIDARG;
    };
    // SAFETY: `alloc.ptr` was allocated with `alloc_zeroed(alloc.layout)`.
    unsafe { dealloc(alloc.ptr as *mut u8, alloc.layout) };
    S_OK
}
}

nyxia_guest_fn! {
/// `ApuIsVirtualAddressValid(pVirtualAddress, sizeInBytes)` — returns `BOOL` (`1` or `0`).
pub unsafe extern "win64" fn win64_apu_is_virtual_address_valid(
    p_virtual_address: *const c_void,
    size_in_bytes: u32,
) -> i32 {
    if p_virtual_address.is_null() || size_in_bytes == 0 {
        return 0;
    }
    let addr = p_virtual_address as usize;
    let Some(end) = addr.checked_add(size_in_bytes as usize) else {
        return 0;
    };
    let heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    let valid = heap
        .allocations
        .values()
        .any(|a| addr >= a.ptr && end <= a.ptr.saturating_add(a.size));
    i32::from(valid)
}
}

nyxia_guest_fn! {
/// `ApuMapVirtualAddress(pVirtualAddress)` — returns 32-bit APU address or `0`.
pub unsafe extern "win64" fn win64_apu_map_virtual_address(
    p_virtual_address: *const c_void,
) -> u32 {
    if p_virtual_address.is_null() {
        return 0;
    }
    let addr = p_virtual_address as usize;
    let heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    for a in heap.allocations.values() {
        if addr >= a.ptr && addr < a.ptr.saturating_add(a.size) {
            return a.apu_addr.saturating_add((addr - a.ptr) as u32);
        }
    }
    0
}
}

nyxia_guest_fn! {
/// `ApuMapApuAddress(apuAddress)` — returns virtual address or null.
pub unsafe extern "win64" fn win64_apu_map_apu_address(apu_address: u32) -> *mut c_void {
    if apu_address == 0 {
        return ptr::null_mut();
    }
    let heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    for a in heap.allocations.values() {
        let end = a.apu_addr.saturating_add(a.size as u32);
        if apu_address >= a.apu_addr && apu_address < end {
            let offset = (apu_address - a.apu_addr) as usize;
            return (a.ptr + offset) as *mut c_void;
        }
    }
    ptr::null_mut()
}
}

/// Clean-room vtable for the non-`IUnknown` `IAcpHal` C++ interface (`acphal.h`).
///
/// The public `IAcpHal` documentation lists five methods in slots 0–4 with no
/// `IUnknown` prefix:
/// - Slot 0 (`+0x00`): `Connect(UINT32 numCommands, UINT32 numMessages) -> HRESULT`
/// - Slot 1 (`+0x08`): `Disconnect() -> HRESULT`
/// - Slot 2 (`+0x10`): `SubmitCommand(ACP_COMMAND_TYPE, UINT64, UINT32, const void*, APU_ADDRESS) -> HRESULT`
/// - Slot 3 (`+0x18`): `PopMessage(ACP_MESSAGE*) -> bool`
/// - Slot 4 (`+0x20`): `GetNumMessages() -> UINT32`
///
/// Slot 5 (`+0x28`) is an assumed clean-room teardown slot for releasing the
/// heap-allocated instance (not part of the public 5-method listing).
#[repr(C)]
pub struct IAcpHalVtbl {
    /// Slot 0 (`+0x00`): `Connect(numCommands, numMessages) -> HRESULT`.
    pub connect: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            command_queue_length: u32,
            message_queue_length: u32,
        ) -> i32
    ),
    /// Slot 1 (`+0x08`): `Disconnect() -> HRESULT`.
    pub disconnect: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Slot 2 (`+0x10`): `SubmitCommand(commandType, commandId, audioFrame, pCommandData, notification) -> HRESULT`.
    ///
    /// In headless silent-DSP sink mode, validates connection state and queue
    /// capacity, records metadata in the bounded software ring log, retires the
    /// command immediately, and returns `S_OK`.
    pub submit_command: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            command_type: u32,
            command_id: u64,
            audio_frame: u32,
            command_data: *const c_void,
            notification: u32,
        ) -> i32
    ),
    /// Slot 3 (`+0x18`): `PopMessage(pMessage) -> bool`.
    ///
    /// Pops one queued message if present and returns `true`; in silent-sink
    /// mode the queue is empty, leaving `*message` untouched and returning
    /// `false`.
    pub pop_message: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, message: *mut c_void) -> bool
    ),
    /// Slot 4 (`+0x20`): `GetNumMessages() -> UINT32`.
    pub get_num_messages: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// Slot 5 (`+0x28`): Assumed clean-room teardown slot releasing the instance.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
}

/// Recorded metadata for a command accepted by `IAcpHal::SubmitCommand` in
/// headless silent-DSP sink mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcpHalSubmittedCommand {
    /// Guest `ACP_COMMAND_TYPE` discriminant.
    pub command_type: u32,
    /// Guest 64-bit command identifier.
    pub command_id: u64,
    /// Target audio frame index.
    pub audio_frame: u32,
    /// Whether `command_data` was non-null at submission time.
    pub has_data: bool,
    /// Guest notification `APU_ADDRESS` (`0` when unrequested).
    pub notification_apu_addr: u32,
}

struct AcpHalState {
    connected: bool,
    command_queue_capacity: u32,
    message_queue_capacity: u32,
    submitted_commands: u64,
    recent_commands: VecDeque<AcpHalSubmittedCommand>,
    messages: VecDeque<[u8; ACP_HAL_MESSAGE_BYTES]>,
}

impl AcpHalState {
    fn new() -> Self {
        Self {
            connected: false,
            command_queue_capacity: 0,
            message_queue_capacity: 0,
            submitted_commands: 0,
            recent_commands: VecDeque::new(),
            messages: VecDeque::new(),
        }
    }

    fn reset(&mut self) {
        self.connected = false;
        self.command_queue_capacity = 0;
        self.message_queue_capacity = 0;
        self.submitted_commands = 0;
        self.recent_commands.clear();
        self.messages.clear();
    }
}

/// Clean-room `IAcpHal` instance returned by [`win64_acp_hal_create`].
///
/// Models the Audio Coprocessor as a headless silent DSP sink with a bounded
/// command ring log and bounded message queue guarded by an internal `Mutex`.
#[repr(C)]
pub struct AcpHalObject {
    /// Pointer to the TLS-bridge-wrapped [`IAcpHalVtbl`] (`+0x00`).
    pub lp_vtbl: *const IAcpHalVtbl,
    refcount: AtomicU32,
    state: Mutex<AcpHalState>,
}

impl AcpHalObject {
    /// Returns whether the instance is currently connected.
    pub fn is_connected(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .connected
    }

    /// Returns the configured command queue capacity (`0` when disconnected).
    pub fn command_queue_capacity(&self) -> u32 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .command_queue_capacity
    }

    /// Returns the configured message queue capacity (`0` when disconnected).
    pub fn message_queue_capacity(&self) -> u32 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .message_queue_capacity
    }

    /// Returns the monotonic count of commands accepted since the last `Connect`.
    pub fn submitted_commands(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .submitted_commands
    }

    /// Returns a snapshot of retained recent commands in oldest-to-newest order.
    pub fn recent_commands(&self) -> Vec<AcpHalSubmittedCommand> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .recent_commands
            .iter()
            .copied()
            .collect()
    }
}

fn should_trace_acp_hal_submit() -> bool {
    should_trace_limited(&ACP_HAL_SUBMIT_TRACE_COUNT, ACP_HAL_SUBMIT_TRACE_LIMIT)
}

static ACP_HAL_VTBL: LazyLock<IAcpHalVtbl> = LazyLock::new(|| {
    let mut vtbl = IAcpHalVtbl {
        connect: acp_hal_connect,
        disconnect: acp_hal_disconnect,
        submit_command: acp_hal_submit_command,
        pop_message: acp_hal_pop_message,
        get_num_messages: acp_hal_get_num_messages,
        release: acp_hal_release,
    };
    // SAFETY: `IAcpHalVtbl` is a `#[repr(C)]` struct containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut vtbl) };
    vtbl
});

nyxia_guest_fn! {
unsafe extern "win64" fn acp_hal_connect(
    this: *mut c_void,
    command_queue_length: u32,
    message_queue_length: u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // Public `IAcpHal::Connect` requires `numCommands > 0` and allows
    // `numMessages == 0` for titles that do not process received messages.
    if command_queue_length == 0
        || command_queue_length > MAX_ACP_HAL_QUEUE_LENGTH
        || message_queue_length > MAX_ACP_HAL_QUEUE_LENGTH
    {
        crate::trace::record_hle_call(format!(
            "IAcpHal::Connect(cmdLen={command_queue_length}, msgLen={message_queue_length}) -> {E_INVALIDARG:#x}"
        ));
        return E_INVALIDARG;
    }
    // SAFETY: Non-null `this` points to a live `AcpHalObject` created by `win64_acp_hal_create`.
    let obj = unsafe { &*this.cast::<AcpHalObject>() };
    // Public `IAcpHal::Connect` fails with `ACP_E_ALREADY_CONNECTED` on double-connect;
    // return honest `E_FAIL` here (matching `Disconnect`) rather than guessing an
    // unverified numeric HRESULT constant.
    let already_connected = {
        let mut state = obj.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.connected {
            true
        } else {
            let recent_cap = (command_queue_length as usize).min(MAX_ACP_HAL_RECENT_COMMANDS);
            state.connected = true;
            state.command_queue_capacity = command_queue_length;
            state.message_queue_capacity = message_queue_length;
            state.submitted_commands = 0;
            state.recent_commands = VecDeque::with_capacity(recent_cap);
            state.messages.clear();
            false
        }
    };
    if already_connected {
        crate::trace::record_hle_call(format!(
            "IAcpHal::Connect(cmdLen={command_queue_length}, msgLen={message_queue_length}) -> {E_FAIL:#x}"
        ));
        return E_FAIL;
    }
    crate::trace::record_hle_call(format!(
        "IAcpHal::Connect(cmdLen={command_queue_length}, msgLen={message_queue_length}) -> {S_OK:#x}"
    ));
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn acp_hal_disconnect(this: *mut c_void) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Non-null `this` points to a live `AcpHalObject` created by `win64_acp_hal_create`.
    let obj = unsafe { &*this.cast::<AcpHalObject>() };
    // Public `IAcpHal::Disconnect` fails with `ACP_E_NOT_CONNECTED` when not
    // connected; return honest `E_FAIL` here rather than guessing an unverified
    // numeric HRESULT constant.
    let was_connected = {
        let mut state = obj.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.connected {
            state.reset();
            true
        } else {
            false
        }
    };
    if !was_connected {
        crate::trace::record_hle_call(format!("IAcpHal::Disconnect() -> {E_FAIL:#x}"));
        return E_FAIL;
    }
    crate::trace::record_hle_call(format!("IAcpHal::Disconnect() -> {S_OK:#x}"));
    S_OK
}
}

nyxia_guest_fn! {
/// Headless silent-DSP sink implementation of `IAcpHal::SubmitCommand`.
///
/// Validates `this`, connection state, and non-zero command queue capacity,
/// records the command into the bounded ring log (capped at
/// `command_queue_capacity.min(MAX_ACP_HAL_RECENT_COMMANDS)`), retires it
/// immediately in silent-sink mode so titles never stall waiting for hardware
/// DMA, and returns `S_OK`. Trace logging is capped to the first
/// [`ACP_HAL_SUBMIT_TRACE_LIMIT`] calls per process.
unsafe extern "win64" fn acp_hal_submit_command(
    this: *mut c_void,
    command_type: u32,
    command_id: u64,
    audio_frame: u32,
    command_data: *const c_void,
    notification: u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Non-null `this` points to a live `AcpHalObject` created by `win64_acp_hal_create`.
    let obj = unsafe { &*this.cast::<AcpHalObject>() };
    let has_data = !command_data.is_null();
    let seq = {
        let mut state = obj.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.connected || state.command_queue_capacity == 0 {
            return E_FAIL;
        }
        let cap = (state.command_queue_capacity as usize).min(MAX_ACP_HAL_RECENT_COMMANDS);
        while state.recent_commands.len() >= cap {
            state.recent_commands.pop_front();
        }
        state.recent_commands.push_back(AcpHalSubmittedCommand {
            command_type,
            command_id,
            audio_frame,
            has_data,
            notification_apu_addr: notification,
        });
        state.submitted_commands = state.submitted_commands.saturating_add(1);
        state.submitted_commands
    };
    if should_trace_acp_hal_submit() {
        crate::trace::record_hle_call(format!(
            "IAcpHal::SubmitCommand(seq={seq}, type={command_type}, id={command_id:#x}, frame={audio_frame}, has_data={has_data}, notify={notification:#x}) -> {S_OK:#x} (silent-sink)"
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn acp_hal_pop_message(this: *mut c_void, message: *mut c_void) -> bool {
    if this.is_null() || message.is_null() {
        return false;
    }
    // SAFETY: Non-null `this` points to a live `AcpHalObject` created by `win64_acp_hal_create`.
    let obj = unsafe { &*this.cast::<AcpHalObject>() };
    let next = {
        let mut state = obj.state.lock().unwrap_or_else(|e| e.into_inner());
        state.messages.pop_front()
    };
    // Public `IAcpHal::PopMessage` returns `true` only when a message was
    // written into `*message`. In headless silent-sink mode no messages are
    // produced, so `*message` is left untouched and `false` is returned.
    let Some(msg) = next else {
        return false;
    };
    // SAFETY: Caller must provide a valid writable buffer of at least
    // `ACP_HAL_MESSAGE_BYTES` bytes when messages are queued.
    unsafe {
        ptr::copy_nonoverlapping(msg.as_ptr(), message.cast::<u8>(), msg.len());
    }
    true
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn acp_hal_get_num_messages(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: Non-null `this` points to a live `AcpHalObject` created by `win64_acp_hal_create`.
    let obj = unsafe { &*this.cast::<AcpHalObject>() };
    // Public `IAcpHal::GetNumMessages()` takes no out-pointer and returns the
    // pending message count directly (`0` in headless silent-sink mode).
    let state = obj.state.lock().unwrap_or_else(|e| e.into_inner());
    state.messages.len() as u32
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn acp_hal_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this.cast::<AcpHalObject>();
    // SAFETY: `obj` points to a live `Box<AcpHalObject>` created by `win64_acp_hal_create`.
    let refcount_ptr = unsafe { ptr::addr_of!((*obj).refcount) };
    let mut current = unsafe { (*refcount_ptr).load(Ordering::Acquire) };
    loop {
        if current == 0 {
            return 0;
        }
        // SAFETY: object remains live until this CAS transitions `1 -> 0`.
        match unsafe {
            (*refcount_ptr).compare_exchange_weak(
                current,
                current - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
        } {
            Ok(_) => {
                if current == 1 {
                    // SAFETY: `obj` was allocated via `Box::into_raw(Box::new(...))`
                    // and this thread transitioned the refcount from `1 -> 0`.
                    unsafe {
                        drop(Box::from_raw(obj));
                    }
                }
                return current - 1;
            }
            Err(actual) => current = actual,
        }
    }
}
}

nyxia_guest_fn! {
/// `AcpHalCreate(ppAcpHal)`.
///
/// Allocates a clean-room [`AcpHalObject`] implementing the non-`IUnknown`
/// 6-slot [`IAcpHalVtbl`] interface (`acphal.h`) wrapped with the Slot-0 TLS
/// bridge. Returns `E_POINTER` when `pp_acp_hal` is null.
///
/// # Safety
///
/// If `pp_acp_hal` is non-null, it must be valid for writing a single
/// `*mut c_void` pointer. Callers must release the returned instance via
/// [`IAcpHalVtbl::release`] once finished and must not invoke any vtable slot
/// after the final release transitions the refcount to zero.
pub unsafe extern "win64" fn win64_acp_hal_create(pp_acp_hal: *mut *mut c_void) -> i32 {
    if pp_acp_hal.is_null() {
        crate::trace::record_hle_call(format!("AcpHalCreate(ppAcpHal=0x0) -> {E_POINTER:#x}"));
        return E_POINTER;
    }
    // SAFETY: Non-null output pointer checked above.
    unsafe { *pp_acp_hal = ptr::null_mut() };
    let obj = Box::new(AcpHalObject {
        lp_vtbl: &*ACP_HAL_VTBL,
        refcount: AtomicU32::new(1),
        state: Mutex::new(AcpHalState::new()),
    });
    let raw = Box::into_raw(obj).cast::<c_void>();
    // SAFETY: Non-null output pointer checked above.
    unsafe { *pp_acp_hal = raw };
    crate::trace::record_hle_call(format!(
        "AcpHalCreate(ppAcpHal={:#x}, obj={:#x}) -> {S_OK:#x}",
        pp_acp_hal as usize, raw as usize
    ));
    S_OK
}
}

nyxia_guest_fn! {
/// `AcpHalAllocateShapeContexts(pShapeContexts)`.
///
/// Allocates 64-byte-aligned zeroed shape context buffers and unique
/// 64-byte-aligned synthetic `APU_ADDRESS` values for each non-zero count in
/// `p_shape_contexts->counts`, using [`SHAPE_CONTEXT_STRIDE_BYTES`] bytes per
/// context. Callers may pass `0` for unused shape types (including allocating
/// XMA-only contexts with `counts[1] == 0`). If any non-null slot pointer is
/// already tracked as live, returns [`ACP_E_ALREADY_ALLOCATED`] without
/// modifying or leaking existing allocations. On failure, any allocations
/// created by this call are rolled back before returning.
pub unsafe extern "win64" fn win64_acp_hal_allocate_shape_contexts(
    p_shape_contexts: *mut AcpHalShapeContexts,
) -> i32 {
    if p_shape_contexts.is_null() {
        crate::trace::record_hle_call(format!(
            "AcpHalAllocateShapeContexts(pShapeContexts=0x0) -> {E_POINTER:#x}"
        ));
        return E_POINTER;
    }

    // SAFETY: Non-null caller-supplied `AcpHalShapeContexts` pointer checked above.
    let counts = unsafe { ptr::addr_of!((*p_shape_contexts).counts).read() };
    let existing_ptrs = unsafe { ptr::addr_of!((*p_shape_contexts).contexts).read() };

    {
        let allocs = SHAPE_CONTEXT_ALLOCS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for p in existing_ptrs {
            if !p.is_null() && allocs.contains_key(&(p as usize)) {
                crate::trace::record_hle_call(format!(
                    "AcpHalAllocateShapeContexts(counts={counts:?}) -> {ACP_E_ALREADY_ALLOCATED:#x}"
                ));
                return ACP_E_ALREADY_ALLOCATED;
            }
        }
    }

    for &count in &counts {
        if count > MAX_SHAPE_CONTEXT_COUNT {
            crate::trace::record_hle_call(format!(
                "AcpHalAllocateShapeContexts(counts={counts:?}) -> {E_INVALIDARG:#x}"
            ));
            return E_INVALIDARG;
        }
    }

    let mut new_ptrs = [ptr::null_mut(); SHAPE_CONTEXT_TYPE_COUNT];
    let mut new_apu_addrs = [0u32; SHAPE_CONTEXT_TYPE_COUNT];
    let mut new_entries: Vec<(usize, Layout)> = Vec::new();

    let rollback = |entries: Vec<(usize, Layout)>| {
        for (addr, layout) in entries {
            // SAFETY: Every entry was allocated with `alloc_zeroed(layout)` in this call.
            unsafe { dealloc(addr as *mut u8, layout) };
        }
    };

    for (i, &count) in counts.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let Some(byte_len) = (count as usize).checked_mul(SHAPE_CONTEXT_STRIDE_BYTES) else {
            rollback(new_entries);
            crate::trace::record_hle_call(format!(
                "AcpHalAllocateShapeContexts(counts={counts:?}) -> {E_INVALIDARG:#x}"
            ));
            return E_INVALIDARG;
        };
        let Ok(layout) = Layout::from_size_align(byte_len, SHAPE_CONTEXT_ALIGN_BYTES) else {
            rollback(new_entries);
            crate::trace::record_hle_call(format!(
                "AcpHalAllocateShapeContexts(counts={counts:?}) -> {E_INVALIDARG:#x}"
            ));
            return E_INVALIDARG;
        };
        // SAFETY: `byte_len > 0` and `layout` is valid.
        let raw = unsafe { alloc_zeroed(layout) };
        if raw.is_null() {
            rollback(new_entries);
            crate::trace::record_hle_call(format!(
                "AcpHalAllocateShapeContexts(counts={counts:?}) -> {E_OUTOFMEMORY:#x}"
            ));
            return E_OUTOFMEMORY;
        }
        new_ptrs[i] = raw as *mut c_void;
        new_entries.push((raw as usize, layout));
    }

    // Reserve unique 64-byte-aligned synthetic APU addresses from the shared APU address cursor.
    let apu_reserved = {
        let mut heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
        let align_mask = (SHAPE_CONTEXT_ALIGN_BYTES as u32) - 1;
        let mut cursor = heap.next_apu_offset;
        let mut ok = true;
        for (i, &count) in counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let Some(byte_len) = count.checked_mul(SHAPE_CONTEXT_STRIDE_BYTES as u32) else {
                ok = false;
                break;
            };
            let Some(aligned_off) = cursor.checked_add(align_mask).map(|v| v & !align_mask) else {
                ok = false;
                break;
            };
            let Some(apu_addr) = APU_BASE_ADDR.checked_add(aligned_off) else {
                ok = false;
                break;
            };
            let Some(next_off) = aligned_off.checked_add(byte_len) else {
                ok = false;
                break;
            };
            new_apu_addrs[i] = apu_addr;
            cursor = next_off;
        }
        if ok {
            heap.next_apu_offset = cursor;
        }
        ok
    };
    if !apu_reserved {
        rollback(new_entries);
        crate::trace::record_hle_call(format!(
            "AcpHalAllocateShapeContexts(counts={counts:?}) -> {E_OUTOFMEMORY:#x}"
        ));
        return E_OUTOFMEMORY;
    }

    {
        let mut allocs = SHAPE_CONTEXT_ALLOCS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (addr, layout) in new_entries {
            allocs.insert(addr, layout);
        }
    }

    // SAFETY: Non-null caller-supplied `AcpHalShapeContexts` pointer checked above.
    unsafe {
        ptr::addr_of_mut!((*p_shape_contexts).contexts).write(new_ptrs);
        ptr::addr_of_mut!((*p_shape_contexts).apu_contexts).write(new_apu_addrs);
    }
    crate::trace::record_hle_call(format!(
        "AcpHalAllocateShapeContexts(counts={counts:?}) -> {S_OK:#x}"
    ));
    S_OK
}
}

nyxia_guest_fn! {
/// `AcpHalReleaseShapeContexts(pShapeContexts)`.
///
/// Frees all tracked context buffers referenced by `p_shape_contexts->contexts`
/// using their exact allocation layouts and zeroes both `contexts` and
/// `apu_contexts`.
pub unsafe extern "win64" fn win64_acp_hal_release_shape_contexts(
    p_shape_contexts: *mut AcpHalShapeContexts,
) -> i32 {
    if p_shape_contexts.is_null() {
        crate::trace::record_hle_call(format!(
            "AcpHalReleaseShapeContexts(pShapeContexts=0x0) -> {E_POINTER:#x}"
        ));
        return E_POINTER;
    }

    // SAFETY: Non-null caller-supplied `AcpHalShapeContexts` pointer checked above.
    let contexts = unsafe { ptr::addr_of!((*p_shape_contexts).contexts).read() };
    let mut released = 0usize;
    let to_free: Vec<(usize, Layout)> = {
        let mut allocs = SHAPE_CONTEXT_ALLOCS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut freed = Vec::new();
        for p in contexts {
            if !p.is_null()
                && let Some(layout) = allocs.remove(&(p as usize))
            {
                freed.push((p as usize, layout));
            }
        }
        freed
    };

    for (addr, layout) in to_free {
        // SAFETY: `addr` was allocated with `alloc_zeroed(layout)` and removed from the registry.
        unsafe { dealloc(addr as *mut u8, layout) };
        released += 1;
    }

    // SAFETY: Non-null caller-supplied `AcpHalShapeContexts` pointer checked above.
    unsafe {
        ptr::addr_of_mut!((*p_shape_contexts).contexts)
            .write([ptr::null_mut(); SHAPE_CONTEXT_TYPE_COUNT]);
        ptr::addr_of_mut!((*p_shape_contexts).apu_contexts).write([0u32; SHAPE_CONTEXT_TYPE_COUNT]);
    };
    crate::trace::record_hle_call(format!(
        "AcpHalReleaseShapeContexts(released={released}) -> {S_OK:#x}"
    ));
    S_OK
}
}

// ============================================================================
// xapu.dll — XAPU Command Queue HLE (clean-room session lifecycle)
// ============================================================================

nyxia_guest_fn! {
/// `XApuConnect(pInput, pOutput, pHandle)`.
///
/// Creates a tracked opaque session handle. When `p_output` is non-null:
/// - Allocates a zeroed `base_data` buffer of `p_input->base_data_length` bytes
///   (up to [`MAX_XAPU_BASE_DATA_BYTES`]) and frees it on `XApuDisconnect`.
/// - When `EnableResultReadyEvent` (`options & 0x8`, clean-room assumed) is set,
///   creates an auto-reset unsignaled guest event handle via
///   [`KernelContext::current`] if active (else `0`). The owning
///   [`KernelContext`] is retained so `XApuDisconnect` closes the handle on the
///   exact kernel that created it.
pub unsafe extern "win64" fn win64_xapu_connect(
    p_input: *const XApuConnectInputParameters,
    p_output: *mut XApuConnectOutputParameters,
    p_handle: *mut *mut c_void,
) -> i32 {
    if p_handle.is_null() {
        crate::trace::record_hle_call(format!("XApuConnect(pHandle=0x0) -> {E_POINTER:#x}"));
        return E_POINTER;
    }
    // SAFETY: Non-null output pointer checked above.
    unsafe { *p_handle = ptr::null_mut() };

    if !p_output.is_null() {
        // SAFETY: Non-null caller-supplied `XApuConnectOutputParameters` pointer checked above.
        unsafe {
            ptr::addr_of_mut!((*p_output).base_data).write(ptr::null_mut());
            ptr::addr_of_mut!((*p_output).result_ready_event).write(0);
        }
    }

    let (base_data_length, options) = if !p_input.is_null() {
        // SAFETY: Non-null caller-supplied `XApuConnectInputParameters` pointer checked above.
        let len = unsafe { ptr::addr_of!((*p_input).base_data_length).read() };
        let opts = unsafe { ptr::addr_of!((*p_input).options).read() };
        (len, opts)
    } else {
        (0, 0)
    };

    if base_data_length > MAX_XAPU_BASE_DATA_BYTES {
        crate::trace::record_hle_call(format!(
            "XApuConnect(baseDataLength={base_data_length}, options={options:#x}) -> {E_INVALIDARG:#x}"
        ));
        return E_INVALIDARG;
    }

    let mut base_data: Option<(usize, Layout)> = None;
    let mut created_event: Option<(Arc<KernelContext>, u64)> = None;

    if !p_output.is_null() {
        if base_data_length > 0 {
            let Ok(layout) =
                Layout::from_size_align(base_data_length as usize, SHAPE_CONTEXT_ALIGN_BYTES)
            else {
                crate::trace::record_hle_call(format!(
                    "XApuConnect(baseDataLength={base_data_length}, options={options:#x}) -> {E_INVALIDARG:#x}"
                ));
                return E_INVALIDARG;
            };
            // SAFETY: `base_data_length > 0` and `layout` is valid.
            let raw = unsafe { alloc_zeroed(layout) };
            if raw.is_null() {
                crate::trace::record_hle_call(format!(
                    "XApuConnect(baseDataLength={base_data_length}, options={options:#x}) -> {E_OUTOFMEMORY:#x}"
                ));
                return E_OUTOFMEMORY;
            }
            base_data = Some((raw as usize, layout));
            // SAFETY: Non-null `p_output` checked above.
            unsafe { ptr::addr_of_mut!((*p_output).base_data).write(raw as *mut c_void) };
        }

        if (options & XAPU_CONNECT_OPTION_ENABLE_RESULT_READY_EVENT) != 0
            && let Some(ctx) = KernelContext::current()
        {
            let h = ctx.create_event(false, false);
            created_event = Some((ctx, h));
            // SAFETY: Non-null `p_output` checked above.
            unsafe { ptr::addr_of_mut!((*p_output).result_ready_event).write(h as usize) };
        }
    }

    let handle_id = {
        let mut reg = XAPU_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        reg.insert(XApuSessionState {
            _options: options,
            base_data,
            result_ready_event: created_event,
        })
    };

    // SAFETY: Non-null output pointer checked above.
    unsafe { *p_handle = handle_id as *mut c_void };
    crate::trace::record_hle_call(format!(
        "XApuConnect(baseDataLength={base_data_length}, options={options:#x}, handle={handle_id:#x}) -> {S_OK:#x}"
    ));
    S_OK
}
}

nyxia_guest_fn! {
/// `XApuDisconnect(handle)`.
///
/// Validates and removes a tracked session handle, freeing any tracked
/// `base_data` allocation and closing any created event handle on its owning
/// [`KernelContext`].
pub unsafe extern "win64" fn win64_xapu_disconnect(handle: *mut c_void) -> i32 {
    if handle.is_null() {
        crate::trace::record_hle_call(format!("XApuDisconnect(handle=0x0) -> {E_INVALIDARG:#x}"));
        return E_INVALIDARG;
    }
    let id = handle as usize;
    let session = {
        let mut reg = XAPU_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        reg.sessions.remove(&id)
    };
    let Some(session) = session else {
        crate::trace::record_hle_call(format!(
            "XApuDisconnect(handle={id:#x}) -> {E_INVALIDARG:#x}"
        ));
        return E_INVALIDARG;
    };
    if let Some((addr, layout)) = session.base_data {
        // SAFETY: `addr` was allocated with `alloc_zeroed(layout)` for this session.
        unsafe { dealloc(addr as *mut u8, layout) };
    }
    if let Some((ctx, ev)) = session.result_ready_event {
        let _ = ctx.close_handle(ev);
    }
    crate::trace::record_hle_call(format!("XApuDisconnect(handle={id:#x}) -> {S_OK:#x}"));
    S_OK
}
}

/// Safely read the leading `u32` command ID from `p_command` only when the
/// active [`KernelContext`] confirms `[p_command, p_command + 4)` is covered
/// by non-placeholder committed, CPU-readable guest virtual pages, holding the
/// pin alive across the unaligned read.
fn probe_xapu_command_id(p_command: *const c_void) -> Option<u32> {
    let ctx = KernelContext::current()?;
    let _pin = ctx.pin_virtual_range(p_command as usize, std::mem::size_of::<u32>())?;
    // SAFETY: `_pin` guarantees `[p_command, p_command + 4)` is non-placeholder,
    // committed, and CPU-readable, and keeps it pinned across this read.
    Some(unsafe { ptr::read_unaligned(p_command.cast::<u32>()) })
}

nyxia_guest_fn! {
/// `XApuEnqueueCommand(handle, pCommand)`.
///
/// Uses the 2-argument Win64 register ABI. Returns `E_INVALIDARG` if `handle`
/// is null or unknown, `E_POINTER` if `p_command` is null, and honest
/// `E_NOTIMPL` since XAPU command execution is not modeled. When `stderr`
/// tracing is enabled and within [`XAPU_ENQUEUE_TRACE_LIMIT`], safely reads
/// the leading `u32` `cmd_id` only if [`KernelContext::pin_virtual_range`]
/// pins `[p_command, p_command + 4)`; otherwise logs `cmd_id=unverified`
/// without dereferencing `p_command`.
///
/// # Safety
///
/// Always safe with respect to `handle` and `p_command`; `handle` is never
/// dereferenced and `p_command` is only read while pinned as committed readable
/// guest memory.
pub unsafe extern "win64" fn win64_xapu_enqueue_command(
    handle: *mut c_void,
    p_command: *const c_void,
) -> i32 {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    let valid = {
        let reg = XAPU_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        reg.sessions.contains_key(&(handle as usize))
    };
    if !valid {
        return E_INVALIDARG;
    }
    if p_command.is_null() {
        return E_POINTER;
    }
    if crate::trace::hle_trace_stderr_enabled()
        && should_trace_limited(&XAPU_ENQUEUE_TRACE_COUNT, XAPU_ENQUEUE_TRACE_LIMIT)
    {
        match probe_xapu_command_id(p_command) {
            Some(cmd_id) => crate::trace::record_hle_call(format!(
                "XApuEnqueueCommand(handle={:#x}, pCommand={:#x}, cmd_id={cmd_id:#x}) -> {E_NOTIMPL:#x}",
                handle as usize, p_command as usize
            )),
            None => crate::trace::record_hle_call(format!(
                "XApuEnqueueCommand(handle={:#x}, pCommand={:#x}, cmd_id=unverified) -> {E_NOTIMPL:#x}",
                handle as usize, p_command as usize
            )),
        }
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
/// `XApuDequeueResult(handle, pResult)`.
///
/// Uses the 2-argument Win64 register ABI without dereferencing `p_result`.
/// Returns `E_INVALIDARG` if `handle` is null or not a live session and
/// `E_POINTER` if `p_result` is null. When the session's result queue is empty
/// (always true in silent-sink mode), leaves `*p_result` untouched and returns
/// [`E_PENDING`] (`0x8000_000A`, `hr < 0`) so callers checking `FAILED(hr)` do
/// not parse an uninitialized result buffer.
///
/// # Safety
///
/// Always safe with respect to `handle` and `p_result`; neither pointer is
/// dereferenced.
pub unsafe extern "win64" fn win64_xapu_dequeue_result(
    handle: *mut c_void,
    p_result: *mut c_void,
) -> i32 {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    let valid = {
        let reg = XAPU_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        reg.sessions.contains_key(&(handle as usize))
    };
    if !valid {
        return E_INVALIDARG;
    }
    if p_result.is_null() {
        return E_POINTER;
    }
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(HleTraceCategory::XApuPoll)
    {
        crate::trace::record_hle_call(format!(
            "XApuDequeueResult(handle={:#x}, pResult={:#x}) -> {E_PENDING:#x} (silent-sink)",
            handle as usize, p_result as usize
        ));
    }
    E_PENDING
}
}

nyxia_guest_fn! {
/// `XApuGetResultCount(handle, options)`.
///
/// Returns the pending result count directly as a `u32` (never an `HRESULT`).
/// `options` is a flags/filter integer and is never dereferenced. Returns `0`
/// for null or unknown handles and for live silent-sink sessions with no queued
/// results.
///
/// # Safety
///
/// Always safe with respect to `handle`; the handle is never dereferenced.
pub unsafe extern "win64" fn win64_xapu_get_result_count(
    handle: *mut c_void,
    options: u32,
) -> u32 {
    if handle.is_null() {
        return 0;
    }
    let valid = {
        let reg = XAPU_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        reg.sessions.contains_key(&(handle as usize))
    };
    if !valid {
        return 0;
    }
    if crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(HleTraceCategory::XApuPoll)
    {
        crate::trace::record_hle_call(format!(
            "XApuGetResultCount(handle={:#x}, options={options:#x}) -> 0 (silent-sink)",
            handle as usize
        ));
    }
    0
}
}

// ============================================================================
// chad.dll — Xbox DSP HLE (headless silent-DSP session lifecycle)
// ============================================================================

nyxia_guest_fn! {
/// `XDspConnectWithMaximumStreamLimit(baseBuffer, baseBufferLength, arg3, maxStreamLimit, flags, ppDsp)`.
///
/// Registers an opaque silent-DSP session handle in the global session table
/// and writes it to `*pp_dsp`. Accepts the 6-argument Win64 ABI without ever
/// dereferencing `base_buffer`.
///
/// Returns `E_POINTER` if `pp_dsp` is null or unaligned, `E_INVALIDARG` if
/// `base_buffer_length` exceeds [`MAX_XDSP_BASE_BUFFER_BYTES`] or is non-zero
/// with a null `base_buffer`, and `S_OK` on success.
///
/// # Safety
///
/// If `pp_dsp` is non-null and aligned to `align_of::<*mut c_void>()`, it must
/// be valid for writing a single `*mut c_void`. `base_buffer` contents are
/// never dereferenced.
pub unsafe extern "win64" fn win64_xdsp_connect_with_max_stream_limit(
    base_buffer: *mut c_void,
    base_buffer_length: usize,
    arg3: u32,
    max_stream_limit: u32,
    flags: u32,
    pp_dsp: *mut *mut c_void,
) -> i32 {
    if pp_dsp.is_null() || !pp_dsp.is_aligned() {
        crate::trace::record_hle_call(format!(
            "XDspConnectWithMaximumStreamLimit(baseBufferLen={base_buffer_length:#x}, arg3={arg3}, maxStreamLimit={max_stream_limit}, flags={flags:#x}, ppDspValid=false) -> {E_POINTER:#x}"
        ));
        return E_POINTER;
    }
    // SAFETY: Non-null, aligned output pointer checked above.
    unsafe { *pp_dsp = ptr::null_mut() };

    if base_buffer_length > MAX_XDSP_BASE_BUFFER_BYTES
        || (base_buffer_length > 0 && base_buffer.is_null())
    {
        crate::trace::record_hle_call(format!(
            "XDspConnectWithMaximumStreamLimit(baseBufferLen={base_buffer_length:#x}, baseBufferNull={}, arg3={arg3}, maxStreamLimit={max_stream_limit}, flags={flags:#x}) -> {E_INVALIDARG:#x}",
            base_buffer.is_null()
        ));
        return E_INVALIDARG;
    }

    let handle_id = {
        let mut reg = XDSP_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        reg.insert(XDspSessionState {
            max_stream_limit,
            flags,
            active_count: 0,
            submitted_commands: 0,
        })
    };
    // SAFETY: Non-null, aligned output pointer checked above.
    unsafe { *pp_dsp = handle_id as *mut c_void };
    crate::trace::record_hle_call(format!(
        "XDspConnectWithMaximumStreamLimit(baseBufferLen={base_buffer_length:#x}, arg3={arg3}, maxStreamLimit={max_stream_limit}, flags={flags:#x}, handle={handle_id:#x}) -> {S_OK:#x} (silent-sink)"
    ));
    S_OK
}
}

nyxia_guest_fn! {
/// `XDspDisconnect(pDsp)`.
///
/// Validates and removes a live silent-DSP session handle. Returns
/// `E_INVALIDARG` if `p_dsp` is null, unknown, or already disconnected.
///
/// # Safety
///
/// Always safe with respect to `p_dsp`; the handle is never dereferenced.
pub unsafe extern "win64" fn win64_xdsp_disconnect(p_dsp: *mut c_void) -> i32 {
    if p_dsp.is_null() {
        crate::trace::record_hle_call(format!("XDspDisconnect(handle=0x0) -> {E_INVALIDARG:#x}"));
        return E_INVALIDARG;
    }
    let id = p_dsp as usize;
    let session = {
        let mut reg = XDSP_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        reg.sessions.remove(&id)
    };
    let Some(session) = session else {
        crate::trace::record_hle_call(format!(
            "XDspDisconnect(handle={id:#x}) -> {E_INVALIDARG:#x}"
        ));
        return E_INVALIDARG;
    };
    crate::trace::record_hle_call(format!(
        "XDspDisconnect(handle={id:#x}, maxStreamLimit={}, flags={:#x}, activeCount={}, submitted={}) -> {S_OK:#x}",
        session.max_stream_limit, session.flags, session.active_count, session.submitted_commands
    ));
    S_OK
}
}

nyxia_guest_fn! {
/// `XDspActivate(pDsp, ...)`.
///
/// Accepts up to 4 Win64 register parameters (`rcx`, `rdx`, `r8`, `r9`) without
/// touching stack arguments or dereferencing `_arg2.._arg4`, safely serving
/// both 1-argument and 4-argument callers.
///
/// Activation is reference-counted per connected session: each call on a live
/// handle increments `active_count` (saturating at `u32::MAX`) so callers
/// activating multiple streams or voices stay balanced with [`win64_xdsp_deactivate`].
/// Returns `S_OK`, or `E_INVALIDARG` if `p_dsp` is null or unknown.
///
/// # Safety
///
/// Always safe with respect to all parameters; none are dereferenced.
pub unsafe extern "win64" fn win64_xdsp_activate(
    p_dsp: *mut c_void,
    _arg2: usize,
    _arg3: usize,
    _arg4: usize,
) -> i32 {
    if p_dsp.is_null() {
        if should_trace_limited(&XDSP_ACTIVATE_TRACE_COUNT, XDSP_ACTIVATE_TRACE_LIMIT) {
            crate::trace::record_hle_call(format!("XDspActivate(handle=0x0) -> {E_INVALIDARG:#x}"));
        }
        return E_INVALIDARG;
    }
    let id = p_dsp as usize;
    let active_count = {
        let mut reg = XDSP_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(session) = reg.sessions.get_mut(&id) else {
            drop(reg);
            if should_trace_limited(&XDSP_ACTIVATE_TRACE_COUNT, XDSP_ACTIVATE_TRACE_LIMIT) {
                crate::trace::record_hle_call(format!(
                    "XDspActivate(handle={id:#x}) -> {E_INVALIDARG:#x}"
                ));
            }
            return E_INVALIDARG;
        };
        session.active_count = session.active_count.saturating_add(1);
        session.active_count
    };
    if should_trace_limited(&XDSP_ACTIVATE_TRACE_COUNT, XDSP_ACTIVATE_TRACE_LIMIT) {
        crate::trace::record_hle_call(format!(
            "XDspActivate(handle={id:#x}, activeCount={active_count}) -> {S_OK:#x} (silent-sink)"
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XDspDeactivate(pDsp)`.
///
/// Decrements the reference-counted `active_count` for a live silent-DSP
/// session. Returns `E_INVALIDARG` if `p_dsp` is null or unknown, `E_FAIL` if
/// `active_count == 0` (cannot deactivate an inactive session), and `S_OK`
/// otherwise.
///
/// # Safety
///
/// Always safe with respect to `p_dsp`; the handle is never dereferenced.
pub unsafe extern "win64" fn win64_xdsp_deactivate(p_dsp: *mut c_void) -> i32 {
    if p_dsp.is_null() {
        crate::trace::record_hle_call(format!("XDspDeactivate(handle=0x0) -> {E_INVALIDARG:#x}"));
        return E_INVALIDARG;
    }
    let id = p_dsp as usize;
    let result = {
        let mut reg = XDSP_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(session) = reg.sessions.get_mut(&id) else {
            drop(reg);
            crate::trace::record_hle_call(format!(
                "XDspDeactivate(handle={id:#x}) -> {E_INVALIDARG:#x}"
            ));
            return E_INVALIDARG;
        };
        if session.active_count == 0 {
            Err(())
        } else {
            session.active_count -= 1;
            Ok(session.active_count)
        }
    };
    match result {
        Ok(active_count) => {
            crate::trace::record_hle_call(format!(
                "XDspDeactivate(handle={id:#x}, activeCount={active_count}) -> {S_OK:#x} (silent-sink)"
            ));
            S_OK
        }
        Err(()) => {
            crate::trace::record_hle_call(format!(
                "XDspDeactivate(handle={id:#x}, activeCount=0) -> {E_FAIL:#x}"
            ));
            E_FAIL
        }
    }
}
}

nyxia_guest_fn! {
/// `XDspSubmitCommand(pDsp, pCommand)`.
///
/// Uses the 2-argument Win64 register ABI without ever dereferencing
/// `p_command`. Validates that `p_dsp` refers to a live silent-DSP session
/// (`E_INVALIDARG` otherwise) and rejects a null `p_command` (`E_POINTER`,
/// matching [`win64_xapu_enqueue_command`]).
///
/// Accepts control and setup commands on any connected session (matching
/// `IAcpHal::SubmitCommand` immediately after `Connect`), increments the
/// session command counter via saturating addition, rate-limits trace output,
/// and returns `S_OK`.
///
/// # Safety
///
/// Always safe with respect to `p_dsp` and `p_command`; neither pointer is
/// dereferenced.
pub unsafe extern "win64" fn win64_xdsp_submit_command(
    p_dsp: *mut c_void,
    p_command: *const c_void,
) -> i32 {
    if p_dsp.is_null() {
        if should_trace_limited(&XDSP_SUBMIT_TRACE_COUNT, XDSP_SUBMIT_TRACE_LIMIT) {
            crate::trace::record_hle_call(format!(
                "XDspSubmitCommand(handle=0x0) -> {E_INVALIDARG:#x}"
            ));
        }
        return E_INVALIDARG;
    }
    let id = p_dsp as usize;
    let seq = {
        let mut reg = XDSP_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(session) = reg.sessions.get_mut(&id) else {
            drop(reg);
            if should_trace_limited(&XDSP_SUBMIT_TRACE_COUNT, XDSP_SUBMIT_TRACE_LIMIT) {
                crate::trace::record_hle_call(format!(
                    "XDspSubmitCommand(handle={id:#x}) -> {E_INVALIDARG:#x}"
                ));
            }
            return E_INVALIDARG;
        };
        if p_command.is_null() {
            drop(reg);
            if should_trace_limited(&XDSP_SUBMIT_TRACE_COUNT, XDSP_SUBMIT_TRACE_LIMIT) {
                crate::trace::record_hle_call(format!(
                    "XDspSubmitCommand(handle={id:#x}, pCommand=0x0) -> {E_POINTER:#x}"
                ));
            }
            return E_POINTER;
        }
        session.submitted_commands = session.submitted_commands.saturating_add(1);
        session.submitted_commands
    };
    if should_trace_limited(&XDSP_SUBMIT_TRACE_COUNT, XDSP_SUBMIT_TRACE_LIMIT) {
        crate::trace::record_hle_call(format!(
            "XDspSubmitCommand(handle={id:#x}, seq={seq}, pCommand={:#x}) -> {S_OK:#x} (silent-sink)",
            p_command as usize
        ));
    }
    S_OK
}
}

/// Register all `acphal.dll`, `xapu.dll`, and `chad.dll` exports.
pub fn register_audio_dsp_exports(registry: &mut ExportRegistry) {
    let acphal_fns: [(&str, usize); 9] = [
        ("ApuCreateHeap", win64_apu_create_heap as *const () as usize),
        ("ApuAlloc", win64_apu_alloc as *const () as usize),
        ("ApuFree", win64_apu_free as *const () as usize),
        (
            "ApuIsVirtualAddressValid",
            win64_apu_is_virtual_address_valid as *const () as usize,
        ),
        (
            "ApuMapVirtualAddress",
            win64_apu_map_virtual_address as *const () as usize,
        ),
        (
            "ApuMapApuAddress",
            win64_apu_map_apu_address as *const () as usize,
        ),
        ("AcpHalCreate", win64_acp_hal_create as *const () as usize),
        (
            "AcpHalAllocateShapeContexts",
            win64_acp_hal_allocate_shape_contexts as *const () as usize,
        ),
        (
            "AcpHalReleaseShapeContexts",
            win64_acp_hal_release_shape_contexts as *const () as usize,
        ),
    ];
    for (name, addr) in acphal_fns {
        registry.register_fn("acphal", name, addr);
    }

    let xapu_fns: [(&str, usize); 5] = [
        ("XApuConnect", win64_xapu_connect as *const () as usize),
        (
            "XApuDisconnect",
            win64_xapu_disconnect as *const () as usize,
        ),
        (
            "XApuEnqueueCommand",
            win64_xapu_enqueue_command as *const () as usize,
        ),
        (
            "XApuDequeueResult",
            win64_xapu_dequeue_result as *const () as usize,
        ),
        (
            "XApuGetResultCount",
            win64_xapu_get_result_count as *const () as usize,
        ),
    ];
    for (name, addr) in xapu_fns {
        registry.register_fn("xapu", name, addr);
    }

    let chad_fns: [(&str, usize); 5] = [
        (
            "XDspConnectWithMaximumStreamLimit",
            win64_xdsp_connect_with_max_stream_limit as *const () as usize,
        ),
        (
            "XDspDisconnect",
            win64_xdsp_disconnect as *const () as usize,
        ),
        ("XDspActivate", win64_xdsp_activate as *const () as usize),
        (
            "XDspDeactivate",
            win64_xdsp_deactivate as *const () as usize,
        ),
        (
            "XDspSubmitCommand",
            win64_xdsp_submit_command as *const () as usize,
        ),
    ];
    for (name, addr) in chad_fns {
        registry.register_fn("chad", name, addr);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
    use crate::trace::{
        HLE_XAPU_POLL_TRACE_LIMIT, clear_hle_trace, hle_trace_stderr_enabled, lock_trace_for_test,
        recent_hle_calls, set_hle_trace_stderr,
    };
    use nyxia_os::{HostClock, HostMemory, default_clock, default_memory};
    use nyxia_vfs::{LooseDirVfs, TitleVfs};

    fn test_kernel() -> Arc<KernelContext> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-audio-dsp-unit-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(&dir).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
        let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
        let clock: Arc<dyn HostClock> = Arc::from(default_clock());
        KernelContext::new(vfs, mem, clock)
    }

    #[test]
    fn probe_xapu_command_id_reads_only_pinned_committed_guest_memory() {
        // Without an active KernelContext, probing must fail closed without dereferencing.
        let unmapped = 0xDEAD_BEE0usize as *const c_void;
        assert_eq!(probe_xapu_command_id(unmapped), None);

        let ctx = test_kernel();
        let _guard = KernelContext::enter(&ctx);

        // Unmapped pointer and reserved/no-access pages must return None.
        assert_eq!(probe_xapu_command_id(unmapped), None);
        let reserved = ctx.virtual_alloc(0, 4096, MEM_RESERVE, PAGE_NOACCESS);
        assert_ne!(reserved, 0);
        assert_eq!(probe_xapu_command_id(reserved as *const c_void), None);

        // Committed readable guest allocation succeeds (including unaligned offset).
        let committed = ctx.virtual_alloc(0, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert_ne!(committed, 0);
        let expected = 0x1234_5678u32;
        // SAFETY: `committed` is a freshly committed 4 KiB read-write guest page.
        unsafe {
            ptr::write_unaligned((committed + 1) as *mut u32, expected);
        }
        assert_eq!(
            probe_xapu_command_id((committed + 1) as *const c_void),
            Some(expected)
        );
        // Straddling past the end of the committed page fails closed.
        assert_eq!(
            probe_xapu_command_id((committed + 4094) as *const c_void),
            None
        );
    }

    #[test]
    fn xapu_enqueue_and_poll_tracing_respects_enable_gate_and_caps() {
        let _lock = lock_trace_for_test();
        let prev = hle_trace_stderr_enabled();
        clear_hle_trace();
        XAPU_ENQUEUE_TRACE_COUNT.store(0, Ordering::Relaxed);

        let ctx = test_kernel();
        let _guard = KernelContext::enter(&ctx);

        let mut handle: *mut c_void = ptr::null_mut();
        // SAFETY: valid output pointer on stack.
        assert_eq!(
            unsafe { win64_xapu_connect(ptr::null(), ptr::null_mut(), &mut handle) },
            S_OK
        );
        assert!(!handle.is_null());
        // `win64_xapu_connect` records unconditionally into the ring buffer.
        clear_hle_trace();

        let cmd_mem = ctx.virtual_alloc(0, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert_ne!(cmd_mem, 0);
        // SAFETY: `cmd_mem` is a freshly committed 4 KiB read-write guest page.
        unsafe {
            ptr::write_unaligned(cmd_mem as *mut u32, 0xCAFE_0042u32);
        }
        let unmapped = 0xBAD0_1000usize as *const c_void;
        let mut out_buf = [0u8; 8];

        // Tracing disabled: no entries recorded and enqueue/poll budgets untouched.
        set_hle_trace_stderr(false);
        // SAFETY: safe against live handle and either pinned or unmapped pointers.
        assert_eq!(
            unsafe { win64_xapu_enqueue_command(handle, cmd_mem as *const c_void) },
            E_NOTIMPL
        );
        assert_eq!(unsafe { win64_xapu_get_result_count(handle, 0) }, 0);
        assert_eq!(
            unsafe { win64_xapu_dequeue_result(handle, out_buf.as_mut_ptr().cast()) },
            E_PENDING
        );
        assert!(recent_hle_calls(16).is_empty());
        assert_eq!(XAPU_ENQUEUE_TRACE_COUNT.load(Ordering::Relaxed), 0);

        // Tracing enabled: pinned command logs cmd_id, unmapped logs cmd_id=unverified.
        clear_hle_trace();
        set_hle_trace_stderr(true);
        // SAFETY: safe against live handle and either pinned or unmapped pointers.
        assert_eq!(
            unsafe { win64_xapu_enqueue_command(handle, cmd_mem as *const c_void) },
            E_NOTIMPL
        );
        assert_eq!(
            unsafe { win64_xapu_enqueue_command(handle, unmapped) },
            E_NOTIMPL
        );

        let entries = recent_hle_calls(16);
        assert!(
            entries.iter().any(|e| e.contains("cmd_id=0xcafe0042")),
            "expected pinned cmd_id in trace, got {entries:?}"
        );
        assert!(
            entries.iter().any(|e| e.contains("cmd_id=unverified")),
            "expected unverified cmd_id in trace, got {entries:?}"
        );

        // Poll cap: only first HLE_XAPU_POLL_TRACE_LIMIT valid-handle calls trace.
        clear_hle_trace();
        // Unknown handle must not trace or consume budget.
        // SAFETY: invalid handle is never dereferenced.
        assert_eq!(
            unsafe { win64_xapu_get_result_count(0xDEADusize as *mut c_void, 0) },
            0
        );
        assert_eq!(
            unsafe {
                win64_xapu_dequeue_result(0xDEADusize as *mut c_void, out_buf.as_mut_ptr().cast())
            },
            E_INVALIDARG
        );
        assert!(recent_hle_calls(16).is_empty());

        for i in 0..(HLE_XAPU_POLL_TRACE_LIMIT + 4) {
            if i % 2 == 0 {
                // SAFETY: live handle.
                assert_eq!(unsafe { win64_xapu_get_result_count(handle, i as u32) }, 0);
            } else {
                // SAFETY: live handle and valid output pointer.
                assert_eq!(
                    unsafe { win64_xapu_dequeue_result(handle, out_buf.as_mut_ptr().cast()) },
                    E_PENDING
                );
            }
        }
        let poll_entries: Vec<String> = recent_hle_calls(64)
            .into_iter()
            .filter(|e| e.contains("XApuGetResultCount") || e.contains("XApuDequeueResult"))
            .collect();
        assert_eq!(poll_entries.len(), HLE_XAPU_POLL_TRACE_LIMIT);

        // SAFETY: valid live handle.
        assert_eq!(unsafe { win64_xapu_disconnect(handle) }, S_OK);
        XAPU_ENQUEUE_TRACE_COUNT.store(0, Ordering::Relaxed);
        clear_hle_trace();
        set_hle_trace_stderr(prev);
    }
}
