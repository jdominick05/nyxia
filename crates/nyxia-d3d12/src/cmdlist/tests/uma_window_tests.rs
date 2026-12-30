//! What a device address can reach when the guest names a `MEM_PHYSICAL` buffer that is longer
//! than one bounded import window: a shader holds one address and walks on from it, so the whole
//! placed buffer has to lie behind that address in one host buffer.

use super::*;
use crate::cmdlist::draws::cmd_dispatch;
use crate::com::IID_ID3D12RESOURCE;
use crate::device::{
    DeviceOrigin, create_device_with_callbacks_and_origin_and_shader_cache,
    dev_xbox_create_placed_resource_x,
};
use crate::exports::{
    BackingAlias, BackingAliasResolver, GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation,
    XboxPageMappingOp,
};
use crate::root_sig::new_root_signature;
use crate::types::{
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
};
use gantry_host_api::command::RootDescriptor;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};

/// Windows over live ones, for addresses near a window's end.
#[path = "uma_bridge_tests.rs"]
mod bridge_tests;

/// The recording epoch a lookup is made under.
#[path = "uma_epoch_tests.rs"]
mod epoch_tests;

const MIB: u64 = 1024 * 1024;
const ALIGN: usize = 64 * 1024;
/// The guest's one physical reservation.
const REGION: u64 = 64 * MIB;
/// The placed buffer: it starts inside the first window and ends inside the second.
const PLACED_AT: u64 = 4 * MIB;
const PLACED_BYTES: u64 = 24 * MIB;
/// Offsets into the placed buffer at which it is named: its start, 1 MiB before the first window
/// border, the border itself (the middle of the buffer), and past the border.
const NAMED: [u64; 4] = [0, 11 * MIB, 12 * MIB, 20 * MIB];

/// A pin, counted while it is held.
struct CountedPin(Arc<std::sync::atomic::AtomicUsize>);
impl GuestMemoryPin for CountedPin {}
impl Drop for CountedPin {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

thread_local! {
    /// What a test on this thread wants to know at each pin, and what it was told.
    static AT_PIN: std::cell::RefCell<Option<Box<dyn Fn() -> bool>>> =
        const { std::cell::RefCell::new(None) };
    static SEEN: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Set by a test on this thread for a memory that takes no pin.
    static PINS_FAIL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct AlwaysPin(Arc<std::sync::atomic::AtomicUsize>);
impl GuestMemoryPinner for AlwaysPin {
    fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        if PINS_FAIL.get() {
            return None;
        }
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        AT_PIN.with(|probe| {
            if let Some(probe) = probe.borrow().as_ref() {
                SEEN.with(|seen| seen.borrow_mut().push(probe()));
            }
        });
        Some(Box::new(CountedPin(Arc::clone(&self.0))))
    }
}

/// Page mappings of the guest as `(destination, bytes, source)`.
type Mappings = Arc<std::sync::Mutex<Vec<(u64, u64, u64)>>>;

struct Guest {
    mappings: Mappings,
    /// Pins of guest memory held now.
    pins: Arc<std::sync::atomic::AtomicUsize>,
    host: Arc<ReplayTestHost>,
    dev: ComPtr<crate::device::ID3D12Device>,
    cl: ComPtr<crate::cmdlist::ID3D12GraphicsCommandList>,
    base: u64,
    _rs: ComPtr<crate::root_sig::ID3D12RootSignature>,
    _memory: Vec<u8>,
    root_signature: gantry_host_api::RootSignatureId,
}

/// What one root SRV binding lets a shader reach.
#[derive(Debug)]
struct Reach {
    buffer: BufferId,
    /// The device address bound.
    address: u64,
    /// The size bound with it: what a bounds-checked access may use.
    bound: u64,
    /// Bytes from `address` to the end of the host buffer: what a raw pointer may use before it
    /// leaves the buffer.
    room: u64,
}

/// What the page mappings say about `[va, va + size)`.
fn resolver(mappings: Mappings) -> BackingAliasResolver {
    Arc::new(move |va: u64, size: u64| {
        let mappings = mappings.lock().unwrap();
        let end = va.saturating_add(size.max(1));
        match mappings
            .iter()
            .find(|&&(dest, len, _)| va >= dest && va < dest + len)
        {
            Some(&(dest, len, source)) if end <= dest + len => BackingAlias::ContiguousBacking {
                backing_va: source + (va - dest),
            },
            Some(_) => BackingAlias::NonContiguousOrUnmapped,
            None if mappings
                .iter()
                .any(|&(dest, len, _)| va < dest + len && dest < end) =>
            {
                BackingAlias::NonContiguousOrUnmapped
            }
            None => BackingAlias::NotAliased,
        }
    })
}

impl Guest {
    /// Map `bytes` of the reservation from `at` on to the address `dest` bytes above its start.
    fn map(&self, dest: u64, at: u64, bytes: u64) {
        let (dest_va, backing_va) = (self.base + dest, self.base + at);
        self.mappings
            .lock()
            .unwrap()
            .push((dest_va, bytes, backing_va));
        self.dev
            .state
            .buffer_addrs
            .apply_page_mapping_ops(&[XboxPageMappingOp::Map {
                dest_va,
                backing_va,
                byte_len: bytes,
            }]);
    }

    fn new() -> Self {
        let mut memory = vec![0u8; REGION as usize + ALIGN];
        let base = (memory.as_mut_ptr() as usize + ALIGN - 1) & !(ALIGN - 1);
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            (base..base + REGION as usize)
                .contains(&addr)
                .then_some(GuestVirtualAllocation {
                    allocation_base: base,
                    allocation_size: REGION as usize,
                    region_base: base,
                    region_size: REGION as usize,
                    committed: true,
                    protection: 0x04,
                    is_physical: true,
                })
        });
        let host = Arc::new(ReplayTestHost::new());
        *host.import_align.lock().unwrap() = Some(ALIGN as u64);
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let pins = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mappings = Mappings::default();
        let dev = create_device_with_callbacks_and_origin_and_shader_cache(
            Arc::clone(&host_dyn),
            None,
            Some(query),
            None,
            None,
            Some(Arc::new(AlwaysPin(Arc::clone(&pins)))),
            None,
            None,
            Some(resolver(Arc::clone(&mappings))),
            DeviceOrigin::Xbox,
        );
        let cl = new_xbox_command_list_with_uma(
            Arc::clone(&host_dyn),
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            Arc::clone(&dev.state.dual_depth_uav_textures),
            Some(Arc::clone(&dev.state.uma_importer)),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("xbox cmdlist");
        let rs_id = host_dyn
            .create_root_signature(&RootSignatureDesc::new(&[RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            }]))
            .expect("root signature");
        let rs = new_root_signature(
            host_dyn,
            rs_id,
            vec![RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            }],
            Vec::new(),
        );
        let cl_ptr = cl.as_void_ptr();
        // SAFETY: an Xbox command list's first field is its vtable.
        let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };
        // SAFETY: the list and the root signature are live.
        unsafe { (xvt.set_compute_root_signature)(cl_ptr, rs.as_void_ptr()) };
        Self {
            mappings,
            pins,
            host,
            dev,
            cl,
            base: base as u64,
            _rs: rs,
            root_signature: rs_id,
            _memory: memory,
        }
    }

    /// Bind a root SRV at `at` bytes into the reservation and report what it reaches.
    fn name(&self, at: u64) -> Reach {
        let cl_ptr = self.cl.as_void_ptr();
        // SAFETY: an Xbox command list's first field is its vtable.
        let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };
        // SAFETY: the list is live and parameter 0 is an SRV.
        unsafe { (xvt.set_compute_root_shader_resource_view)(cl_ptr, 0, self.base + at) };
        let (address, bound, buffer) = {
            let rec = self.cl.state.recording.lock().unwrap();
            let &(address, bound, buffer, _) = rec
                .compute_root
                .descriptors
                .get(&0)
                .expect("the address resolved");
            (address, bound, buffer.expect("a host buffer"))
        };
        let start = self.host.buffer_address(buffer).expect("buffer address");
        let size = self.host.buffer_desc(buffer).expect("buffer desc").size;
        Reach {
            buffer,
            address,
            bound,
            room: size - (address - start),
        }
    }

    /// Dispatch, and report the root SRV the host was given.
    fn dispatch(&self) -> RootDescriptor {
        let pipeline = self
            .host
            .create_compute_pipeline(&ComputePipelineDesc::new(
                self.root_signature,
                ShaderDesc::new(
                    ShaderStage::Compute,
                    ShaderCode::Spirv(&[0x0723_0203]),
                    "main",
                ),
            ))
            .expect("compute pipeline");
        let host_dyn: Arc<dyn HostGpu> = self.host.clone();
        let pso = crate::pipeline::new_compute_pipeline(host_dyn, pipeline);
        self.host.root_descriptor_calls.lock().unwrap().clear();
        let cl_ptr = self.cl.as_void_ptr();
        // SAFETY: the list, its root signature and the pipeline are live.
        unsafe {
            cmd_set_pipeline_state(cl_ptr, pso.as_void_ptr());
            cmd_dispatch(cl_ptr, 1, 1, 1);
        }
        let calls = self.host.root_descriptor_calls.lock().unwrap();
        *calls.last().expect("a root view reached the host")
    }

    fn place(&self, at: u64, bytes: u64) -> *mut c_void {
        let desc = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: bytes,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: crate::types::DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let mut resource: *mut c_void = std::ptr::null_mut();
        // SAFETY: the device is live and every pointer argument outlives the call.
        let hr = unsafe {
            dev_xbox_create_placed_resource_x(
                self.dev.as_void_ptr(),
                (self.base + at) as usize,
                &desc as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                &IID_ID3D12RESOURCE as *const crate::com::GUID as usize,
                &mut resource as *mut *mut c_void as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, S_OK);
        resource
    }

    /// Name the placed buffer at every offset of [`NAMED`] and require consecutive device
    /// addresses in one host buffer, reaching the buffer's end.
    fn assert_whole_buffer_reachable(&self) {
        let start = self.name(PLACED_AT);
        let mut wrong = Vec::new();
        for offset in NAMED {
            let reach = self.name(PLACED_AT + offset);
            let left = PLACED_BYTES - offset;
            if reach.buffer != start.buffer
                || reach.address != start.address + offset
                || reach.bound < left
                || reach.room < left
            {
                wrong.push(format!(
                    "offset {} MiB: needs {} MiB, bound {} MiB, buffer ends after {} MiB, {}",
                    offset / MIB,
                    left / MIB,
                    reach.bound / MIB,
                    reach.room / MIB,
                    if reach.buffer == start.buffer {
                        "same buffer as the start"
                    } else {
                        "another buffer than the start"
                    }
                ));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}

#[test]
fn a_placed_buffer_longer_than_a_window_is_reachable_when_nothing_was_named_before_it() {
    let guest = Guest::new();
    guest.place(PLACED_AT, PLACED_BYTES);
    guest.assert_whole_buffer_reachable();
}

#[test]
fn a_placed_buffer_is_reachable_when_a_neighbour_was_named_before_it_was_placed() {
    let guest = Guest::new();
    // Something else in the same 16 MiB, first: it imports the window the buffer starts in.
    guest.name(0);
    guest.place(PLACED_AT, PLACED_BYTES);
    guest.assert_whole_buffer_reachable();
}

#[test]
fn a_placed_buffer_stays_reachable_after_a_neighbour_behind_it_is_named() {
    let guest = Guest::new();
    guest.name(0);
    guest.place(PLACED_AT, PLACED_BYTES);
    // Something behind the buffer, in the second window, named afterwards.
    guest.name(30 * MIB);
    guest.assert_whole_buffer_reachable();
}

/// The buffer is served by a copy of its own (a window behind it was there first), and then a
/// window over its start is imported. A binding takes the newest entry with 256 bytes left.
#[test]
fn a_placed_buffer_keeps_its_reach_after_a_neighbour_in_front_of_it_is_named() {
    let guest = Guest::new();
    guest.name(30 * MIB);
    guest.place(PLACED_AT, PLACED_BYTES);
    // Something in front of the buffer, in the first window, named afterwards.
    guest.name(0);
    guest.assert_whole_buffer_reachable();
}

/// No placed resource: the guest's data crosses a window border and only raw addresses name it.
#[test]
fn a_first_window_over_raw_memory_starts_at_the_named_address() {
    let guest = Guest::new();
    let reach = guest.name(15 * MIB);
    assert_eq!(
        reach.room,
        16 * MIB,
        "a whole window lies behind the address"
    );
}

/// A name just below the first one must not make a window of its own few pages.
#[test]
fn a_raw_window_reaches_down_when_another_one_lies_right_above() {
    let guest = Guest::new();
    let first = guest.name(20 * MIB);
    let below = guest.name(20 * MIB - ALIGN as u64);
    assert_eq!(
        below.room, ALIGN as u64,
        "it ends where the first one starts"
    );
    let lower = guest.name(12 * MIB);
    assert_eq!(
        lower.buffer, below.buffer,
        "the window below reaches down for its full size: {first:?} {below:?} {lower:?}"
    );
    assert_eq!(lower.room, 8 * MIB);
}

/// A shader may build its own buffer description from a root view's address, so the size the
/// host gets must not end at a shorter buffer placed later over the same address.
#[test]
fn a_root_view_pushes_the_rest_of_its_entry_not_of_the_newest_placed_buffer() {
    let guest = Guest::new();
    guest.place(PLACED_AT, PLACED_BYTES);
    guest.place(PLACED_AT, MIB);
    let reach = guest.name(PLACED_AT);
    let pushed = guest.dispatch();
    assert_eq!(pushed.address, reach.address);
    assert!(
        pushed.size >= PLACED_BYTES,
        "the longer buffer ends at {} MiB, pushed {} MiB",
        PLACED_BYTES / MIB,
        pushed.size / MIB
    );
    assert!(pushed.size <= reach.room, "never past the host buffer");
}

#[test]
fn a_raw_root_view_pushes_the_rest_of_its_window() {
    let guest = Guest::new();
    let reach = guest.name(15 * MIB);
    assert_eq!(guest.dispatch().size, reach.room);
}

/// There are thousands of binds a frame on several threads: one that reaches its end, or a raw
/// one into a window this thread has seen, takes no process-wide lock for the counts.
#[test]
fn naming_a_view_again_takes_no_lock_for_the_counts() {
    let guest = Guest::new();
    guest.place(PLACED_AT, PLACED_BYTES);
    let raw = 40 * MIB;
    for at in [PLACED_AT, raw] {
        guest.name(at);
        let before = crate::short_views::LOCKS.get();
        for _ in 0..64 {
            guest.name(at);
        }
        // Other tests move the frame and import windows, which costs a few.
        let taken = crate::short_views::LOCKS.get() - before;
        assert!(taken < 32, "{taken} locks for 64 binds at {} MiB", at / MIB);
    }
}

/// No window can hold what the placed buffer claims: the view is bound to what there is.
#[test]
fn a_view_that_cannot_reach_the_end_of_its_placed_buffer_is_still_bound() {
    let guest = Guest::new();
    guest
        .dev
        .state
        .buffer_addrs
        .insert_placed_extent(guest.base + REGION - 8 * MIB, PLACED_BYTES)
        .expect("a placed extent");
    let reach = guest.name(REGION - 8 * MIB);
    assert_eq!(reach.room, 8 * MIB);
}

/// A window that is there already stays as it is: it cannot grow while views use it. Nothing says
/// how long the data is, so this needs one consecutive address range per guest reservation.
#[test]
#[ignore = "open: needs one consecutive address range per guest reservation"]
fn an_address_near_the_end_of_a_window_reaches_past_the_window() {
    let guest = Guest::new();
    guest.name(0);
    let reach = guest.name(15 * MIB);
    assert!(
        reach.room >= 3 * MIB,
        "1 MiB before the border the buffer ends after {} KiB",
        reach.room / 1024
    );
}
