//! Opt-in private diagnostics for the Xbox command-list slots whose meaning is unknown, 75 and
//! 101: what the arguments of their first calls point at, and the calls around them.
//!
//! Enabled by `NYXIA_TRACE_XBOX_SLOTS` alone: ordinary tracing never reads behind opaque
//! arguments, and this does. The output is guest data and goes to stderr only, never into a
//! counter or a summary.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{LazyLock, Mutex, OnceLock};

use super::super::recording::Recording;
use super::super::{ID3D12GraphicsCommandList, is_active_cmdlist};

/// The slots whose calls are described.
const PROBED_SLOTS: [u32; 2] = [75, 101];
/// Calls described per probed slot.
const CALLS_PER_SLOT: u32 = 8;
/// Neighbouring calls shown on each side of a described call.
const CONTEXT: usize = 4;
/// Most slot calls remembered for one command list.
const MAX_MARKS: usize = 4096;
/// Most bytes shown behind a pointer argument.
const SHOWN_BYTES: usize = 32;

/// One extension-slot call of a command list.
#[derive(Clone, Copy)]
struct Mark {
    /// Operations recorded before the call.
    op_index: usize,
    slot: u32,
    /// The call number, for a call that is described.
    described: Option<u32>,
}

/// The calls seen so far.
#[derive(Default)]
pub(in crate::cmdlist) struct Probe {
    described: [u32; 2],
    marks: HashMap<usize, Vec<Mark>>,
}

impl Probe {
    /// Note one slot call of `list`. Returns its number if the call is to be described.
    pub(in crate::cmdlist) fn note(
        &mut self,
        list: usize,
        slot: u32,
        op_index: usize,
    ) -> Option<u32> {
        // With every call described, only lists still waiting for their context matter.
        if self.described.iter().all(|&n| n >= CALLS_PER_SLOT) && !self.marks.contains_key(&list) {
            return None;
        }
        let described = PROBED_SLOTS
            .iter()
            .position(|&probed| probed == slot)
            .filter(|&at| self.described[at] < CALLS_PER_SLOT)
            .map(|at| {
                self.described[at] += 1;
                self.described[at]
            });
        let marks = self.marks.entry(list).or_default();
        if marks.len() < MAX_MARKS {
            marks.push(Mark {
                op_index,
                slot,
                described,
            });
        }
        described
    }

    /// The lines that place each described call of `list` among its neighbours, then forget the
    /// list. `ops` are the names of its recorded operations.
    pub(in crate::cmdlist) fn close(&mut self, list: usize, ops: &[&str]) -> Vec<String> {
        let Some(marks) = self.marks.remove(&list) else {
            return Vec::new();
        };
        // Slot calls and recorded operations in the order they were made.
        let mut calls: Vec<(String, Option<(u32, u32)>)> = Vec::new();
        let mut marks = marks.into_iter().peekable();
        for index in 0..=ops.len() {
            while let Some(mark) = marks.next_if(|mark| mark.op_index <= index) {
                calls.push((
                    format!("slot{}", mark.slot),
                    mark.described.map(|call| (mark.slot, call)),
                ));
            }
            if let Some(op) = ops.get(index) {
                calls.push(((*op).to_owned(), None));
            }
        }
        let names = |range: &[(String, Option<(u32, u32)>)]| {
            range
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>()
                .join(",")
        };
        calls
            .iter()
            .enumerate()
            .filter_map(|(at, (_, described))| {
                let (slot, call) = (*described)?;
                let before = &calls[at.saturating_sub(CONTEXT)..at];
                let after = &calls[at + 1..calls.len().min(at + 1 + CONTEXT)];
                Some(format!(
                    "[nyxia-d3d12] ext_slot_probe_context slot={slot} call={call} before=[{}] after=[{}]",
                    names(before),
                    names(after)
                ))
            })
            .collect()
    }
}

static PROBE: LazyLock<Mutex<Probe>> = LazyLock::new(Mutex::default);

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("NYXIA_TRACE_XBOX_SLOTS").is_some())
}

/// Note one extension-slot call. The caller must not hold the list's recording lock.
pub(super) fn on_slot_call(slot: u32, this: *mut c_void, args: [usize; 3]) {
    if !enabled() || !is_active_cmdlist(this) {
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    let op_index = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .replay_op_len();
    let described =
        PROBE
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .note(this.addr(), slot, op_index);
    if let Some(call) = described {
        let [a1, a2, a3] = args.map(describe_argument);
        eprintln!(
            "[nyxia-d3d12] ext_slot_probe slot={slot} call={call} list={:#x} a1={a1} a2={a2} a3={a3}",
            this.addr()
        );
    }
}

/// Print where the described calls of a closing list fall among its other calls.
pub(in crate::cmdlist) fn on_close(this: *mut c_void, rec: &Recording) {
    if !enabled() {
        return;
    }
    let ops: Vec<&str> = rec
        .segments
        .iter()
        .flat_map(|segment| segment.replay_ops.iter())
        .map(|op| op.op_name())
        .collect();
    let lines = PROBE
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .close(this.addr(), &ops);
    for line in lines {
        eprintln!("{line}");
    }
}

/// What an argument register holds, without its value unless that is a small number.
pub(in crate::cmdlist) fn argument_shape(value: usize) -> String {
    if value == 0 {
        "null".to_owned()
    } else if is_active_cmdlist(value as *const c_void) {
        "command_list".to_owned()
    } else if value < 0x1_0000 {
        format!("small:{value}")
    } else if pointer_kind(value).is_some() {
        "readable_pointer".to_owned()
    } else {
        "other".to_owned()
    }
}

/// An argument register: an integer, or where a pointer leads and the first dwords there.
pub(in crate::cmdlist) fn describe_argument(value: usize) -> String {
    let Some(kind) = pointer_kind(value) else {
        return format!("int:{value:#x}");
    };
    // Code is not shown: what an instruction stream holds says nothing about the argument.
    if kind == "code" {
        return format!("code:{value:#x}");
    }
    let mut bytes = [0u8; SHOWN_BYTES];
    // A shorter read succeeds at the end of a mapping.
    let shown = [SHOWN_BYTES, 16, 4]
        .into_iter()
        .find(|&len| read_memory(value, &mut bytes[..len]))
        .unwrap_or(0);
    let words: Vec<String> = bytes[..shown]
        .chunks_exact(4)
        .map(|word| {
            format!(
                "{:#x}",
                u32::from_le_bytes([word[0], word[1], word[2], word[3]])
            )
        })
        .collect();
    format!("{kind}:{value:#x}[{}]", words.join(","))
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod platform {
    use std::ffi::c_void;

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_IMAGE: u32 = 0x0100_0000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_GUARD: u32 = 0x100;
    const PAGE_ANY_EXECUTE: u32 = 0xF0;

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

    const _: () = assert!(size_of::<MemoryBasicInformation>() == 48);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualQuery(addr: *const c_void, out: *mut MemoryBasicInformation, len: usize)
        -> usize;
        fn GetCurrentProcess() -> *mut c_void;
        fn ReadProcessMemory(
            process: *mut c_void,
            base: *const c_void,
            out: *mut c_void,
            size: usize,
            read: *mut usize,
        ) -> i32;
    }

    /// `code`, `image_data` or `heap` for a readable address, `None` for anything else.
    pub(super) fn pointer_kind(value: usize) -> Option<&'static str> {
        // SAFETY: An all-zero `MemoryBasicInformation` is valid.
        let mut info: MemoryBasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: `info` is writable storage of the size passed; the address is only looked up.
        let written = unsafe {
            VirtualQuery(
                value as *const c_void,
                &mut info,
                size_of::<MemoryBasicInformation>(),
            )
        };
        if written < size_of::<MemoryBasicInformation>()
            || info.state != MEM_COMMIT
            || info.protect & (PAGE_NOACCESS | PAGE_GUARD) != 0
        {
            return None;
        }
        Some(if info.protect & PAGE_ANY_EXECUTE != 0 {
            "code"
        } else if info.type_ == MEM_IMAGE {
            "image_data"
        } else {
            "heap"
        })
    }

    /// Copy this process's memory at `value` into `out`, failing instead of faulting.
    pub(super) fn read_memory(value: usize, out: &mut [u8]) -> bool {
        let mut read = 0usize;
        // SAFETY: `out` is writable for its length, and `ReadProcessMemory` reports an
        // unreadable source instead of faulting.
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                value as *const c_void,
                out.as_mut_ptr().cast(),
                out.len(),
                &mut read,
            )
        };
        ok != 0 && read == out.len()
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
mod platform {
    pub(super) fn pointer_kind(_value: usize) -> Option<&'static str> {
        None
    }

    pub(super) fn read_memory(_value: usize, _out: &mut [u8]) -> bool {
        false
    }
}

use platform::{pointer_kind, read_memory};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_eight_calls_of_a_probed_slot_are_described() {
        let mut probe = Probe::default();
        for call in 1..=8 {
            assert_eq!(probe.note(1, 75, 0), Some(call));
        }
        assert_eq!(probe.note(1, 75, 0), None);
        assert_eq!(probe.note(1, 142, 0), None, "an unprobed slot");
        assert_eq!(
            probe.note(1, 101, 0),
            Some(1),
            "each slot has its own count"
        );
        for _ in 0..7 {
            probe.note(1, 101, 0);
        }
        // Everything is described: a list without marks is no longer tracked.
        assert_eq!(probe.note(2, 142, 0), None);
        assert!(probe.close(2, &["Dispatch"]).is_empty());
    }

    #[test]
    fn a_described_call_is_shown_between_its_neighbours() {
        let mut probe = Probe::default();
        probe.note(1, 126, 1);
        probe.note(1, 75, 1);
        probe.note(1, 142, 2);
        assert_eq!(
            probe.close(1, &["SetPipelineState", "DrawInstanced", "Dispatch"]),
            ["[nyxia-d3d12] ext_slot_probe_context slot=75 call=1 \
                 before=[SetPipelineState,slot126] after=[DrawInstanced,slot142,Dispatch]"]
        );
        assert!(probe.close(1, &[]).is_empty(), "the list is forgotten");
    }

    #[test]
    fn an_argument_is_an_integer_or_a_readable_pointer() {
        assert_eq!(describe_argument(0), "int:0x0");
        assert_eq!(describe_argument(0x5c), "int:0x5c");
        assert_eq!(
            describe_argument(usize::MAX),
            format!("int:{:#x}", usize::MAX)
        );
        if cfg!(all(windows, target_arch = "x86_64")) {
            let words = vec![1u32, 2, 3, 4, 5, 6, 7, 8, 9];
            let address = words.as_ptr().addr();
            assert_eq!(
                describe_argument(address),
                format!("heap:{address:#x}[0x1,0x2,0x3,0x4,0x5,0x6,0x7,0x8]")
            );
            let code = an_argument_is_an_integer_or_a_readable_pointer as fn() as usize;
            assert_eq!(describe_argument(code), format!("code:{code:#x}"));
        }
    }
}
