//! Which structure address acceleration structure builder passes are dispatched with
//! (`NYXIA_RT_DIAG_VALIDATE=1`).
//!
//! Builder passes read the header of the structure they build through a 64-bit address in their
//! first two root constant dwords, and test it for zero in none of the shaders examined. A
//! dispatch whose address is zero or unmapped therefore misses its reads. "Builder pass" is the
//! existing `rt_va_builder` class: a compute pipeline with translated guest addresses that is not
//! a software traversal, so other passes of that class are counted too.
//!
//! Lines are local logs; unlike most diagnostics here they carry the guest address.

use std::cell::Cell;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::root_sig::RootParamMeta;

use super::ID3D12GraphicsCommandList;
use super::recording::Recording;

/// Distinct cases printed.
const MAX_CASES: usize = 32;
/// Root constant dwords kept for one line.
const MAX_DWORDS: usize = 16;
/// Shortest time between two totals lines.
const TOTALS_INTERVAL: Duration = Duration::from_secs(10);

/// What the address in the first two root constant dwords points at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AddressState {
    Zero,
    /// A registered GPU buffer.
    Buffer,
    /// Committed guest memory that no registered buffer covers.
    Guest,
    Unmapped,
}

impl AddressState {
    const fn name(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Buffer => "buffer",
            Self::Guest => "guest",
            Self::Unmapped => "unmapped",
        }
    }

    const fn misses(self) -> bool {
        matches!(self, Self::Zero | Self::Unmapped)
    }
}

/// How a dispatch was issued, which says where its root constants can have come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DispatchSource {
    Direct,
    /// `ExecuteIndirect` expanded on the CPU: the argument buffer, with any root constants in it,
    /// was read while the list was recorded, so before anything on the GPU had written it.
    CpuReadArguments,
    /// `ExecuteIndirect` handed to the GPU: only the group counts come from the buffer.
    Indirect,
}

impl DispatchSource {
    const fn name(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::CpuReadArguments => "cpu_read_arguments",
            Self::Indirect => "indirect",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Case {
    shader: [u8; 32],
    state: AddressState,
    source: DispatchSource,
    /// The dwords after the address, for a case that misses; they hold the pass's selector.
    rest: Vec<u32>,
}

#[derive(Debug)]
pub(crate) struct BuilderCases {
    cases: Vec<Case>,
    dispatches: u64,
    /// Indexed by [`AddressState`].
    by_state: [u64; 4],
    cpu_read_arguments: u64,
    totals_printed: Option<(Instant, u64)>,
}

impl BuilderCases {
    pub(crate) const fn new() -> Self {
        Self {
            cases: Vec::new(),
            dispatches: 0,
            by_state: [0; 4],
            cpu_read_arguments: 0,
            totals_printed: None,
        }
    }

    /// Count one dispatch; the line to print when it is a case not seen before.
    pub(crate) fn note(
        &mut self,
        shader: [u8; 32],
        dwords: &[u32],
        state: AddressState,
        source: DispatchSource,
        groups: Option<[u32; 3]>,
    ) -> Option<String> {
        self.dispatches += 1;
        self.by_state[state as usize] += 1;
        self.cpu_read_arguments += u64::from(source == DispatchSource::CpuReadArguments);
        let case = Case {
            shader,
            state,
            source,
            rest: if state.misses() {
                dwords.iter().skip(2).take(MAX_DWORDS).copied().collect()
            } else {
                Vec::new()
            },
        };
        if self.cases.len() >= MAX_CASES || self.cases.contains(&case) {
            return None;
        }
        self.cases.push(case);
        let low = dwords.first().copied().unwrap_or(0);
        let high = dwords.get(1).copied().unwrap_or(0);
        let constants: Vec<String> = dwords
            .iter()
            .take(MAX_DWORDS)
            .map(|d| format!("0x{d:08x}"))
            .collect();
        let groups = groups.map_or_else(|| "gpu".to_owned(), |[x, y, z]| format!("{x},{y},{z}"));
        Some(format!(
            "[nyxia-rt-validate] builder_dispatch case={} shader={} source={} groups={groups} address=0x{:016x} address_state={} constants=[{}]",
            self.cases.len() - 1,
            crate::rt_control::format_pso_hash_prefix(shader),
            source.name(),
            u64::from(high) << 32 | u64::from(low),
            state.name(),
            constants.join(","),
        ))
    }

    /// The totals line, when the count moved and the last one is old enough (or `force`).
    pub(crate) fn totals(&mut self, force: bool) -> Option<String> {
        if self.dispatches == 0 {
            return None;
        }
        if !force
            && self.totals_printed.is_some_and(|(at, count)| {
                count == self.dispatches || at.elapsed() < TOTALS_INTERVAL
            })
        {
            return None;
        }
        self.totals_printed = Some((Instant::now(), self.dispatches));
        let [zero, buffer, guest, unmapped] = self.by_state;
        Some(format!(
            "[nyxia-rt-validate] builder_dispatch_totals dispatches={} zero={zero} unmapped={unmapped} buffer={buffer} guest={guest} cpu_read_arguments={} cases={}",
            self.dispatches,
            self.cpu_read_arguments,
            self.cases.len(),
        ))
    }
}

static CASES: Mutex<BuilderCases> = Mutex::new(BuilderCases::new());

thread_local! {
    static EXPANDING_ON_CPU: Cell<bool> = const { Cell::new(false) };
}

/// Marks the dispatches this thread records as expanded from arguments read on the CPU, until
/// dropped.
pub(super) struct ExpandingOnCpu;

impl ExpandingOnCpu {
    pub(super) fn new() -> Self {
        EXPANDING_ON_CPU.set(true);
        Self
    }
}

impl Drop for ExpandingOnCpu {
    fn drop(&mut self) {
        EXPANDING_ON_CPU.set(false);
    }
}

/// The source of a dispatch recorded through `Dispatch`.
pub(super) fn recorded_dispatch_source() -> DispatchSource {
    if EXPANDING_ON_CPU.get() {
        DispatchSource::CpuReadArguments
    } else {
        DispatchSource::Direct
    }
}

fn cases() -> MutexGuard<'static, BuilderCases> {
    CASES.lock().unwrap_or_else(|p| p.into_inner())
}

/// Print the totals when the device is lost.
pub(crate) fn print_builder_totals() {
    if let Some(line) = cases().totals(true) {
        eprintln!("{line}");
    }
}

/// Count a compute dispatch that is about to be recorded, if it is a builder pass and
/// `NYXIA_RT_DIAG_VALIDATE=1`. `groups` is `None` when the GPU reads them.
pub(super) fn note_builder_dispatch(
    obj: &ID3D12GraphicsCommandList,
    rec: &Recording,
    source: DispatchSource,
    groups: Option<[u32; 3]>,
) {
    if !obj.state.rt_control.diag_validate_enabled()
        || !rec.compute_pso_uses_va_translated_bda
        || rec.compute_pso_uses_bvh_software_traversal
    {
        return;
    }
    let mut dwords = Vec::new();
    for (index, meta) in rec.compute_root.params.iter().enumerate() {
        if let RootParamMeta::Constants { dword_count, .. } = meta {
            let set = rec.compute_root.constants.get(&(index as u32));
            dwords.extend(
                (0..*dword_count as usize)
                    .map(|i| set.and_then(|words| words.get(i)).copied().unwrap_or(0)),
            );
        }
    }
    if dwords.len() < 2 {
        return;
    }
    let address = u64::from(dwords[1]) << 32 | u64::from(dwords[0]);
    let addrs = &obj.state.buffer_addrs;
    let state = if address == 0 {
        AddressState::Zero
    } else if addrs.resolve(address).is_some() || addrs.resolve_uma_slab_for_va(address).is_some() {
        AddressState::Buffer
    } else if usize::try_from(address).ok().is_some_and(|address| {
        obj.state
            .virtual_allocation_query()
            .and_then(|query| query(address))
            .is_some_and(|region| region.committed)
    }) {
        AddressState::Guest
    } else {
        AddressState::Unmapped
    };
    let (case, totals) = {
        let mut cases = cases();
        let case = cases.note(
            rec.compute_pso_shader_digest.unwrap_or([0; 32]),
            &dwords,
            state,
            source,
            groups,
        );
        (case, cases.totals(false))
    };
    for line in [case, totals].into_iter().flatten() {
        eprintln!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_address_is_listed_once_per_selector_and_every_dispatch_is_counted() {
        let mut cases = BuilderCases::new();
        let shader = [0xab; 32];
        let direct = DispatchSource::Direct;
        let line = cases
            .note(
                shader,
                &[0, 0, 7, u32::MAX],
                AddressState::Zero,
                direct,
                Some([4, 1, 1]),
            )
            .expect("first case");
        assert!(line.starts_with("[nyxia-rt-validate] builder_dispatch case=0 shader="));
        assert!(line.contains(" source=direct groups=4,1,1 address=0x0000000000000000 "));
        assert!(line.ends_with(
            "address_state=zero constants=[0x00000000,0x00000000,0x00000007,0xffffffff]"
        ));
        // The same case again is only counted.
        assert!(
            cases
                .note(
                    shader,
                    &[0, 0, 7, u32::MAX],
                    AddressState::Zero,
                    direct,
                    None
                )
                .is_none()
        );
        // Another selector is another case.
        assert!(
            cases
                .note(
                    shader,
                    &[0, 0, 7, 0],
                    AddressState::Zero,
                    DispatchSource::CpuReadArguments,
                    None
                )
                .is_some_and(|l| l.contains(" source=cpu_read_arguments groups=gpu "))
        );
        // A mapped address is one case however its other constants change.
        let mapped = [0x1000, 2, 1, 2];
        assert!(
            cases
                .note(shader, &mapped, AddressState::Buffer, direct, None)
                .is_some_and(|l| l.contains("address=0x0000000200001000 address_state=buffer"))
        );
        assert!(
            cases
                .note(
                    shader,
                    &[0x2000, 2, 9, 9],
                    AddressState::Buffer,
                    direct,
                    None
                )
                .is_none()
        );
        assert_eq!(
            cases.totals(true).as_deref(),
            Some(
                "[nyxia-rt-validate] builder_dispatch_totals dispatches=5 zero=3 unmapped=0 buffer=2 guest=0 cpu_read_arguments=1 cases=3"
            )
        );
        assert!(cases.totals(false).is_none(), "nothing new to say");
    }

    #[test]
    fn the_case_list_is_bounded() {
        let mut cases = BuilderCases::new();
        let printed = (0..100)
            .filter(|&i| {
                cases
                    .note(
                        [1; 32],
                        &[0, 0, i],
                        AddressState::Zero,
                        DispatchSource::Direct,
                        None,
                    )
                    .is_some()
            })
            .count();
        assert_eq!(printed, MAX_CASES);
        assert!(cases.totals(true).is_some_and(|l| l.contains("zero=100")));
    }
}
