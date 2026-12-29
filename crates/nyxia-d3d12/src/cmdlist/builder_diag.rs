//! Which structure address acceleration structure builder passes are dispatched with
//! (`NYXIA_RT_DIAG_VALIDATE=1`).
//!
//! The builder passes examined read through a 64-bit address in their first two root constant
//! dwords, the larger ones through a second one in the next two, and none tests either for zero.
//! A dispatch with such an address zero or unmapped therefore misses its reads. "Builder pass" is
//! the existing `rt_va_builder` class: a compute pipeline with translated guest addresses that is
//! not a software traversal, so other passes of that class are counted too, and their constants
//! need not be addresses at all.
//!
//! Dispatches are counted as they are recorded, whether or not their list is ever submitted;
//! none is counted once a requested exit has stopped submissions.
//!
//! Lines are local logs; unlike most diagnostics here they carry the guest address.

use std::cell::Cell;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::root_sig::RootParamMeta;

use super::ID3D12GraphicsCommandList;
use super::recording::Recording;

/// Distinct missing cases printed, in all and for one shader.
const MAX_CASES: usize = 32;
const MAX_CASES_PER_SHADER: usize = 4;
/// Root constant dwords from which a second address is read after the first.
const DWORDS_WITH_SECOND_ADDRESS: usize = 8;
/// Root constant dwords kept for one line.
const MAX_DWORDS: usize = 16;
/// Shortest time between two totals lines.
const TOTALS_INTERVAL: Duration = Duration::from_secs(10);

/// What an address in two root constant dwords points at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AddressState {
    Zero,
    /// A registered GPU buffer.
    Buffer,
    /// Committed guest memory that no registered buffer covers.
    Guest,
    Unmapped,
    /// Below the first 64 KiB or above 48 bits: the two dwords are something else.
    NotAnAddress,
}

impl AddressState {
    const fn name(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Buffer => "buffer",
            Self::Guest => "guest",
            Self::Unmapped => "unmapped",
            Self::NotAnAddress => "not_an_address",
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
    states: [Option<AddressState>; 2],
    source: DispatchSource,
    /// The dwords after the addresses; they hold the pass's selector.
    rest: Vec<u32>,
}

/// The address in dwords `at` and `at + 1`.
fn address_at(dwords: &[u32], at: usize) -> u64 {
    let word = |i: usize| u64::from(dwords.get(i).copied().unwrap_or(0));
    word(at + 1) << 32 | word(at)
}

/// The addresses of a pass with `dwords` root constants: one, or two for the larger passes.
fn addresses(dwords: &[u32]) -> [Option<u64>; 2] {
    [
        Some(address_at(dwords, 0)),
        (dwords.len() >= DWORDS_WITH_SECOND_ADDRESS).then(|| address_at(dwords, 2)),
    ]
}

#[derive(Debug)]
pub(crate) struct BuilderCases {
    cases: Vec<Case>,
    dispatches: u64,
    missing: u64,
    /// The first address, indexed by [`AddressState`].
    by_state: [u64; 5],
    cpu_read_arguments: u64,
    totals_printed: Option<(Instant, u64)>,
}

impl BuilderCases {
    pub(crate) const fn new() -> Self {
        Self {
            cases: Vec::new(),
            dispatches: 0,
            missing: 0,
            by_state: [0; 5],
            cpu_read_arguments: 0,
            totals_printed: None,
        }
    }

    /// Count one dispatch; the line to print when it misses and is a case not seen before.
    /// `states` are those of [`addresses`].
    pub(crate) fn note(
        &mut self,
        shader: [u8; 32],
        dwords: &[u32],
        states: [Option<AddressState>; 2],
        source: DispatchSource,
        groups: Option<[u32; 3]>,
    ) -> Option<String> {
        self.dispatches += 1;
        if let Some(first) = states[0] {
            self.by_state[first as usize] += 1;
        }
        self.cpu_read_arguments += u64::from(source == DispatchSource::CpuReadArguments);
        if !states.iter().flatten().any(|s| s.misses()) {
            return None;
        }
        self.missing += 1;
        let address_dwords = 2 * states.iter().flatten().count();
        let case = Case {
            shader,
            states,
            source,
            rest: dwords
                .iter()
                .skip(address_dwords)
                .take(MAX_DWORDS)
                .copied()
                .collect(),
        };
        let of_shader = self.cases.iter().filter(|c| c.shader == shader).count();
        if self.cases.len() >= MAX_CASES
            || of_shader >= MAX_CASES_PER_SHADER
            || self.cases.contains(&case)
        {
            return None;
        }
        self.cases.push(case);
        let found: Vec<String> = addresses(dwords)
            .into_iter()
            .zip(states)
            .zip(["address", "second_address"])
            .filter_map(|((address, state), name)| {
                Some(format!(
                    "{name}=0x{:016x} {name}_state={}",
                    address?,
                    state?.name()
                ))
            })
            .collect();
        let constants: Vec<String> = dwords
            .iter()
            .take(MAX_DWORDS)
            .map(|d| format!("0x{d:08x}"))
            .collect();
        let groups = groups.map_or_else(|| "gpu".to_owned(), |[x, y, z]| format!("{x},{y},{z}"));
        Some(format!(
            "[nyxia-rt-validate] builder_dispatch case={} shader={} source={} groups={groups} {} constants=[{}]",
            self.cases.len() - 1,
            crate::rt_control::format_pso_hash_prefix(shader),
            source.name(),
            found.join(" "),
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
        let [zero, buffer, guest, unmapped, other] = self.by_state;
        Some(format!(
            "[nyxia-rt-validate] builder_dispatch_totals recorded={} missing={} first_address_zero={zero} unmapped={unmapped} buffer={buffer} guest={guest} not_an_address={other} cpu_read_arguments={} cases={}",
            self.dispatches,
            self.missing,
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

fn address_state(obj: &ID3D12GraphicsCommandList, address: u64) -> AddressState {
    let addrs = &obj.state.buffer_addrs;
    if address == 0 {
        AddressState::Zero
    } else if !(0x1_0000..1 << 48).contains(&address) {
        AddressState::NotAnAddress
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
    }
}

/// Count a compute dispatch that is being recorded, if it is a builder pass and
/// `NYXIA_RT_DIAG_VALIDATE=1`. `groups` is `None` when the GPU reads them.
pub(super) fn note_builder_dispatch(
    obj: &ID3D12GraphicsCommandList,
    rec: &Recording,
    source: DispatchSource,
    groups: Option<[u32; 3]>,
) {
    if !obj.state.rt_control.diag_validate_enabled()
        || crate::exports::current_context_is_quiet_exit()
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
    let states = addresses(&dwords).map(|address| address.map(|a| address_state(obj, a)));
    let (case, totals) = {
        let mut cases = cases();
        let case = cases.note(
            rec.compute_pso_shader_digest.unwrap_or([0; 32]),
            &dwords,
            states,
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

    const ZERO: [Option<AddressState>; 2] = [Some(AddressState::Zero), None];
    const BUFFER: [Option<AddressState>; 2] = [Some(AddressState::Buffer), None];

    #[test]
    fn a_missing_address_is_listed_once_per_selector_and_every_dispatch_is_counted() {
        let mut cases = BuilderCases::new();
        let shader = [0xab; 32];
        let direct = DispatchSource::Direct;
        let line = cases
            .note(shader, &[0, 0, 7, u32::MAX], ZERO, direct, Some([4, 1, 1]))
            .expect("first case");
        assert!(line.starts_with("[nyxia-rt-validate] builder_dispatch case=0 shader="));
        assert!(line.contains(" source=direct groups=4,1,1 address=0x0000000000000000 "));
        assert!(line.ends_with(
            "address_state=zero constants=[0x00000000,0x00000000,0x00000007,0xffffffff]"
        ));
        // The same case again is only counted.
        assert!(
            cases
                .note(shader, &[0, 0, 7, u32::MAX], ZERO, direct, None)
                .is_none()
        );
        // Another selector is another case.
        assert!(
            cases
                .note(
                    shader,
                    &[0, 0, 7, 0],
                    ZERO,
                    DispatchSource::CpuReadArguments,
                    None
                )
                .is_some_and(|l| l.contains(" source=cpu_read_arguments groups=gpu "))
        );
        // A mapped address is counted and takes no case.
        assert!(
            cases
                .note(shader, &[0x1000, 2, 1, 2], BUFFER, direct, None)
                .is_none()
        );
        assert_eq!(
            cases.totals(true).as_deref(),
            Some(
                "[nyxia-rt-validate] builder_dispatch_totals recorded=4 missing=3 first_address_zero=3 unmapped=0 buffer=1 guest=0 not_an_address=0 cpu_read_arguments=1 cases=2"
            )
        );
        assert!(cases.totals(false).is_none(), "nothing new to say");
    }

    #[test]
    fn a_missing_second_address_is_listed() {
        let dwords = [0x1000, 2, 0, 0, 5, 0, 0, 1];
        assert_eq!(addresses(&dwords), [Some(0x2_0000_1000), Some(0)]);
        assert_eq!(addresses(&dwords[..4]), [Some(0x2_0000_1000), None]);
        let states = [Some(AddressState::Buffer), Some(AddressState::Zero)];
        let line = BuilderCases::new()
            .note([2; 32], &dwords, states, DispatchSource::Direct, None)
            .expect("the second address misses");
        assert!(line.contains(
            " address=0x0000000200001000 address_state=buffer second_address=0x0000000000000000 second_address_state=zero "
        ));
    }

    #[test]
    fn the_case_list_is_bounded_in_all_and_per_shader() {
        let mut cases = BuilderCases::new();
        let mut printed = |shader: u8, selector: u32| {
            cases
                .note(
                    [shader; 32],
                    &[0, 0, selector],
                    ZERO,
                    DispatchSource::Direct,
                    None,
                )
                .is_some()
        };
        assert_eq!(
            (0..100).filter(|&i| printed(1, i)).count(),
            MAX_CASES_PER_SHADER
        );
        let others = (2..100).filter(|&shader| printed(shader, 0)).count();
        assert_eq!(others, MAX_CASES - MAX_CASES_PER_SHADER);
    }
}
