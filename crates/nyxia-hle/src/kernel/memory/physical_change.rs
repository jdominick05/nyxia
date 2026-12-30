//! Maps and unmaps in `MEM_PHYSICAL` reservations, carried out all together or not at all.

use std::sync::Arc;
use std::time::Duration;

use nyxia_os::pin_retry::{PinRetry, retry_over_pins};
use nyxia_os::{ALLOCATION_GRANULARITY, PhysicalMapping, VirtualRegion};

use crate::kernel::{
    ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, KernelContext, PAGE_READWRITE,
    set_last_error,
};

use super::allocation::{GuestAllocation, PageState};
use super::helpers::win32_to_memory_protection;
use super::pins::PinOverlap;
use super::state::VirtualMemoryState;

/// How long a map or unmap call of the title waits for pins. Failing such a call ends the title,
/// so it is longer than the wait of a queue's page mapping update.
const PIN_WAIT: PinRetry = PinRetry {
    max_attempts: usize::MAX,
    yield_attempts: 64,
    max_wait: Duration::from_secs(2),
};

/// New contents for `[addr, addr + len)`.
pub(crate) struct PhysicalChange {
    pub(crate) addr: usize,
    pub(crate) len: usize,
    /// Views to map, `va_offset` relative to `addr`; a page without one is unmapped.
    pub(crate) runs: Vec<PhysicalMapping>,
}

/// The check that refused a change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Check {
    /// Not 64 KiB aligned, empty or overflowing.
    BadRange,
    NotReserved,
    NotPhysical,
    Placeholder,
    /// A GPU import is still on the range.
    ImportPin,
    /// A host read or write is still on the range.
    HostPin,
    NoHostReservation,
    /// The operating system refused, with its error code, or 0 when it gave none.
    Host(i32),
}

impl Check {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::BadRange => "bad_range",
            Self::NotReserved => "not_reserved",
            Self::NotPhysical => "not_physical",
            Self::Placeholder => "placeholder",
            Self::ImportPin => "import_pin",
            Self::HostPin => "host_pin",
            Self::NoHostReservation => "no_host_reservation",
            Self::Host(_) => "host_refused",
        }
    }

    pub(crate) fn os_code(self) -> i32 {
        match self {
            Self::Host(code) => code,
            _ => 0,
        }
    }

    fn is_pin(self) -> bool {
        matches!(self, Self::ImportPin | Self::HostPin)
    }
}

/// Why nothing was changed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Refused {
    pub(crate) check: Check,
    /// First address of the part that the check refused.
    pub(crate) addr: usize,
    /// Imports over the ranges that their owners were asked to let go.
    pub(crate) imports: usize,
    pub(crate) retries: usize,
}

impl Refused {
    /// For the warning of the call that failed.
    pub(crate) fn report(&self) -> String {
        format!(
            "check={} os={} at=0x{:x} imports={} retries={}",
            self.check.name(),
            self.check.os_code(),
            self.addr,
            self.imports,
            self.retries
        )
    }
}

/// The part of a change that lies in one allocation.
struct Piece {
    alloc_base: usize,
    addr: usize,
    len: usize,
    host: VirtualRegion,
    host_offset: usize,
    /// `va_offset` relative to `addr`.
    runs: Vec<PhysicalMapping>,
}

/// The views of `runs` inside `[start, end)`, both relative to the same origin, with `va_offset`
/// relative to `start`.
fn clip<'a>(
    runs: impl Iterator<Item = (usize, usize, &'a PhysicalMapping)>,
    start: usize,
    end: usize,
) -> Vec<PhysicalMapping> {
    runs.filter_map(|(at, len, run)| {
        let from = at.max(start);
        let to = at.saturating_add(len).min(end);
        (from < to).then(|| PhysicalMapping {
            va_offset: from - start,
            len: to - from,
            section: Arc::clone(&run.section),
            section_offset: run.section_offset + (from - at) as u64,
        })
    })
    .collect()
}

/// What is mapped in `[rel, rel + len)` of `alloc` now.
fn mapped_now(alloc: &GuestAllocation, rel: usize, len: usize) -> Vec<PhysicalMapping> {
    let end = rel + len;
    let first = alloc
        .physical_runs
        .range(..=rel)
        .next_back()
        .map_or(rel, |(&at, _)| at);
    let views: Vec<(usize, usize, PhysicalMapping)> = alloc
        .physical_runs
        .range(first..end)
        .map(|(&at, run)| {
            let view = PhysicalMapping {
                va_offset: 0,
                len: run.len,
                section: Arc::clone(&run.section),
                section_offset: run.section_offset,
            };
            (at, run.len, view)
        })
        .collect();
    clip(
        views.iter().map(|(at, len, view)| (*at, *len, view)),
        rel,
        end,
    )
}

/// Split the changes where one reservation ends and the next begins, and check every part.
fn pieces(
    state: &VirtualMemoryState,
    changes: &[PhysicalChange],
) -> Result<Vec<Piece>, (Check, usize)> {
    let mut out = Vec::with_capacity(changes.len());
    for change in changes {
        let &PhysicalChange { addr, len, .. } = change;
        let aligned = |value: usize| value.is_multiple_of(ALLOCATION_GRANULARITY);
        let end = addr
            .checked_add(len)
            .filter(|_| addr != 0 && len != 0 && aligned(addr) && aligned(len))
            .ok_or((Check::BadRange, addr))?;
        let mut cursor = addr;
        while cursor < end {
            let alloc = state
                .find_containing(cursor, ALLOCATION_GRANULARITY)
                .ok_or((Check::NotReserved, cursor))?;
            if !alloc.is_physical {
                return Err((Check::NotPhysical, cursor));
            }
            if alloc.is_placeholder {
                return Err((Check::Placeholder, cursor));
            }
            let base = alloc.region.base();
            let stop = end.min(base.saturating_add(alloc.region.size()));
            let host = state
                .host_region_for(alloc.reservation_base)
                .ok_or((Check::NoHostReservation, cursor))?;
            out.push(Piece {
                alloc_base: base,
                addr: cursor,
                len: stop - cursor,
                host,
                host_offset: cursor - alloc.reservation_base,
                runs: clip(
                    change.runs.iter().map(|run| (run.va_offset, run.len, run)),
                    cursor - addr,
                    stop - addr,
                ),
            });
            cursor = stop;
        }
    }
    Ok(out)
}

/// Whether any live pin lies on a piece, checking all 32 pin shards with `Acquire` ordering and
/// prioritizing an import pin over a host pin across all pieces.
fn pinned(state: &VirtualMemoryState, pieces: &[Piece]) -> Option<(Check, usize)> {
    let mut found = None;
    for piece in pieces {
        match state
            .pins
            .check_overlap_for_free(piece.addr, piece.addr + piece.len)
        {
            PinOverlap::Import => return Some((Check::ImportPin, piece.addr)),
            PinOverlap::Other => {
                found.get_or_insert((Check::HostPin, piece.addr));
            }
            PinOverlap::None => {}
        }
    }
    found
}

impl KernelContext {
    fn set_views(&self, piece: &Piece, views: &[PhysicalMapping]) -> nyxia_os::OsResult<()> {
        if views.is_empty() {
            return self
                .memory
                .unmap_physical(&piece.host, piece.host_offset, piece.len);
        }
        let host_views: Vec<PhysicalMapping> = views
            .iter()
            .map(|view| PhysicalMapping {
                va_offset: piece.host_offset + view.va_offset,
                len: view.len,
                section: Arc::clone(&view.section),
                section_offset: view.section_offset,
            })
            .collect();
        self.memory
            .map_physical_runs(&piece.host, piece.host_offset, piece.len, &host_views)
    }

    fn restore_protections(&self, alloc: &GuestAllocation, piece: &Piece) {
        let rel = piece.addr - piece.alloc_base;
        let page = alloc.page_size;
        let first_page = rel / page;
        let end_page = (rel + piece.len) / page;
        let mut cursor = first_page;
        while cursor < end_page {
            let (_, run_end, state) = alloc.run_at(cursor);
            let upto = run_end.min(end_page);
            if state.committed
                && state.protection != PAGE_READWRITE
                && let Some(prot) = win32_to_memory_protection(state.protection)
            {
                let host_off = piece.host_offset + (cursor - first_page) * page;
                let byte_len = (upto - cursor) * page;
                if let Err(err) = self.memory.protect(&piece.host, host_off, byte_len, prot) {
                    eprintln!(
                        "[nyxia-xmem] warn could not restore protection at 0x{:x} after a refused change: {err}",
                        piece.addr + (cursor - first_page) * page
                    );
                }
            }
            cursor = upto;
        }
    }

    fn try_change_physical(&self, changes: &[PhysicalChange]) -> Result<(), (Check, usize)> {
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let pieces = pieces(&guard, changes)?;
        if let Some(refusal) = pinned(&guard, &pieces) {
            return Err(refusal);
        }
        // `guard.allocations` stays untouched until every host call succeeds, so rollback reads
        // each piece's prior views and protections lazily only on failure.
        for (i, piece) in pieces.iter().enumerate() {
            if let Err(error) = self.set_views(piece, &piece.runs) {
                // The failing piece may be partly changed, so it goes back too.
                for done in pieces[..=i].iter().rev() {
                    let Some(alloc) = guard.allocations.get(&done.alloc_base) else {
                        continue;
                    };
                    let views = mapped_now(alloc, done.addr - done.alloc_base, done.len);
                    if let Err(again) = self.set_views(done, &views) {
                        eprintln!(
                            "[nyxia-xmem] warn could not restore 0x{:x} after a refused change: {again}",
                            done.addr
                        );
                    } else if !views.is_empty() {
                        self.restore_protections(alloc, done);
                    }
                }
                let code = match error {
                    nyxia_os::OsError::Io(io) => io.raw_os_error().unwrap_or(0),
                    _ => 0,
                };
                return Err((Check::Host(code), piece.addr));
            }
        }
        for piece in &pieces {
            let rel = piece.addr - piece.alloc_base;
            let Some(alloc) = guard.allocations.get_mut(&piece.alloc_base) else {
                continue;
            };
            let page = alloc.page_size;
            alloc.set_range_state(rel / page..(rel + piece.len) / page, PageState::UNCOMMITTED);
            for run in &piece.runs {
                let first = (rel + run.va_offset) / page;
                alloc.set_range_state(
                    first..first + run.len / page,
                    PageState {
                        committed: true,
                        protection: PAGE_READWRITE,
                    },
                );
            }
            alloc.set_physical_runs(rel, piece.len, &piece.runs);
            guard
                .page_mapping_aliases
                .clear_range(piece.addr as u64, (piece.addr + piece.len) as u64);
        }
        Ok(())
    }

    /// Carry out all of `changes` or none of them, letting go of imports on the way and waiting a
    /// bounded time for pins. `op` names the call in the reports.
    pub(crate) fn change_physical(
        &self,
        op: &'static str,
        changes: &[PhysicalChange],
    ) -> Result<(), Refused> {
        let mut ranges: Option<Vec<(u64, u64)>> = None;
        let mut released = Vec::new();
        let mut retries = 0usize;
        let mut met_pin = false;
        let result = retry_over_pins(PIN_WAIT, |is_last| {
            let result = self.try_change_physical(changes);
            let pinned = result.is_err_and(|(check, _)| check.is_pin());
            if pinned {
                met_pin = true;
                if !is_last {
                    if result.is_err_and(|(check, _)| check == Check::ImportPin) {
                        let req = ranges.get_or_insert_with(|| {
                            changes
                                .iter()
                                .map(|c| (c.addr as u64, c.addr.saturating_add(c.len) as u64))
                                .collect()
                        });
                        released.extend(self.release_guest_imports(req));
                    }
                    retries += 1;
                }
            }
            (result, pinned)
        });
        if met_pin {
            let refused_by_pin = result.is_err_and(|(check, _)| check.is_pin());
            self.note_pinned_change(op, &released, retries, refused_by_pin);
        }
        match result {
            Ok(()) => {
                set_last_error(ERROR_SUCCESS);
                Ok(())
            }
            Err((check, addr)) => {
                set_last_error(if check == Check::BadRange {
                    ERROR_INVALID_PARAMETER
                } else {
                    ERROR_INVALID_ADDRESS
                });
                Err(Refused {
                    check,
                    addr,
                    imports: released.len(),
                    retries,
                })
            }
        }
    }
}

/// What a single-range call of the kernel tests came to.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PhysicalMapTargetOutcome {
    Mapped,
    NotPhysical,
    Failed,
}

#[cfg(test)]
impl KernelContext {
    fn change_one(&self, change: PhysicalChange) -> PhysicalMapTargetOutcome {
        match self.change_physical("test", std::slice::from_ref(&change)) {
            Ok(()) => PhysicalMapTargetOutcome::Mapped,
            Err(refused) if refused.check == Check::NotPhysical => {
                PhysicalMapTargetOutcome::NotPhysical
            }
            Err(_) => PhysicalMapTargetOutcome::Failed,
        }
    }

    pub(crate) fn map_physical_runs(
        &self,
        addr: usize,
        len: usize,
        runs: &[PhysicalMapping],
    ) -> PhysicalMapTargetOutcome {
        self.change_one(PhysicalChange {
            addr,
            len,
            runs: runs.to_vec(),
        })
    }

    pub(crate) fn unmap_physical_range(&self, addr: usize, len: usize) -> PhysicalMapTargetOutcome {
        self.change_one(PhysicalChange {
            addr,
            len,
            runs: Vec::new(),
        })
    }
}
