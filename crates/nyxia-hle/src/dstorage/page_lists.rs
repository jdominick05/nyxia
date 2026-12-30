//! Which physical page numbers a queued request uses. A list is copied at `EnqueueRequest`. At
//! `Submit` the list as it stands replaces the copy when every number the request touches can be
//! used; otherwise the copy stays. A list is never taken partly from each.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::gamecore::{XMEM_PAGE_SIZE_DEFAULT, validate_physical_pages};
use crate::kernel::KernelContext;

use super::abi::MAX_DSTORAGE_REQUEST_BYTES;
use super::execute::{pin_virtual_buffer, snapshot_page_array};
use super::queue::{QueuedOp, QueuedRequestXbox};

/// Page lists that did not keep saying what they said at enqueue, counted per list and request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DStoragePageListCounts {
    /// Destination lists that held usable numbers at enqueue and other usable ones at `Submit`.
    pub destination_replaced: u64,
    /// The same for source lists.
    pub source_replaced: u64,
    /// Destination lists that differed or could not be read at `Submit`, where the copy was used.
    pub destination_kept_copy: u64,
    /// The same for source lists.
    pub source_kept_copy: u64,
    /// Lists that a later request of the same `Submit` found holding other numbers.
    pub shared: u64,
}

impl DStoragePageListCounts {
    /// Component-wise difference from `before`.
    #[must_use]
    pub fn since(&self, before: &Self) -> Self {
        Self {
            destination_replaced: self
                .destination_replaced
                .saturating_sub(before.destination_replaced),
            source_replaced: self.source_replaced.saturating_sub(before.source_replaced),
            destination_kept_copy: self
                .destination_kept_copy
                .saturating_sub(before.destination_kept_copy),
            source_kept_copy: self
                .source_kept_copy
                .saturating_sub(before.source_kept_copy),
            shared: self.shared.saturating_sub(before.shared),
        }
    }

    /// Empty while every list stayed as it was.
    pub(super) fn status_text(&self) -> String {
        if *self == Self::default() {
            return String::new();
        }
        format!(
            " page_lists(replaced={}/{}, kept_copy={}/{}, shared={})",
            self.destination_replaced,
            self.source_replaced,
            self.destination_kept_copy,
            self.source_kept_copy,
            self.shared,
        )
    }
}

static DESTINATION_REPLACED: AtomicU64 = AtomicU64::new(0);
static SOURCE_REPLACED: AtomicU64 = AtomicU64::new(0);
static DESTINATION_KEPT_COPY: AtomicU64 = AtomicU64::new(0);
static SOURCE_KEPT_COPY: AtomicU64 = AtomicU64::new(0);
static SHARED: AtomicU64 = AtomicU64::new(0);

pub(super) fn counts() -> DStoragePageListCounts {
    DStoragePageListCounts {
        destination_replaced: DESTINATION_REPLACED.load(Ordering::Relaxed),
        source_replaced: SOURCE_REPLACED.load(Ordering::Relaxed),
        destination_kept_copy: DESTINATION_KEPT_COPY.load(Ordering::Relaxed),
        source_kept_copy: SOURCE_KEPT_COPY.load(Ordering::Relaxed),
        shared: SHARED.load(Ordering::Relaxed),
    }
}

/// Count, and say so at each power of two: a run that faults prints no summary.
fn count(counter: &AtomicU64, what: &str) {
    let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        eprintln!("[nyxia-dstorage] page lists {what}: {n} so far");
    }
}

/// Whether a later request of the same `Submit` found this request's lists refilled.
#[derive(Clone, Copy, Default)]
struct Shared {
    destination: bool,
    source: bool,
}

/// One list of one request.
struct List {
    address: *const usize,
    page_offset: usize,
    byte_len: usize,
    /// The bytes from `page_offset` that the request reads or writes.
    io_len: usize,
}

impl List {
    /// Entry indices in a copy of this list that the request reads or writes.
    fn touched(&self, copy_len: usize) -> std::ops::Range<usize> {
        if self.io_len == 0 {
            return 0..0;
        }
        let start = self.page_offset / XMEM_PAGE_SIZE_DEFAULT;
        let end = self
            .page_offset
            .saturating_add(self.io_len)
            .div_ceil(XMEM_PAGE_SIZE_DEFAULT);
        start.min(copy_len)..end.min(copy_len)
    }

    /// The slice of `copy` that the request reads or writes.
    fn touched_slice<'a>(&self, copy: &'a [u64]) -> &'a [u64] {
        &copy[self.touched(copy.len())]
    }
}

/// The lists of a request that can still take other numbers, destination then source.
fn lists(queued: &QueuedRequestXbox) -> (Option<List>, Option<List>) {
    let opts = queued.req.options;
    let dst_len = queued.req.destination_size as usize;
    let src_len = queued.req.source_size as usize;
    if queued.enqueue_error.is_some()
        || opts.swizzle_mode() != 0
        || dst_len > MAX_DSTORAGE_REQUEST_BYTES
        || src_len > MAX_DSTORAGE_REQUEST_BYTES
        || dst_len == 0
    {
        return (None, None);
    }
    let dst_io_len = if opts.zlib_decompress() || opts.bcpack_mode() != 0 {
        dst_len
    } else if src_len <= dst_len {
        src_len
    } else {
        // Refused before a page is touched.
        return (None, None);
    };
    let destination = if opts.destination_is_physical_pages() {
        Some(List {
            // SAFETY: `destination.pages` is active for a destination of physical pages.
            address: unsafe { queued.req.destination.pages.destination_page_array },
            page_offset: queued.dst_page_offset,
            byte_len: dst_len,
            io_len: dst_io_len,
        })
    } else {
        None
    };
    let source = if opts.source_is_physical_pages() {
        Some(List {
            // SAFETY: `source.pages` is active for a source of physical pages.
            address: unsafe { queued.req.source.pages.source_page_array },
            page_offset: queued.src_page_offset,
            byte_len: src_len,
            io_len: src_len,
        })
    } else {
        None
    };
    (destination, source)
}

/// Per address of a list entry: the number that the nearest later request copied from it, and
/// whether the entry had already been refilled after that one. Lists of different lengths, and
/// lists that start inside one another, meet at the entries they have in common.
type LaterEntries = HashMap<usize, (u64, bool)>;

/// Whether an entry that `list` touches was refilled after `copy` was taken from it, seen from
/// the later requests.
fn refilled(later: &mut LaterEntries, list: Option<List>, copy: Option<&[u64]>) -> bool {
    let (Some(list), Some(copy)) = (list, copy) else {
        return false;
    };
    if list.address.is_null() {
        return false;
    }
    let touched = list.touched(copy.len());
    let mut any = false;
    for (i, &number) in (touched.start..).zip(&copy[touched]) {
        let entry = list.address.wrapping_add(i) as usize;
        let was = later
            .get(&entry)
            .is_some_and(|&(other, already)| already || other != number);
        later.insert(entry, (number, was));
        any |= was;
    }
    any
}

/// Find the lists that the caller refilled for a later request before this `Submit`: an entry in
/// common, with another number at enqueue. What such a list holds now is the later request's.
fn shared_lists(ops: &[QueuedOp]) -> Vec<Shared> {
    let mut shared = vec![Shared::default(); ops.len()];
    let mut later = LaterEntries::new();
    for (i, op) in ops.iter().enumerate().rev() {
        let QueuedOp::RequestXbox(queued) = op else {
            continue;
        };
        let (destination, source) = lists(queued);
        shared[i] = Shared {
            destination: refilled(&mut later, destination, queued.dst_pages.as_deref()),
            source: refilled(&mut later, source, queued.src_pages.as_deref()),
        };
    }
    shared
}

/// Whether [`pin_virtual_buffer`] asks the operating system about memory that is no tracked guest
/// allocation. Elsewhere it lets such an address pass unseen.
const UNTRACKED_IS_CHECKED: bool = cfg!(any(
    all(windows, target_arch = "x86_64"),
    target_os = "linux"
));

/// What reading a request's page list at `Submit` found.
enum ReadOutcome {
    /// The list was read as it stands now, keeping its full `byte_len` length.
    Read(Vec<u64>),
    /// The list's memory was gone, inaccessible, or had an invalid span.
    Unreadable,
    /// The list was not read because untracked memory is not checked on this target.
    Skipped,
}

/// Read the numbers at `list` as they stand, keeping the copy's full `byte_len` length.
///
/// The caller may have given the list up after enqueue. So with a usable copy at hand, memory that
/// nothing vouches for is not read.
fn read(list: &List, copy_usable: bool, untracked_is_checked: bool) -> ReadOutcome {
    let Ok(offset) = u16::try_from(list.page_offset) else {
        return ReadOutcome::Unreadable;
    };
    let Some(bytes) = list
        .page_offset
        .checked_add(list.byte_len)
        .map(|span| span.div_ceil(XMEM_PAGE_SIZE_DEFAULT))
        .and_then(|pages| pages.checked_mul(std::mem::size_of::<usize>()))
    else {
        return ReadOutcome::Unreadable;
    };
    let Ok(pin) = pin_virtual_buffer(list.address as usize, bytes, false) else {
        return ReadOutcome::Unreadable;
    };
    if pin.is_none() && copy_usable && !untracked_is_checked && KernelContext::current().is_some() {
        return ReadOutcome::Skipped;
    }
    match snapshot_page_array(list.address, offset, list.byte_len) {
        Ok(pages) => ReadOutcome::Read(pages),
        Err(_) => ReadOutcome::Unreadable,
    }
}

/// Which counters a list's role uses.
struct Role {
    replaced: &'static AtomicU64,
    kept_copy: &'static AtomicU64,
    replaced_text: &'static str,
    kept_text: &'static str,
}

const DESTINATION: Role = Role {
    replaced: &DESTINATION_REPLACED,
    kept_copy: &DESTINATION_KEPT_COPY,
    replaced_text: "for destinations replaced at Submit",
    kept_text: "for destinations where the enqueue copy was kept",
};

const SOURCE: Role = Role {
    replaced: &SOURCE_REPLACED,
    kept_copy: &SOURCE_KEPT_COPY,
    replaced_text: "for sources replaced at Submit",
    kept_text: "for sources where the enqueue copy was kept",
};

fn take(
    list: Option<List>,
    copy: &mut Option<Vec<u64>>,
    shared: bool,
    role: &Role,
    untracked_is_checked: bool,
) {
    let (Some(list), Some(old)) = (list, copy.as_deref()) else {
        return;
    };
    if list.address.is_null() || list.byte_len == 0 || list.io_len == 0 {
        return;
    }
    if shared {
        // What the list holds now is the later request's, also when this copy cannot be used.
        count(&SHARED, "refilled for a later request before Submit");
        count(role.kept_copy, role.kept_text);
        return;
    }
    let usable =
        |pages: &[u64]| validate_physical_pages(pages, list.page_offset, list.io_len).is_ok();
    let old_usable = usable(old);
    let now = match read(&list, old_usable, untracked_is_checked) {
        ReadOutcome::Read(now) => now,
        ReadOutcome::Skipped => return,
        ReadOutcome::Unreadable => {
            count(role.kept_copy, role.kept_text);
            return;
        }
    };
    if list.touched_slice(&now) == list.touched_slice(old) {
        return;
    }
    // A copy that cannot be used is never worth keeping: this is the list that the caller fills
    // after enqueue, and a failure then names what the list holds.
    if !old_usable {
        *copy = Some(now);
    } else if usable(&now) {
        *copy = Some(now);
        count(role.replaced, role.replaced_text);
    } else {
        count(role.kept_copy, role.kept_text);
    }
}

/// Settle the numbers of one request. After this, nothing reads the caller's lists for it.
fn take_for(queued: &mut QueuedRequestXbox, shared: Shared, untracked_is_checked: bool) {
    if queued.pages_refreshed {
        return;
    }
    let (destination, source) = lists(queued);
    take(
        destination,
        &mut queued.dst_pages,
        shared.destination,
        &DESTINATION,
        untracked_is_checked,
    );
    take(
        source,
        &mut queued.src_pages,
        shared.source,
        &SOURCE,
        untracked_is_checked,
    );
    queued.pages_refreshed = true;
}

/// For a request that is carried out without having gone through `Submit`.
pub(super) fn take_for_request(queued: &mut QueuedRequestXbox) {
    take_for(queued, Shared::default(), UNTRACKED_IS_CHECKED);
}

#[cfg(test)]
pub(super) fn take_for_request_without_untracked_check(queued: &mut QueuedRequestXbox) {
    take_for(queued, Shared::default(), false);
}

/// Settle every request of a batch on the calling thread, before `Submit` returns, so that the
/// workers use numbers that no longer depend on the caller's memory.
pub(super) fn take_at_submit(ops: &mut [QueuedOp]) {
    let shared = shared_lists(ops);
    for (op, shared) in ops.iter_mut().zip(shared) {
        if let QueuedOp::RequestXbox(queued) = op {
            take_for(queued, shared, UNTRACKED_IS_CHECKED);
        }
    }
}
