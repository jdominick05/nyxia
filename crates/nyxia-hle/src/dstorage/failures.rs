//! Failed DirectStorage requests are never silent: a bounded line for each, and a
//! running total by step. Sizes, kinds and memory state only; no names or contents.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Mutex;

use crate::gamecore::{XMEM_PAGE_SIZE_DEFAULT, validate_physical_pages};
use crate::kernel::KernelContext;

use super::abi::DStorageRequest;
use super::queue::{DStorageFileObject, DStorageRequestResult, QueuedRequestXbox};

/// Lines of one run, and of one step, so that one common failure leaves room for others.
const LINES_PER_RUN: u64 = 40;
const LINES_PER_STEP: u64 = 10;
/// The totals are printed at this many failures and at every doubling after it.
const FIRST_TOTALS_AT: u64 = 64;

/// Kinds named in the status line; the rest are only counted.
const KINDS_IN_STATUS: usize = 6;

/// What tells one failing request from another, without addresses or names. Every field has
/// few values, so the number of kinds stays small.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Kind {
    reason: &'static str,
    format: &'static str,
    mode: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Seen {
    count: u64,
    smallest: u64,
    largest: u64,
}

/// The failed requests by kind, as a telemetry snapshot holds them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DStorageFailedRequests {
    by_kind: BTreeMap<Kind, Seen>,
}

impl DStorageFailedRequests {
    /// Count one failed request of `size` destination bytes.
    pub fn note(&mut self, reason: &'static str, format: &'static str, mode: u32, size: u64) {
        let kind = Kind {
            reason,
            format,
            mode,
        };
        let seen = self.by_kind.entry(kind).or_insert(Seen {
            count: 0,
            smallest: size,
            largest: size,
        });
        seen.count += 1;
        seen.smallest = seen.smallest.min(size);
        seen.largest = seen.largest.max(size);
    }

    /// The failures that `before` does not hold: a kind with none since then is left out, and the
    /// others count only the new ones. Their sizes span every failure of the kind, old ones too.
    #[must_use]
    pub fn since(&self, before: &Self) -> Self {
        let by_kind = self.by_kind.iter().filter_map(|(kind, seen)| {
            let earlier = before.by_kind.get(kind).map_or(0, |seen| seen.count);
            let count = seen.count.saturating_sub(earlier);
            (count > 0).then_some((*kind, Seen { count, ..*seen }))
        });
        Self {
            by_kind: by_kind.collect(),
        }
    }

    /// The text for the status line; empty while none has failed.
    pub(super) fn status_text(&self) -> String {
        if self.by_kind.is_empty() {
            return String::new();
        }
        let mut out = String::from(" failed_requests=[");
        for (at, (kind, seen)) in self.by_kind.iter().take(KINDS_IN_STATUS).enumerate() {
            let _ = write!(
                out,
                "{}{} format={} mode={} size={}",
                if at > 0 { "; " } else { "" },
                kind.reason,
                kind.format,
                kind.mode,
                seen.smallest
            );
            if seen.largest != seen.smallest {
                let _ = write!(out, "..{}", seen.largest);
            }
            let _ = write!(out, " x{}", seen.count);
        }
        if self.by_kind.len() > KINDS_IN_STATUS {
            let _ = write!(out, "; {} more kinds", self.by_kind.len() - KINDS_IN_STATUS);
        }
        out.push(']');
        out
    }
}

#[derive(Default)]
pub(super) struct FailureCounts {
    requests: DStorageFailedRequests,
    by_step: BTreeMap<&'static str, u64>,
    total: u64,
    lines: u64,
}

impl FailureCounts {
    /// Count a failure. Returns whether it gets a line, and the totals when they are due.
    pub(super) fn note(&mut self, step: &'static str) -> (bool, Option<String>) {
        self.total += 1;
        let of_step = self.by_step.entry(step).or_insert(0);
        *of_step += 1;
        let line = *of_step <= LINES_PER_STEP && self.lines < LINES_PER_RUN;
        self.lines += u64::from(line);
        let totals = (self.total >= FIRST_TOTALS_AT && self.total.is_power_of_two()).then(|| {
            let mut out = format!("{} failed:", self.total);
            for (step, count) in &self.by_step {
                let _ = write!(out, " {step}={count}");
            }
            out
        });
        (line, totals)
    }
}

/// The failed requests of this process so far.
pub(super) fn failed_requests() -> DStorageFailedRequests {
    let counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    counts.requests.clone()
}

/// Non-blocking variant of [`failed_requests`]. Returns `None` if `COUNTS` is currently locked.
pub(super) fn try_failed_requests() -> Option<DStorageFailedRequests> {
    let counts = match COUNTS.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    Some(counts.requests.clone())
}

/// Forget every count, so that a test sees only its own failures.
#[cfg(test)]
pub(super) fn reset_for_test() {
    *COUNTS.lock().unwrap_or_else(|e| e.into_inner()) = FailureCounts::default();
}

fn count_request(reason: &'static str, format: &'static str, mode: u32, size: u64) {
    let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    counts.requests.note(reason, format, mode, size);
}

static COUNTS: Mutex<FailureCounts> = Mutex::new(FailureCounts {
    requests: DStorageFailedRequests {
        by_kind: BTreeMap::new(),
    },
    by_step: BTreeMap::new(),
    total: 0,
    lines: 0,
});

fn emit(step: &'static str, describe: impl FnOnce() -> String) {
    let (line, totals) = COUNTS.lock().unwrap_or_else(|e| e.into_inner()).note(step);
    if line {
        eprintln!("[nyxia-hle] dstorage failure: step={step} {}", describe());
    }
    if let Some(totals) = totals {
        eprintln!("[nyxia-hle] dstorage failures so far: {totals}");
    }
}

/// What the guest's memory manager says about `[addr, addr + len)`.
pub(super) fn describe_virtual(addr: usize, len: usize) -> String {
    let Some(ctx) = KernelContext::current() else {
        return "virtual(no memory manager)".to_owned();
    };
    let writable = ctx.is_virtual_range_writable(addr, len);
    let end = |at: usize| match ctx.query_virtual_allocation(at) {
        None => "untracked".to_owned(),
        Some(info) => format!(
            "{{committed={} protect={:#x} physical={} gpu_heap={} origin={:?} left_in_allocation={}}}",
            info.committed,
            info.protection,
            info.is_physical,
            info.is_gpu_coherent,
            info.origin,
            (info.allocation_base + info.allocation_size).saturating_sub(at),
        ),
    };
    format!(
        "virtual(writable={writable} first={} last={})",
        end(addr),
        end(addr.saturating_add(len.saturating_sub(1)))
    )
}

fn describe_pages(pfns: Option<&[u64]>, offset: usize, len: usize) -> String {
    match pfns {
        None => "pages(no array)".to_owned(),
        Some(pfns) => {
            let state = match validate_physical_pages(pfns, offset, len) {
                Ok(()) => "live".to_owned(),
                Err(err) => format!("{err:?}"),
            };
            format!(
                "pages({state} count={} offset={:#x} page={:#x})",
                pfns.len(),
                offset,
                XMEM_PAGE_SIZE_DEFAULT
            )
        }
    }
}

/// Whether the failed step can have written part of the destination. `through_scratch`: the source
/// is read aside first, as for zlib and BCPack. `past_end`: the request reads past the file's end,
/// which is refused before reading.
fn written(step: &str, dst_is_pages: bool, through_scratch: bool, past_end: bool) -> &'static str {
    // Pages are written last, after the source is complete and every page is resolved.
    let in_place = !dst_is_pages
        && match step {
            "zlib_decompress_failed" => true,
            // A plain file read goes straight into a virtual destination.
            "src_eof" => !through_scratch && !past_end,
            "src_read_failed" => !through_scratch,
            _ => false,
        };
    if in_place { "possibly_part" } else { "nothing" }
}

/// Report an Xbox request that failed.
pub(super) fn xbox(queued: &QueuedRequestXbox, res: &DStorageRequestResult) {
    let opts = queued.req.options;
    let (format, mode) = match (
        opts.zlib_decompress(),
        opts.bcpack_mode(),
        opts.swizzle_mode(),
    ) {
        (false, 0, 0) => ("none", 0),
        (true, 0, 0) => ("zlib", 0),
        (false, mode, 0) => ("bcpack", mode),
        (false, 0, swizzle) => ("swizzle", u32::from(swizzle)),
        (_, mode, _) => ("combined", mode),
    };
    count_request(
        res.reason,
        format,
        mode,
        u64::from(queued.req.destination_size),
    );
    emit(res.reason, || {
        let req = &queued.req;
        let opts = req.options;
        let (dst_len, src_len) = (req.destination_size as usize, req.source_size as usize);
        let dst_pages = opts.destination_is_physical_pages();
        let src_pages = opts.source_is_physical_pages();
        let compression = match (
            opts.zlib_decompress(),
            opts.bcpack_mode(),
            opts.swizzle_mode(),
        ) {
            (false, 0, 0) => "none".to_owned(),
            (zlib, bcpack, swizzle) => format!("zlib={zlib} bcpack={bcpack} swizzle={swizzle}"),
        };
        let mut past_end = false;
        let source = if src_pages {
            describe_pages(queued.src_pages.as_deref(), queued.src_page_offset, src_len)
        } else if opts.source_type() == 0 {
            // SAFETY: `source.file` is active for a file source that is not paged.
            let file = unsafe { req.source.file };
            // SAFETY: a non-null file pointer is a live `DStorageFileObject`, which the
            // queued request holds a reference on.
            let size =
                unsafe { (file.file as *const DStorageFileObject).as_ref() }.map(|f| f.file_size);
            let end = file.file_offset.checked_add(src_len as u64);
            past_end = size.is_some_and(|size| end.is_none_or(|end| end > size));
            format!("file(offset={} file_size={size:?})", file.file_offset)
        } else {
            // SAFETY: `source.source` is active for a memory source that is not paged.
            let addr = unsafe { req.source.source } as usize;
            format!("memory:{}", describe_virtual(addr, src_len))
        };
        let destination = if dst_pages {
            describe_pages(queued.dst_pages.as_deref(), queued.dst_page_offset, dst_len)
        } else {
            // SAFETY: `destination.destination` is active when the destination is not paged.
            let addr = unsafe { req.destination.destination } as usize;
            describe_virtual(addr, dst_len)
        };
        format!(
            "hr={:#010x} detail={:#x} compression={compression} src_size={src_len} \
             dst_size={dst_len} source={source} destination={destination} written={}",
            res.hr,
            res.detail,
            written(
                res.reason,
                dst_pages,
                opts.zlib_decompress() || opts.bcpack_mode() != 0,
                past_end,
            ),
        )
    });
}

/// Report a request of the Windows-style queue that failed.
pub(super) fn windows(req: &DStorageRequest, hr: i32) {
    count_request(
        "windows_request",
        "windows",
        req.options.compression_format(),
        u64::from(req.uncompressed_size),
    );
    emit("windows_request", || {
        format!(
            "hr={hr:#010x} source_type={} destination_type={} compression_format={} \
             uncompressed_size={}",
            req.options.source_type(),
            req.options.destination_type(),
            req.options.compression_format(),
            req.uncompressed_size,
        )
    });
}

/// Report a status entry outside its array, which the title can never see complete.
pub(super) fn status_index(index: u32) {
    emit("status_index_out_of_range", || format!("index={index}"));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_common_step_leaves_lines_for_the_others_and_totals_double() {
        let mut counts = FailureCounts::default();
        let mut lines = 0;
        let mut totals = Vec::new();
        for _ in 0..200 {
            let (line, total) = counts.note("bcpack_missing_tables");
            lines += u32::from(line);
            totals.extend(total);
        }
        assert_eq!(lines, 10);
        assert_eq!(
            totals,
            [
                "64 failed: bcpack_missing_tables=64",
                "128 failed: bcpack_missing_tables=128"
            ]
        );
        assert!(
            counts.note("dst_unpinned").0,
            "a new step still gets its line"
        );
    }

    #[test]
    fn the_status_line_names_each_kind_once_with_its_sizes() {
        let mut requests = DStorageFailedRequests::default();
        assert_eq!(requests.status_text(), "");
        requests.note("bcpack_missing_tables", "bcpack", 7, 65536);
        requests.note("bcpack_missing_tables", "bcpack", 7, 4096);
        assert_eq!(
            requests.status_text(),
            " failed_requests=[bcpack_missing_tables format=bcpack mode=7 size=4096..65536 x2]"
        );
    }

    #[test]
    fn a_difference_names_only_what_failed_since() {
        let mut requests = DStorageFailedRequests::default();
        requests.note("src_eof", "none", 0, 100);
        requests.note("dst_unpinned", "none", 0, 200);
        let before = requests.clone();
        assert_eq!(requests.since(&before), DStorageFailedRequests::default());

        requests.note("dst_unpinned", "none", 0, 300);
        assert_eq!(
            requests.since(&before).status_text(),
            " failed_requests=[dst_unpinned format=none mode=0 size=200..300 x1]"
        );
        assert_eq!(before.since(&requests), DStorageFailedRequests::default());
    }

    #[test]
    fn a_snapshot_keeps_its_failures_and_the_test_reset_clears_the_count() {
        use super::super::{
            dstorage_telemetry_snapshot, format_dstorage_telemetry_summary,
            lock_and_reset_telemetry_for_test,
        };

        // Looked up by a reason of this test's own: other tests may fail requests meanwhile.
        let holds = |requests: &DStorageFailedRequests| {
            requests
                .by_kind
                .keys()
                .any(|kind| kind.reason == "snapshot_test")
        };
        let lock = lock_and_reset_telemetry_for_test();
        count_request("snapshot_test", "none", 0, 8);
        let snapshot = dstorage_telemetry_snapshot();
        drop(lock);

        let _lock = lock_and_reset_telemetry_for_test();
        assert!(!holds(&dstorage_telemetry_snapshot().failed_requests));
        assert!(holds(&snapshot.failed_requests));
        assert!(format_dstorage_telemetry_summary(&snapshot).contains("snapshot_test"));
    }

    #[test]
    fn only_in_place_writes_can_leave_part_of_a_destination() {
        // (step, destination is pages, source goes to scratch, reads past the end)
        for (case, expected) in [
            (("bcpack_missing_tables", false, true, false), "nothing"),
            (
                ("zlib_decompress_failed", false, true, false),
                "possibly_part",
            ),
            (("zlib_decompress_failed", true, true, false), "nothing"),
            // A plain file read: a short or failing read can leave part, a refused one none.
            (("src_eof", false, false, false), "possibly_part"),
            (("src_eof", false, false, true), "nothing"),
            (("src_read_failed", false, false, false), "possibly_part"),
            (("src_eof", true, false, false), "nothing"),
            // zlib and BCPack read the source aside first.
            (("src_eof", false, true, false), "nothing"),
            (("src_read_failed", false, true, false), "nothing"),
            // Every page is resolved before the first is copied.
            (("src_invalid_pfn", false, false, false), "nothing"),
            (("src_invalid_pfn", false, true, false), "nothing"),
            (("dst_unpinned", false, false, false), "nothing"),
        ] {
            let (step, pages, scratch, past_end) = case;
            assert_eq!(
                written(step, pages, scratch, past_end),
                expected,
                "{case:?}"
            );
        }
    }

    #[test]
    fn describing_a_destination_takes_no_pin() {
        use std::sync::Arc;

        use nyxia_os::{default_clock, default_memory};
        use nyxia_vfs::LooseDirVfs;

        use crate::kernel::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE};

        let dir = std::env::temp_dir().join(format!("nyxia-describe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
        let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
        let _guard = KernelContext::enter(&ctx);
        let (read_write, read_only) = (0x04, 0x02);
        let base = ctx.virtual_alloc(0, 8192, MEM_RESERVE | MEM_COMMIT, read_write);
        assert_ne!(base, 0);
        let second = base + 4096;
        assert_eq!(
            ctx.virtual_alloc(second, 4096, MEM_COMMIT, read_only),
            second
        );

        let before = ctx.virtual_pins_taken();
        assert!(describe_virtual(base, 4096).starts_with("virtual(writable=true "));
        assert!(describe_virtual(base, 8192).starts_with("virtual(writable=false "));
        assert!(describe_virtual(base, 0).starts_with("virtual(writable=false "));
        assert_eq!(ctx.virtual_pins_taken(), before, "a pin was taken");
        // The query and the pin give the same answers.
        for (addr, len) in [
            (base, 4096),
            (base, 8192),
            (second, 4096),
            (base, 3 * 4096),
            (0, 1),
        ] {
            let query = ctx.is_virtual_range_writable(addr, len);
            assert_eq!(query, ctx.pin_virtual_range_writable(addr, len).is_some());
        }
        assert!(ctx.virtual_free(base, 0, MEM_RELEASE));
        let _ = std::fs::remove_dir_all(dir);
    }
}
