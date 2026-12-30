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
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Kind {
    reason: &'static str,
    format: &'static str,
    mode: u32,
}

struct Seen {
    count: u64,
    smallest: u64,
    largest: u64,
}

#[derive(Default)]
pub(super) struct FailureCounts {
    by_kind: BTreeMap<Kind, Seen>,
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

    fn note_kind(&mut self, kind: Kind, size: u64) {
        let seen = self.by_kind.entry(kind).or_insert(Seen {
            count: 0,
            smallest: size,
            largest: size,
        });
        seen.count += 1;
        seen.smallest = seen.smallest.min(size);
        seen.largest = seen.largest.max(size);
    }

    /// The failed requests for the status line; empty while none has failed.
    fn kinds(&self) -> String {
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

/// [`FailureCounts::kinds`] of this run.
pub(super) fn failed_kinds() -> String {
    COUNTS.lock().unwrap_or_else(|e| e.into_inner()).kinds()
}

static COUNTS: Mutex<FailureCounts> = Mutex::new(FailureCounts {
    by_kind: BTreeMap::new(),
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
    let writable = len > 0 && ctx.pin_virtual_range_writable(addr, len).is_some();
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

/// Whether the failed step can have written part of the destination.
fn written(step: &str, dst_is_pages: bool, src_is_pages: bool, zlib: bool) -> &'static str {
    let in_place = match step {
        // Inflates straight into a virtual destination, into scratch for pages.
        "zlib_decompress_failed" => !dst_is_pages,
        // An uncompressed file read goes straight into a virtual destination.
        "src_eof" | "src_read_failed" | "src_invalid_pfn" => {
            !dst_is_pages && !zlib && (!src_is_pages || step == "src_invalid_pfn")
        }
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
    let kind = Kind {
        reason: res.reason,
        format,
        mode,
    };
    COUNTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .note_kind(kind, u64::from(queued.req.destination_size));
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
        let source = if src_pages {
            describe_pages(queued.src_pages.as_deref(), queued.src_page_offset, src_len)
        } else if opts.source_type() == 0 {
            // SAFETY: `source.file` is active for a file source that is not paged.
            let file = unsafe { req.source.file };
            // SAFETY: a non-null file pointer is a live `DStorageFileObject`, which the
            // queued request holds a reference on.
            let size =
                unsafe { (file.file as *const DStorageFileObject).as_ref() }.map(|f| f.file_size);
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
            written(res.reason, dst_pages, src_pages, opts.zlib_decompress()),
        )
    });
}

/// Report a request of the Windows-style queue that failed.
pub(super) fn windows(req: &DStorageRequest, hr: i32) {
    let kind = Kind {
        reason: "windows_request",
        format: "windows",
        mode: req.options.compression_format(),
    };
    COUNTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .note_kind(kind, u64::from(req.uncompressed_size));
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
        let mut counts = FailureCounts::default();
        assert_eq!(counts.kinds(), "");
        let kind = Kind {
            reason: "bcpack_missing_tables",
            format: "bcpack",
            mode: 7,
        };
        counts.note_kind(kind, 65536);
        counts.note_kind(kind, 4096);
        assert_eq!(
            counts.kinds(),
            " failed_requests=[bcpack_missing_tables format=bcpack mode=7 size=4096..65536 x2]"
        );
    }

    #[test]
    fn only_in_place_writes_can_leave_part_of_a_destination() {
        assert_eq!(
            written("bcpack_missing_tables", false, false, false),
            "nothing"
        );
        assert_eq!(
            written("zlib_decompress_failed", false, false, true),
            "possibly_part"
        );
        assert_eq!(
            written("zlib_decompress_failed", true, false, true),
            "nothing"
        );
        assert_eq!(written("src_eof", false, false, false), "possibly_part");
        assert_eq!(written("src_eof", false, false, true), "nothing");
        assert_eq!(written("dst_unpinned", false, false, false), "nothing");
    }
}
