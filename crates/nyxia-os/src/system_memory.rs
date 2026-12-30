//! Total and free memory of the whole host, as far as the system says.

/// Physical memory and commit of the whole host, in bytes. `None`: the system gives no answer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SystemMemoryStatus {
    /// Installed physical memory.
    pub total_physical_bytes: Option<u64>,
    /// Physical memory that can be had without swapping.
    pub available_physical_bytes: Option<u64>,
    /// Commit that can still be charged. On Linux this is `CommitLimit - Committed_AS`, which the
    /// kernel only enforces under strict overcommit (`vm.overcommit_memory = 2`).
    pub available_commit_bytes: Option<u64>,
}

/// The host's memory figures.
pub trait HostSystemMemory: Send + Sync {
    /// Read the figures now. A field the system has no answer for stays `None`, and a host without
    /// any query keeps this default.
    fn status(&self) -> SystemMemoryStatus {
        SystemMemoryStatus::default()
    }
}

/// [`HostSystemMemory`] of a host this crate has no query for.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnknownSystemMemory;

impl HostSystemMemory for UnknownSystemMemory {}

/// Read the figures out of the text of Linux `/proc/meminfo`, which counts in KiB.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_meminfo(text: &str) -> SystemMemoryStatus {
    let field = |key: &str| {
        text.lines()
            .find_map(|line| line.strip_prefix(key))?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()?
            .checked_mul(1024)
    };
    SystemMemoryStatus {
        total_physical_bytes: field("MemTotal:"),
        available_physical_bytes: field("MemAvailable:"),
        available_commit_bytes: field("CommitLimit:")
            .zip(field("Committed_AS:"))
            .map(|(limit, used)| limit.saturating_sub(used)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_host_without_a_query_answers_unknown() {
        assert_eq!(
            UnknownSystemMemory.status(),
            SystemMemoryStatus {
                total_physical_bytes: None,
                available_physical_bytes: None,
                available_commit_bytes: None,
            }
        );
    }

    #[test]
    fn meminfo_is_read_in_bytes() {
        let status = parse_meminfo(
            "MemTotal:       32000 kB\nMemFree:  10 kB\nMemAvailable:   12000 kB\n\
             CommitLimit:    20000 kB\nCommitted_AS:   5000 kB\n",
        );
        assert_eq!(status.total_physical_bytes, Some(32_000 * 1024));
        assert_eq!(status.available_physical_bytes, Some(12_000 * 1024));
        assert_eq!(status.available_commit_bytes, Some(15_000 * 1024));
    }

    #[test]
    fn a_figure_meminfo_lacks_stays_unknown() {
        // Kernels before 3.14 have no `MemAvailable`; commit needs both of its lines.
        let status = parse_meminfo("MemTotal: 32000 kB\nCommitLimit: 20000 kB\n");
        assert_eq!(status.total_physical_bytes, Some(32_000 * 1024));
        assert_eq!(status.available_physical_bytes, None);
        assert_eq!(status.available_commit_bytes, None);
    }

    #[test]
    fn committing_past_the_limit_leaves_no_commit_rather_than_wrapping() {
        let status = parse_meminfo("CommitLimit: 10 kB\nCommitted_AS: 30 kB\n");
        assert_eq!(status.available_commit_bytes, Some(0));
    }

    #[test]
    fn this_host_answers_as_its_platform_can() {
        let status = crate::default_system_memory().status();
        if cfg!(any(windows, target_os = "linux")) {
            let total = status.total_physical_bytes.expect("total");
            let available = status.available_physical_bytes.expect("available");
            assert!(total > 0 && available <= total);
            assert!(status.available_commit_bytes.is_some());
        } else {
            assert_eq!(status, SystemMemoryStatus::default());
        }
    }
}
