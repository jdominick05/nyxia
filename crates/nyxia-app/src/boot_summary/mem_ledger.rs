//! `memory_ledger` section of `summary.json` (`#1155`, opt-in via `NYXIA_MEM_LEDGER=1`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// One memory ledger sample.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct MemoryLedgerSample {
    /// Milliseconds since the session started.
    pub(crate) t_ms: u64,
    /// Private commit minus the categories that count toward it; negative when the estimates
    /// overshoot, `null` when private commit is unavailable.
    pub(crate) unexplained_bytes: Option<i64>,
    /// Ledger values by field name. Names end in `_bytes` or `_count`; byte figures named
    /// `estimated` are computed from resource descriptions.
    pub(crate) values: BTreeMap<String, u64>,
}

/// The last sample of a session and the one with the most private commit.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct MemoryLedgerSummary {
    /// Samples taken.
    pub(crate) samples: u64,
    pub(crate) final_sample: MemoryLedgerSample,
    pub(crate) peak_private: MemoryLedgerSample,
}
