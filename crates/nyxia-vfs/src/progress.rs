//! Reusable progress reporting and cancellation primitives for `.szvd` operations.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Lightweight, cloneable cancellation signal shared across worker threads.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    /// Create a new uncancelled token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cancellation of any operation observing this token.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Return `true` if cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// Active phase of a long-running `.szvd` pack or verify operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ProgressPhase {
    /// Traversing input directories and reading file metadata.
    #[default]
    Scanning,
    /// Streaming, hashing, deduplicating, and compressing file chunks.
    Packing,
    /// Writing chunk table, manifest, Merkle tree, and finalizing container.
    Finalizing,
    /// Checking container headers, Merkle tree, and chunk payload integrity.
    Verifying,
}

/// Point-in-time progress snapshot emitted by streaming `.szvd` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProgressSnapshot {
    /// Current operation phase.
    pub phase: ProgressPhase,
    /// Number of files completed so far.
    pub files_done: u64,
    /// Total number of files in scope.
    pub files_total: u64,
    /// Logical uncompressed bytes processed so far.
    pub bytes_done: u64,
    /// Total logical uncompressed bytes expected.
    pub bytes_total: u64,
    /// Logical chunks processed so far.
    pub chunks_done: u64,
    /// Total logical chunks expected.
    pub chunks_total: u64,
    /// Physical bytes written to the output container so far.
    pub written_bytes: u64,
    /// All-zero chunks encountered so far.
    pub zero_chunks: u64,
    /// Duplicate chunks deduplicated against earlier entries so far.
    pub dedup_chunks: u64,
    /// Chunks resolved as `ParentRef` against the base container so far.
    pub parent_ref_chunks: u64,
}
