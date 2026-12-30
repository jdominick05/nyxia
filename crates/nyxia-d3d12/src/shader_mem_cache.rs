//! In-memory `ShaderCache` plumbing, single-flight coalescing, and WAL/delta tracking.
//!
//! Intentionally kept outside `TRANSLATOR_FILES` in `build.rs` (alongside
//! `shader_word_store.rs` and `spirv_rt_adapt.rs`) so cache-plumbing changes do
//! not invalidate persistent `.spvcache` files. All shader translation and
//! container dispatch remain hashed inside `src/shader.rs`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

use gantry_host_api::pipeline::ShaderStage;

#[cfg(test)]
use crate::shader::SPIRV_MAGIC;
use crate::shader::{
    CompiledSpirv, InlineStaticSampler, ParamWidthsSpec, ShaderBridgeError, ShaderCompileOptions,
    TranslatorBucket, classify_shader_bucket, compile_shader_blob_with_root_options_meta,
    stage_key,
};
use crate::shader_capture::{CapturePipelineKind, Refusal, ShaderCapture};
use crate::shader_word_store::SpirvWordStore;

/// Cache key `(blake3_digest, stage_tag)` used by [`ShaderCache`] and disk persistence.
pub type ShaderCacheKey = ([u8; 32], u8);

/// Discriminant for deterministic compilation failures stored in [`ShaderCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CachedShaderErrorKind {
    /// Input blob or container was malformed.
    Malformed = 0,
    /// Shader stage, format, or feature is unsupported.
    Unsupported = 1,
    /// DXIL (SM 6.x) shader feature is unsupported.
    UnsupportedDxil = 2,
    /// `gfx10-spv` IR or SPIR-V emission failed deterministically.
    Gfx10Spv = 3,
}

impl CachedShaderErrorKind {
    /// Decode a serialized discriminant byte.
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Malformed),
            1 => Some(Self::Unsupported),
            2 => Some(Self::UnsupportedDxil),
            3 => Some(Self::Gfx10Spv),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CachedGfx10Error {
    NotDxbc,
    Malformed(&'static str),
    Isa { offset: usize, reason: &'static str },
    Unsupported { offset: usize, what: &'static str },
}

impl CachedGfx10Error {
    fn from_shader_error(err: &gfx10_spv::ShaderError) -> Self {
        match err {
            gfx10_spv::ShaderError::NotDxbc => Self::NotDxbc,
            gfx10_spv::ShaderError::Malformed(msg) => Self::Malformed(msg),
            gfx10_spv::ShaderError::Isa { offset, reason } => Self::Isa {
                offset: *offset,
                reason,
            },
            gfx10_spv::ShaderError::Unsupported { offset, what } => Self::Unsupported {
                offset: *offset,
                what,
            },
        }
    }

    fn to_shader_error(&self) -> gfx10_spv::ShaderError {
        match self {
            Self::NotDxbc => gfx10_spv::ShaderError::NotDxbc,
            Self::Malformed(msg) => gfx10_spv::ShaderError::Malformed(msg),
            Self::Isa { offset, reason } => gfx10_spv::ShaderError::Isa {
                offset: *offset,
                reason,
            },
            Self::Unsupported { offset, what } => gfx10_spv::ShaderError::Unsupported {
                offset: *offset,
                what,
            },
        }
    }
}

/// Shared lazy slot holding a compiled entry's effective [`ParamWidthsSpec`].
pub(crate) type ParamWidthsSlot = Arc<OnceLock<ParamWidthsSpec>>;

/// Entry stored inside [`ShaderCache`] (positive compiled module or deterministic rejection).
#[derive(Clone)]
pub(crate) enum CachedShaderEntry {
    Compiled {
        bucket: TranslatorBucket,
        is_bvh: bool,
        words: SpirvWordStore,
        required_subgroup_size: Option<u32>,
        inline_static_samplers: Arc<Vec<InlineStaticSampler>>,
        param_widths: ParamWidthsSlot,
    },
    ExceededBudget {
        bucket: TranslatorBucket,
        is_bvh: bool,
        word_count: usize,
    },
    Failed {
        bucket: TranslatorBucket,
        is_bvh: bool,
        kind: CachedShaderErrorKind,
        message: String,
        static_label: Option<&'static str>,
        gfx10_error: Option<CachedGfx10Error>,
    },
}

impl CachedShaderEntry {
    pub(crate) fn bucket(&self) -> TranslatorBucket {
        match self {
            Self::Compiled { bucket, .. }
            | Self::ExceededBudget { bucket, .. }
            | Self::Failed { bucket, .. } => *bucket,
        }
    }

    pub(crate) fn is_bvh(&self) -> bool {
        match self {
            Self::Compiled { is_bvh, .. }
            | Self::ExceededBudget { is_bvh, .. }
            | Self::Failed { is_bvh, .. } => *is_bvh,
        }
    }

    pub(crate) fn new_param_widths_slot(initial: Option<ParamWidthsSpec>) -> ParamWidthsSlot {
        let slot = OnceLock::new();
        if let Some(pw) = initial {
            let _ = slot.set(pw);
        }
        Arc::new(slot)
    }

    pub(crate) fn from_disk_failure(
        bucket: TranslatorBucket,
        is_bvh: bool,
        kind: CachedShaderErrorKind,
        message: String,
    ) -> Self {
        Self::Failed {
            bucket,
            is_bvh,
            kind,
            message,
            static_label: None,
            gfx10_error: None,
        }
    }

    fn from_bridge_error(bucket: TranslatorBucket, is_bvh: bool, err: &ShaderBridgeError) -> Self {
        match err {
            ShaderBridgeError::Malformed(msg) => Self::Failed {
                bucket,
                is_bvh,
                kind: CachedShaderErrorKind::Malformed,
                message: (*msg).to_owned(),
                static_label: Some(msg),
                gfx10_error: None,
            },
            ShaderBridgeError::Unsupported(msg) => Self::Failed {
                bucket,
                is_bvh,
                kind: CachedShaderErrorKind::Unsupported,
                message: (*msg).to_owned(),
                static_label: Some(msg),
                gfx10_error: None,
            },
            ShaderBridgeError::UnsupportedDxil(msg) => Self::Failed {
                bucket,
                is_bvh,
                kind: CachedShaderErrorKind::UnsupportedDxil,
                message: (*msg).to_owned(),
                static_label: Some(msg),
                gfx10_error: None,
            },
            ShaderBridgeError::Gfx10Spv(inner) => Self::Failed {
                bucket,
                is_bvh,
                kind: CachedShaderErrorKind::Gfx10Spv,
                message: inner.to_string(),
                static_label: None,
                gfx10_error: Some(CachedGfx10Error::from_shader_error(inner)),
            },
        }
    }

    fn reconstruct_error(
        kind: CachedShaderErrorKind,
        static_label: Option<&'static str>,
        gfx10_error: Option<&CachedGfx10Error>,
    ) -> ShaderBridgeError {
        match kind {
            CachedShaderErrorKind::Malformed => ShaderBridgeError::Malformed(
                static_label.unwrap_or("cached malformed shader error"),
            ),
            CachedShaderErrorKind::Unsupported => ShaderBridgeError::Unsupported(
                static_label.unwrap_or("cached unsupported shader error"),
            ),
            CachedShaderErrorKind::UnsupportedDxil => ShaderBridgeError::UnsupportedDxil(
                static_label.unwrap_or("cached unsupported DXIL shader error"),
            ),
            CachedShaderErrorKind::Gfx10Spv => {
                let inner = gfx10_error.as_ref().map_or(
                    gfx10_spv::ShaderError::Unsupported {
                        offset: 0,
                        what: "cached gfx10-spv error",
                    },
                    |err| err.to_shader_error(),
                );
                ShaderBridgeError::Gfx10Spv(inner)
            }
        }
    }
}

/// Snapshot of runtime statistics for [`ShaderCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderCacheStats {
    /// Compiled SPIR-V entries loaded from disk.
    pub loaded_compiled: u64,
    /// Budget-exceeded negative entries loaded from disk.
    pub loaded_exceeded_budget: u64,
    /// Failed-compilation negative entries loaded from disk.
    pub loaded_failed: u64,
    /// Total cache hits (compiled + budget-exceeded + failed).
    pub hits: u64,
    /// Total cache misses (fresh compilations attempted).
    pub misses: u64,
    /// Negative cache hits on deterministic compilation failures.
    pub negative_hits: u64,
    /// Cache hits that short-circuited due to a cached budget-exceeded word count.
    pub budget_hits: u64,
    /// Total entries currently held in memory.
    pub entries: usize,
    /// Whether new entries were added since creation or last save.
    pub dirty: bool,
    /// Resident byte count of cached compiled SPIR-V payloads (compressed bytes for zstd
    /// entries, raw payload bytes for uncompressed entries).
    pub in_memory_compressed_bytes: u64,
    /// Logical uncompressed byte count of cached compiled SPIR-V payloads (`word_count * 4`).
    pub in_memory_uncompressed_bytes: u64,
}

/// Materialized snapshot of one compiled SPIR-V entry held in [`ShaderCache`].
#[derive(Clone, Debug)]
pub struct ShaderCacheCompiledSnapshot {
    /// BLAKE3 digest component of the [`ShaderCacheKey`].
    pub digest: [u8; 32],
    /// Serialized stage tag (`0` = vertex, `1` = fragment, `2` = compute, `3` = task, `4` = mesh).
    pub stage_tag: u8,
    /// Effective translator bucket that produced this entry.
    pub bucket: TranslatorBucket,
    /// Whether this entry was flagged as BVH-capable in the cache.
    pub is_bvh: bool,
    /// Logical SPIR-V word count.
    pub word_count: usize,
    /// Optional required subgroup size emitted during translation.
    pub required_subgroup_size: Option<u32>,
    /// Materialized SPIR-V words (shares the live `Arc` when resident or uncompressed).
    pub words: Arc<Vec<u32>>,
}

/// Deterministic point-in-time snapshot of [`ShaderCache`] entries for offline diagnostics.
#[derive(Clone, Debug, Default)]
pub struct ShaderCacheEntriesSnapshot {
    /// Compiled entries sorted deterministically by `(stage_tag, digest)`.
    pub compiled: Vec<ShaderCacheCompiledSnapshot>,
    /// Compiled entries whose in-memory payload failed to materialize.
    pub materialize_failed: u64,
    /// Negative `ExceededBudget` entries currently held in memory.
    pub exceeded_budget: u64,
    /// Negative `Failed` entries currently held in memory.
    pub failed: u64,
}

/// Result of resolving a shader blob through [`ShaderCache`].
pub struct ShaderCompileResult {
    /// Compiled or cached SPIR-V words (empty when `exceeded_budget_words` is `Some`).
    pub words: Arc<Vec<u32>>,
    /// Optional required subgroup size emitted by `gfx10-spv` (e.g. `Some(64)` for Wave64).
    pub required_subgroup_size: Option<u32>,
    /// Deduplicated inline constant `SQ_IMG_SAMP` descriptors lowered via `StaticSamplerSite`.
    pub inline_static_samplers: Arc<Vec<InlineStaticSampler>>,
    /// Effective [`ParamWidthsSpec`] used during emission, when known.
    /// `None` indicates an entry reloaded from a v3 disk cache without this metadata yet.
    pub param_widths: Option<ParamWidthsSpec>,
    /// Shared memoization slot backed by the cache entry's `OnceLock`.
    pub(crate) param_widths_slot: Option<ParamWidthsSlot>,
    /// `true` if returned from the in-memory BLAKE3 cache or coalesced from an in-flight leader;
    /// `false` if freshly compiled by this call.
    pub cache_hit: bool,
    /// When `Some(word_count)`, the module exceeded the requested host SPIR-V word budget
    /// (`words` is intentionally empty to avoid retaining or allocating oversized modules).
    pub exceeded_budget_words: Option<usize>,
    /// The cache's in-memory store of exactly `words`, so a holder can drop them and get them
    /// back without a second copy. `None` when `words` is empty.
    pub(crate) store: Option<SpirvWordStore>,
}

impl ShaderCompileResult {
    /// Store `spec` into the backing cache entry's shared memoization slot (first writer wins).
    pub(crate) fn memoize_param_widths(&self, spec: ParamWidthsSpec) {
        if let Some(slot) = &self.param_widths_slot {
            let _ = slot.set(spec);
        }
    }
}

/// Key for single-flight coalescing. Includes `max_words` so a waiter with a larger
/// budget (or `0` = unlimited) never reuses a leader result discarded as `ExceededBudget`.
type InFlightKey = (ShaderCacheKey, usize);

enum InFlightOutcome {
    Pending,
    Compiled {
        words: Arc<Vec<u32>>,
        store: SpirvWordStore,
        required_subgroup_size: Option<u32>,
        inline_static_samplers: Arc<Vec<InlineStaticSampler>>,
        param_widths_slot: ParamWidthsSlot,
    },
    ExceededBudget {
        word_count: usize,
        required_subgroup_size: Option<u32>,
        inline_static_samplers: Arc<Vec<InlineStaticSampler>>,
        param_widths: Option<ParamWidthsSpec>,
    },
    Failed {
        kind: CachedShaderErrorKind,
        static_label: Option<&'static str>,
        gfx10_error: Option<CachedGfx10Error>,
    },
    Panicked,
}

struct InFlightSlot {
    outcome: Mutex<InFlightOutcome>,
    ready: Condvar,
}

impl InFlightSlot {
    fn new() -> Self {
        Self {
            outcome: Mutex::new(InFlightOutcome::Pending),
            ready: Condvar::new(),
        }
    }

    fn resolve(&self, outcome: InFlightOutcome) {
        let mut guard = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        *guard = outcome;
        drop(guard);
        self.ready.notify_all();
    }

    fn wait(&self) -> Result<ShaderCompileResult, ShaderBridgeError> {
        let mut guard = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match &*guard {
                InFlightOutcome::Pending => {
                    guard = self.ready.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                InFlightOutcome::Compiled {
                    words,
                    store,
                    required_subgroup_size,
                    inline_static_samplers,
                    param_widths_slot,
                } => {
                    return Ok(ShaderCompileResult {
                        words: Arc::clone(words),
                        store: Some(store.clone()),
                        required_subgroup_size: *required_subgroup_size,
                        inline_static_samplers: Arc::clone(inline_static_samplers),
                        param_widths: param_widths_slot.get().copied(),
                        param_widths_slot: Some(Arc::clone(param_widths_slot)),
                        cache_hit: true,
                        exceeded_budget_words: None,
                    });
                }
                InFlightOutcome::ExceededBudget {
                    word_count,
                    required_subgroup_size,
                    inline_static_samplers,
                    param_widths,
                } => {
                    return Ok(ShaderCompileResult {
                        words: Arc::new(Vec::new()),
                        store: None,
                        required_subgroup_size: *required_subgroup_size,
                        inline_static_samplers: Arc::clone(inline_static_samplers),
                        param_widths: *param_widths,
                        param_widths_slot: None,
                        cache_hit: true,
                        exceeded_budget_words: Some(*word_count),
                    });
                }
                InFlightOutcome::Failed {
                    kind,
                    static_label,
                    gfx10_error,
                } => {
                    return Err(CachedShaderEntry::reconstruct_error(
                        *kind,
                        *static_label,
                        gfx10_error.as_ref(),
                    ));
                }
                InFlightOutcome::Panicked => {
                    return Err(ShaderBridgeError::Malformed("shader compilation panicked"));
                }
            }
        }
    }
}

enum CachedLookupState {
    Ready(Result<ShaderCompileResult, ShaderBridgeError>),
    NeedsMaterialize {
        store: SpirvWordStore,
        required_subgroup_size: Option<u32>,
        inline_static_samplers: Arc<Vec<InlineStaticSampler>>,
        param_widths_slot: ParamWidthsSlot,
    },
}

enum CacheLookup {
    Cached(CachedLookupState),
    Wait(Arc<InFlightSlot>),
    Lead(Arc<InFlightSlot>),
}

struct LeaderGuard<'a> {
    cache: &'a ShaderCache,
    key: ShaderCacheKey,
    bucket: TranslatorBucket,
    is_bvh: bool,
    in_flight_key: InFlightKey,
    slot: Arc<InFlightSlot>,
    allow_overwrite_compiled: bool,
    finished: bool,
}

impl LeaderGuard<'_> {
    fn finish_compiled(mut self, compiled: CompiledSpirv) -> ShaderCompileResult {
        self.finished = true;
        let raw_words = Arc::new(compiled.words);
        // Compress outside `in_flight` and `modules` locks.
        let stored_words = SpirvWordStore::from_words(Arc::clone(&raw_words));
        let result_store = stored_words.clone();
        let param_widths_slot = CachedShaderEntry::new_param_widths_slot(compiled.param_widths);
        let new_entry = CachedShaderEntry::Compiled {
            bucket: self.bucket,
            is_bvh: self.is_bvh,
            words: stored_words,
            required_subgroup_size: compiled.required_subgroup_size,
            inline_static_samplers: Arc::new(compiled.inline_static_samplers),
            param_widths: param_widths_slot,
        };
        let (required_subgroup_size, inline_static_samplers, slot_ref) = {
            // Lock order: `in_flight` -> `modules`. Publish into `modules` BEFORE
            // removing from `in_flight` and waking waiters.
            let mut in_flight = self
                .cache
                .in_flight
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut guard = self
                .cache
                .modules
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if self.allow_overwrite_compiled
                || guard
                    .get(&self.key)
                    .is_none_or(|e| matches!(e, CachedShaderEntry::ExceededBudget { .. }))
            {
                let delta_entry = new_entry.clone();
                guard.insert(self.key, new_entry.clone());
                let generation = self.cache.dirty_gen.fetch_add(1, Ordering::AcqRel) + 1;
                self.cache.push_delta(generation, self.key, delta_entry);
            }
            let out = match guard.get(&self.key) {
                Some(CachedShaderEntry::Compiled {
                    required_subgroup_size,
                    inline_static_samplers,
                    param_widths,
                    ..
                }) => (
                    *required_subgroup_size,
                    Arc::clone(inline_static_samplers),
                    Arc::clone(param_widths),
                ),
                _ => match new_entry {
                    CachedShaderEntry::Compiled {
                        required_subgroup_size,
                        inline_static_samplers,
                        param_widths,
                        ..
                    } => (required_subgroup_size, inline_static_samplers, param_widths),
                    _ => unreachable!(),
                },
            };
            drop(guard);
            in_flight.remove(&self.in_flight_key);
            out
        };
        // Leader keeps its original `Arc<Vec<u32>>` for its own result and waiters.
        self.slot.resolve(InFlightOutcome::Compiled {
            words: Arc::clone(&raw_words),
            store: result_store.clone(),
            required_subgroup_size,
            inline_static_samplers: Arc::clone(&inline_static_samplers),
            param_widths_slot: Arc::clone(&slot_ref),
        });
        ShaderCompileResult {
            words: raw_words,
            store: Some(result_store),
            required_subgroup_size,
            inline_static_samplers,
            param_widths: slot_ref.get().copied(),
            param_widths_slot: Some(slot_ref),
            cache_hit: false,
            exceeded_budget_words: None,
        }
    }

    fn finish_exceeded_budget(
        mut self,
        word_count: usize,
        required_subgroup_size: Option<u32>,
        inline_static_samplers: Vec<InlineStaticSampler>,
        param_widths: Option<ParamWidthsSpec>,
    ) -> ShaderCompileResult {
        self.finished = true;
        let inline_static_samplers = Arc::new(inline_static_samplers);
        {
            // Lock order: `in_flight` -> `modules`.
            let mut in_flight = self
                .cache
                .in_flight
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut guard = self
                .cache
                .modules
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let should_store = match guard.get(&self.key) {
                None => true,
                Some(CachedShaderEntry::ExceededBudget {
                    word_count: prev, ..
                }) => *prev != word_count,
                Some(CachedShaderEntry::Compiled { .. } | CachedShaderEntry::Failed { .. }) => {
                    false
                }
            };
            if should_store {
                let entry = CachedShaderEntry::ExceededBudget {
                    bucket: self.bucket,
                    is_bvh: self.is_bvh,
                    word_count,
                };
                let delta_entry = entry.clone();
                guard.insert(self.key, entry);
                let generation = self.cache.dirty_gen.fetch_add(1, Ordering::AcqRel) + 1;
                self.cache.push_delta(generation, self.key, delta_entry);
            }
            drop(guard);
            in_flight.remove(&self.in_flight_key);
        }
        self.slot.resolve(InFlightOutcome::ExceededBudget {
            word_count,
            required_subgroup_size,
            inline_static_samplers: Arc::clone(&inline_static_samplers),
            param_widths,
        });
        ShaderCompileResult {
            words: Arc::new(Vec::new()),
            store: None,
            required_subgroup_size,
            inline_static_samplers,
            param_widths,
            param_widths_slot: None,
            cache_hit: false,
            exceeded_budget_words: Some(word_count),
        }
    }

    fn finish_err(mut self, err: ShaderBridgeError) -> ShaderBridgeError {
        self.finished = true;
        let entry = CachedShaderEntry::from_bridge_error(self.bucket, self.is_bvh, &err);
        let outcome = match &entry {
            CachedShaderEntry::Failed {
                kind,
                static_label,
                gfx10_error,
                ..
            } => InFlightOutcome::Failed {
                kind: *kind,
                static_label: *static_label,
                gfx10_error: gfx10_error.clone(),
            },
            _ => unreachable!(),
        };
        {
            // Lock order: `in_flight` -> `modules`.
            let mut in_flight = self
                .cache
                .in_flight
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut guard = self
                .cache
                .modules
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if guard
                .get(&self.key)
                .is_none_or(|existing| matches!(existing, CachedShaderEntry::ExceededBudget { .. }))
            {
                let delta_entry = entry.clone();
                guard.insert(self.key, entry);
                let generation = self.cache.dirty_gen.fetch_add(1, Ordering::AcqRel) + 1;
                self.cache.push_delta(generation, self.key, delta_entry);
            }
            drop(guard);
            in_flight.remove(&self.in_flight_key);
        }
        self.slot.resolve(outcome);
        err
    }
}

impl Drop for LeaderGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            // Leader unwound with a panic: clean up in-flight slot without caching
            // anything and wake all waiting threads cleanly.
            {
                let mut in_flight = self
                    .cache
                    .in_flight
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                in_flight.remove(&self.in_flight_key);
            }
            self.slot.resolve(InFlightOutcome::Panicked);
        }
    }
}

/// Persistent base/WAL file linkage tracked by [`ShaderCache`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WalFileState {
    /// `base_generation` of the v5 base file on disk (`0` when no matching full-fingerprint
    /// v5 base exists yet, e.g. fresh cache or partial bucket-mismatch reload pending compaction).
    pub(crate) base_generation: u64,
    /// Byte length of the valid prefix of `<path>.wal` observed at load or last append.
    pub(crate) wal_valid_len: u64,
    /// `true` if `<path>.wal` has a truncated, corrupt, or stale tail past `wal_valid_len`
    /// that must be truncated before the next append.
    pub(crate) wal_needs_truncate: bool,
}

struct InFlightTranslateGuard<'a>(&'a AtomicU64);

impl<'a> InFlightTranslateGuard<'a> {
    fn enter(counter: &'a AtomicU64) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for InFlightTranslateGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// One translation request, as the capture stores it.
#[derive(Clone, Copy)]
struct CapturedRequest<'a> {
    key: ShaderCacheKey,
    bytes: &'a [u8],
    stage: ShaderStage,
    root_sig: Option<&'a crate::root_sig::NyrsRootSignature>,
    options: ShaderCompileOptions,
    max_words: usize,
}

impl CapturedRequest<'_> {
    fn refuse(&self, capture: &ShaderCapture, over_budget: bool, words: u64, reason: String) {
        capture.record_refusal(
            &self.key,
            self.bytes,
            self.stage,
            self.root_sig,
            &self.options,
            self.max_words,
            Refusal {
                over_budget,
                words,
                reason,
            },
        );
    }
}

/// Records a translator panic while it unwinds, so the input that caused it is not lost.
struct PanicRefusal<'a>(&'a ShaderCapture, CapturedRequest<'a>);

impl Drop for PanicRefusal<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.1
                .refuse(self.0, false, 0, "translator panicked".to_owned());
        }
    }
}

/// In-memory BLAKE3-keyed cache of compiled SPIR-V modules and deterministic rejections.
///
/// Lock ordering invariant: `self.in_flight` -> `self.modules` -> `self.delta_queue`.
/// Neither lock is held while running shader translation, disk I/O, or waiting on
/// `InFlightSlot::outcome`.
pub struct ShaderCache {
    modules: RwLock<HashMap<ShaderCacheKey, CachedShaderEntry>>,
    in_flight: Mutex<HashMap<InFlightKey, Arc<InFlightSlot>>>,
    delta_queue: Mutex<Vec<(u64, ShaderCacheKey, CachedShaderEntry)>>,
    wal_state: Mutex<WalFileState>,
    hits: AtomicU64,
    misses: AtomicU64,
    negative_hits: AtomicU64,
    budget_hits: AtomicU64,
    in_flight_compiles: AtomicU64,
    loaded_compiled: u64,
    loaded_exceeded_budget: u64,
    loaded_failed: u64,
    dirty_gen: AtomicU64,
    saved_gen: AtomicU64,
    /// Opt-in translation input capture; `None` unless it was requested.
    capture: Option<Arc<ShaderCapture>>,
    cold: crate::shader_cold_blocks::ColdSlot,
}

impl ShaderCache {
    /// The scratch file this cache's saved modules leave memory for.
    pub(crate) fn cold(&self) -> &crate::shader_cold_blocks::ColdSlot {
        &self.cold
    }

    /// Visit every compiled module with its key.
    pub(crate) fn for_each_compiled_entry(
        &self,
        mut visit: impl FnMut(&ShaderCacheKey, &SpirvWordStore),
    ) {
        for (key, entry) in self
            .modules
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
        {
            if let CachedShaderEntry::Compiled { words, .. } = entry {
                visit(key, words);
            }
        }
    }

    /// Visit the storage of every compiled module held in memory (memory ledger).
    pub(crate) fn for_each_compiled_store(&self, mut visit: impl FnMut(&SpirvWordStore)) {
        for entry in self
            .modules
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
        {
            if let CachedShaderEntry::Compiled { words, .. } = entry {
                visit(words);
            }
        }
    }

    /// Non-blocking variant of [`Self::for_each_compiled_store`]. Returns `false` if a writer
    /// holds `modules`.
    pub(crate) fn try_for_each_compiled_store(
        &self,
        mut visit: impl FnMut(&SpirvWordStore),
    ) -> bool {
        let guard = match self.modules.try_read() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        for entry in guard.values() {
            if let CachedShaderEntry::Compiled { words, .. } = entry {
                visit(words);
            }
        }
        true
    }
}

impl Default for ShaderCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ShaderCache {
    /// Create an empty shader cache.
    pub fn new() -> Self {
        Self {
            capture: crate::shader_capture::process_shader_capture(),
            ..Self::new_uncaptured()
        }
    }

    /// An empty cache that never captures, for the offline rebuild.
    pub(crate) fn new_uncaptured() -> Self {
        Self {
            modules: RwLock::new(HashMap::new()),
            in_flight: Mutex::new(HashMap::new()),
            delta_queue: Mutex::new(Vec::new()),
            wal_state: Mutex::new(WalFileState::default()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            negative_hits: AtomicU64::new(0),
            budget_hits: AtomicU64::new(0),
            in_flight_compiles: AtomicU64::new(0),
            loaded_compiled: 0,
            loaded_exceeded_budget: 0,
            loaded_failed: 0,
            dirty_gen: AtomicU64::new(0),
            saved_gen: AtomicU64::new(0),
            capture: None,
            cold: Default::default(),
        }
    }

    /// Replace the capture sink (`None` turns capture off for this cache).
    pub fn set_capture(&mut self, capture: Option<Arc<ShaderCapture>>) {
        self.capture = capture;
    }

    /// Record which shaders a guest pipeline is translated from, when capture is on.
    pub(crate) fn record_pipeline(
        &self,
        kind: CapturePipelineKind,
        root_sig: &crate::root_sig::NyrsRootSignature,
        stages: &[(ShaderStage, &[u8])],
    ) {
        if let Some(capture) = &self.capture {
            capture.record_pipeline(kind, root_sig, stages);
        }
    }

    /// The key a translation request resolves to under this build.
    pub(crate) fn cache_key(
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
        options: ShaderCompileOptions,
    ) -> ShaderCacheKey {
        Self::make_cache_key_with_bvh(bytes, expected_stage, root_sig, options).0
    }

    #[cfg(test)]
    pub(crate) fn from_loaded_entries(
        map: HashMap<ShaderCacheKey, CachedShaderEntry>,
        loaded_compiled: u64,
        loaded_exceeded_budget: u64,
        loaded_failed: u64,
    ) -> Self {
        Self::from_loaded_entries_with_wal(
            map,
            loaded_compiled,
            loaded_exceeded_budget,
            loaded_failed,
            WalFileState::default(),
        )
    }

    pub(crate) fn from_loaded_entries_with_wal(
        map: HashMap<ShaderCacheKey, CachedShaderEntry>,
        loaded_compiled: u64,
        loaded_exceeded_budget: u64,
        loaded_failed: u64,
        wal_state: WalFileState,
    ) -> Self {
        Self {
            modules: RwLock::new(map),
            in_flight: Mutex::new(HashMap::new()),
            delta_queue: Mutex::new(Vec::new()),
            wal_state: Mutex::new(wal_state),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            negative_hits: AtomicU64::new(0),
            budget_hits: AtomicU64::new(0),
            in_flight_compiles: AtomicU64::new(0),
            loaded_compiled,
            loaded_exceeded_budget,
            loaded_failed,
            dirty_gen: AtomicU64::new(0),
            saved_gen: AtomicU64::new(0),
            capture: crate::shader_capture::process_shader_capture(),
            cold: Default::default(),
        }
    }

    /// Load a persistent [`ShaderCache`] from `path` (plus any valid sibling `.wal`), falling
    /// back cleanly to an empty cache on missing, corrupt, version-mismatched,
    /// fingerprint-mismatched, or checksum-mismatched base files.
    #[must_use]
    pub fn load_from_path(
        path: &Path,
    ) -> (Self, crate::shader_disk_cache::ShaderDiskCacheLoadOutcome) {
        crate::shader_disk_cache::load_shader_cache_from_path(path)
    }

    /// Atomically persist this cache as a full chunked v5 base file at `path` if dirty.
    pub fn save_to_path(
        &self,
        path: &Path,
    ) -> std::io::Result<crate::shader_disk_cache::ShaderDiskCacheSaveOutcome> {
        crate::shader_disk_cache::save_shader_cache_to_path(self, path)
    }

    /// Persist pending cache deltas incrementally to `<path>.wal`, compacting into a fresh
    /// chunked v5 base file only when no matching v5 base exists or the WAL reaches the
    /// compaction threshold.
    pub fn checkpoint_to_path(
        &self,
        path: &Path,
    ) -> std::io::Result<crate::shader_disk_cache::ShaderDiskCacheSaveOutcome> {
        crate::shader_disk_cache::checkpoint_shader_cache_to_path(self, path)
    }

    /// Number of distinct entries (compiled + negative) currently cached.
    pub fn len(&self) -> usize {
        self.modules.read().unwrap_or_else(|p| p.into_inner()).len()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether new entries have been added since creation or the last successful save.
    pub fn is_dirty(&self) -> bool {
        self.dirty_gen.load(Ordering::Acquire) > self.saved_gen.load(Ordering::Acquire)
    }

    pub(crate) fn mark_saved(&self, generation: u64) {
        self.saved_gen.fetch_max(generation, Ordering::AcqRel);
    }

    fn push_delta(&self, generation: u64, key: ShaderCacheKey, entry: CachedShaderEntry) {
        self.delta_queue
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((generation, key, entry));
    }

    pub(crate) fn snapshot_deltas(&self) -> (u64, Vec<(ShaderCacheKey, CachedShaderEntry)>) {
        let guard = self.delta_queue.lock().unwrap_or_else(|p| p.into_inner());
        if guard.is_empty() {
            return (0, Vec::new());
        }
        let max_gen = guard.last().map_or(0, |(g, _, _)| *g);
        let items = guard.iter().map(|(_, k, e)| (*k, e.clone())).collect();
        (max_gen, items)
    }

    pub(crate) fn drain_deltas_up_to(&self, generation: u64) {
        let mut guard = self.delta_queue.lock().unwrap_or_else(|p| p.into_inner());
        guard.retain(|(g, _, _)| *g > generation);
    }

    pub(crate) fn wal_state(&self) -> WalFileState {
        *self.wal_state.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub(crate) fn set_wal_state(&self, state: WalFileState) {
        *self.wal_state.lock().unwrap_or_else(|p| p.into_inner()) = state;
    }

    pub(crate) fn snapshot_entries_with_gen(
        &self,
    ) -> (u64, Vec<(ShaderCacheKey, CachedShaderEntry)>) {
        let guard = self.modules.read().unwrap_or_else(|p| p.into_inner());
        let generation = self.dirty_gen.load(Ordering::Acquire);
        let entries = guard.iter().map(|(&k, v)| (k, v.clone())).collect();
        (generation, entries)
    }

    /// Total cache hits recorded (compiled + budget-exceeded + failed).
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Total cache misses recorded.
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// Total negative cache hits on deterministic compilation failures.
    pub fn negative_hits(&self) -> u64 {
        self.negative_hits.load(Ordering::Relaxed)
    }

    /// Total budget-exceeded short-circuit cache hits.
    pub fn budget_hits(&self) -> u64 {
        self.budget_hits.load(Ordering::Relaxed)
    }

    /// Number of leader shader translations currently in flight in this cache.
    #[must_use]
    pub fn in_flight_compiles(&self) -> u64 {
        self.in_flight_compiles.load(Ordering::Acquire)
    }

    /// Capture a deterministic sorted snapshot of all compiled entries and summary counts.
    ///
    /// Releases the internal `modules` read lock before decompressing zstd-backed payloads so
    /// concurrent cache readers are never blocked during materialization.
    #[must_use]
    pub fn compiled_entries_snapshot(&self) -> ShaderCacheEntriesSnapshot {
        let mut pending = Vec::new();
        let mut exceeded_budget = 0u64;
        let mut failed = 0u64;
        {
            let guard = self.modules.read().unwrap_or_else(|p| p.into_inner());
            for (&(digest, stage_tag), entry) in guard.iter() {
                match entry {
                    CachedShaderEntry::Compiled {
                        bucket,
                        is_bvh,
                        words,
                        required_subgroup_size,
                        ..
                    } => {
                        pending.push((
                            stage_tag,
                            digest,
                            *bucket,
                            *is_bvh,
                            words.word_count(),
                            *required_subgroup_size,
                            words.clone(),
                        ));
                    }
                    CachedShaderEntry::ExceededBudget { .. } => {
                        exceeded_budget = exceeded_budget.saturating_add(1);
                    }
                    CachedShaderEntry::Failed { .. } => {
                        failed = failed.saturating_add(1);
                    }
                }
            }
        }
        pending.sort_by_key(|(stage_tag, digest, ..)| (*stage_tag, *digest));

        let mut compiled = Vec::with_capacity(pending.len());
        let mut materialize_failed = 0u64;
        for (stage_tag, digest, bucket, is_bvh, word_count, required_subgroup_size, store) in
            pending
        {
            match store.materialize() {
                Ok(words) => compiled.push(ShaderCacheCompiledSnapshot {
                    digest,
                    stage_tag,
                    bucket,
                    is_bvh,
                    word_count,
                    required_subgroup_size,
                    words,
                }),
                Err(_) => {
                    materialize_failed = materialize_failed.saturating_add(1);
                }
            }
        }

        ShaderCacheEntriesSnapshot {
            compiled,
            materialize_failed,
            exceeded_budget,
            failed,
        }
    }

    fn stats_from_modules(
        &self,
        guard: &HashMap<ShaderCacheKey, CachedShaderEntry>,
    ) -> ShaderCacheStats {
        let mut compressed = 0u64;
        let mut uncompressed = 0u64;
        for entry in guard.values() {
            if let CachedShaderEntry::Compiled { words, .. } = entry {
                compressed = compressed.saturating_add(words.in_memory_compressed_bytes() as u64);
                uncompressed =
                    uncompressed.saturating_add(words.in_memory_uncompressed_bytes() as u64);
            }
        }
        ShaderCacheStats {
            loaded_compiled: self.loaded_compiled,
            loaded_exceeded_budget: self.loaded_exceeded_budget,
            loaded_failed: self.loaded_failed,
            hits: self.hits(),
            misses: self.misses(),
            negative_hits: self.negative_hits(),
            budget_hits: self.budget_hits(),
            entries: guard.len(),
            dirty: self.is_dirty(),
            in_memory_compressed_bytes: compressed,
            in_memory_uncompressed_bytes: uncompressed,
        }
    }

    /// Capture a point-in-time snapshot of all cache telemetry counters.
    #[must_use]
    pub fn stats(&self) -> ShaderCacheStats {
        let guard = self.modules.read().unwrap_or_else(|p| p.into_inner());
        self.stats_from_modules(&guard)
    }

    /// Non-blocking variant of [`Self::stats`]. Returns `None` immediately when a writer holds
    /// the cache's `modules` lock.
    #[must_use]
    pub fn try_stats(&self) -> Option<ShaderCacheStats> {
        let guard = match self.modules.try_read() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        Some(self.stats_from_modules(&guard))
    }

    /// Resolve a shader blob (raw SPIR-V or `NYXS` package) into SPIR-V words,
    /// caching the result by BLAKE3 digest of `bytes`.
    pub fn get_or_compile(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
    ) -> Result<Arc<Vec<u32>>, ShaderBridgeError> {
        self.get_or_compile_with_root(bytes, expected_stage, None)
    }

    /// Resolve a shader blob into SPIR-V words using an optional [`crate::root_sig::NyrsRootSignature`]
    /// for DXBC `RootBlock` layout, reporting whether the result was a cache hit.
    pub fn get_or_compile_with_root_info(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
    ) -> Result<ShaderCompileResult, ShaderBridgeError> {
        self.get_or_compile_with_root_info_and_budget(bytes, expected_stage, root_sig, 0)
    }

    /// Resolve a shader blob into SPIR-V words using an optional [`crate::root_sig::NyrsRootSignature`]
    /// for DXBC `RootBlock` layout, caching compiled modules, deterministic compilation failures,
    /// and budget-exceeded word counts without retaining oversized SPIR-V payloads.
    pub fn get_or_compile_with_root_info_and_budget(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
        max_words: usize,
    ) -> Result<ShaderCompileResult, ShaderBridgeError> {
        self.get_or_compile_with_root_options_and_budget(
            bytes,
            expected_stage,
            root_sig,
            ShaderCompileOptions::default(),
            max_words,
        )
    }

    /// Resolve a shader blob into SPIR-V words using an optional [`crate::root_sig::NyrsRootSignature`]
    /// and [`ShaderCompileOptions`], caching compiled modules, deterministic compilation failures,
    /// and budget-exceeded word counts without retaining oversized SPIR-V payloads.
    pub fn get_or_compile_with_root_options_and_budget(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
        options: ShaderCompileOptions,
        max_words: usize,
    ) -> Result<ShaderCompileResult, ShaderBridgeError> {
        self.get_or_compile_with_translator(
            bytes,
            expected_stage,
            root_sig,
            options,
            max_words,
            |norm_options| {
                compile_shader_blob_with_root_options_meta(
                    bytes,
                    expected_stage,
                    root_sig,
                    norm_options,
                )
            },
        )
    }

    fn lookup_cached_entry(
        &self,
        guard: &HashMap<ShaderCacheKey, CachedShaderEntry>,
        key: &ShaderCacheKey,
        max_words: usize,
    ) -> Option<CachedLookupState> {
        let cached = guard.get(key)?;
        match cached {
            CachedShaderEntry::Compiled {
                words,
                required_subgroup_size,
                inline_static_samplers,
                param_widths,
                ..
            } => {
                let word_count = words.word_count();
                let pw_val = param_widths.get().copied();
                let pw_slot = Arc::clone(param_widths);
                if crate::device::exceeds_host_spirv_word_budget(word_count, max_words) {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    self.budget_hits.fetch_add(1, Ordering::Relaxed);
                    return Some(CachedLookupState::Ready(Ok(ShaderCompileResult {
                        words: Arc::new(Vec::new()),
                        store: None,
                        required_subgroup_size: *required_subgroup_size,
                        inline_static_samplers: Arc::clone(inline_static_samplers),
                        param_widths: pw_val,
                        param_widths_slot: Some(pw_slot),
                        cache_hit: true,
                        exceeded_budget_words: Some(word_count),
                    })));
                }
                // Clone out the store so decompression happens after releasing `modules`.
                Some(CachedLookupState::NeedsMaterialize {
                    store: words.clone(),
                    required_subgroup_size: *required_subgroup_size,
                    inline_static_samplers: Arc::clone(inline_static_samplers),
                    param_widths_slot: pw_slot,
                })
            }
            CachedShaderEntry::ExceededBudget { word_count, .. } => {
                if crate::device::exceeds_host_spirv_word_budget(*word_count, max_words) {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    self.budget_hits.fetch_add(1, Ordering::Relaxed);
                    return Some(CachedLookupState::Ready(Ok(ShaderCompileResult {
                        words: Arc::new(Vec::new()),
                        store: None,
                        required_subgroup_size: None,
                        inline_static_samplers: Arc::new(Vec::new()),
                        param_widths: None,
                        param_widths_slot: None,
                        cache_hit: true,
                        exceeded_budget_words: Some(*word_count),
                    })));
                }
                // Budget was raised or disabled (`max_words == 0`); treat as miss and recompile.
                None
            }
            CachedShaderEntry::Failed {
                kind,
                static_label,
                gfx10_error,
                ..
            } => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                self.negative_hits.fetch_add(1, Ordering::Relaxed);
                Some(CachedLookupState::Ready(Err(
                    CachedShaderEntry::reconstruct_error(
                        *kind,
                        *static_label,
                        gfx10_error.as_ref(),
                    ),
                )))
            }
        }
    }

    /// Remove the entry at `key` if it still holds the block `compressed`.
    pub(crate) fn evict_if_same(
        &self,
        key: &ShaderCacheKey,
        compressed: &crate::shader_cold_blocks::ColdBytes,
    ) {
        let mut guard = self.modules.write().unwrap_or_else(|e| e.into_inner());
        let same = matches!(
            guard.get(key),
            Some(CachedShaderEntry::Compiled {
                words: SpirvWordStore::Zstd { compressed: cur, .. },
                ..
            }) if cur.ptr_eq(compressed)
        );
        if same {
            guard.remove(key);
        }
    }

    fn resolve_cached_state(
        &self,
        key: &ShaderCacheKey,
        state: CachedLookupState,
    ) -> Option<Result<ShaderCompileResult, ShaderBridgeError>> {
        match state {
            CachedLookupState::Ready(result) => Some(result),
            CachedLookupState::NeedsMaterialize {
                store,
                required_subgroup_size,
                inline_static_samplers,
                param_widths_slot,
            } => match store.materialize() {
                Ok(words) => {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    Some(Ok(ShaderCompileResult {
                        words,
                        store: Some(store),
                        required_subgroup_size,
                        inline_static_samplers,
                        param_widths: param_widths_slot.get().copied(),
                        param_widths_slot: Some(param_widths_slot),
                        cache_hit: true,
                        exceeded_budget_words: None,
                    }))
                }
                Err(_) => {
                    // Fail-closed: evict the corrupted entry if it is still the exact same buffer
                    // and let the caller treat this lookup as a cache miss/recompile.
                    if let SpirvWordStore::Zstd { compressed, .. } = &store {
                        self.evict_if_same(key, compressed);
                    }
                    None
                }
            },
        }
    }

    #[cfg(test)]
    fn make_cache_key(
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
        options: ShaderCompileOptions,
    ) -> (ShaderCacheKey, ShaderCompileOptions) {
        let (key, norm_options, _) =
            Self::make_cache_key_with_bvh(bytes, expected_stage, root_sig, options);
        (key, norm_options)
    }

    fn make_cache_key_with_bvh(
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
        options: ShaderCompileOptions,
    ) -> (ShaderCacheKey, ShaderCompileOptions, bool) {
        let default_base = root_sig
            .and_then(|rs| u32::try_from(rs.static_samplers.len()).ok())
            .unwrap_or(0);
        let norm_force =
            options.force_sampler_table && root_sig.is_none_or(|rs| rs.static_samplers.is_empty());
        let norm_base = options
            .inline_sampler_base_offset
            .filter(|&b| b != default_base);
        let norm_param_widths = options
            .param_widths
            .map(ParamWidthsSpec::canonicalized)
            .filter(ParamWidthsSpec::has_half);
        let compute_with_rs = expected_stage == ShaderStage::Compute && root_sig.is_some();
        let effective_force_bvh_stub = compute_with_rs
            && (options.force_bvh_stub
                || (!options.fssm_bvh_software_guest_va
                    && crate::nobc_fssm::fssm_force_bvh_stub_enabled()));
        let norm_bvh_float_mode = if compute_with_rs && !effective_force_bvh_stub {
            options.bvh_float_mode
        } else {
            gfx10_spv::spirv::BvhFloatMode::CheckedPortable
        };
        let norm_bvh_telemetry =
            compute_with_rs && !effective_force_bvh_stub && options.bvh_telemetry;
        let is_dxbc = bytes[..4] == crate::dxbc::DXBC_MAGIC;
        // Scan at most once per call for compute DXBC shaders; non-compute and non-DXBC
        // blobs cannot execute `image_bvh*_intersect_ray`. Malformed DXBC fails closed to
        // `true` so `SPIRV_BVH_EPOCH` and BVH option salts are always preserved (#978).
        let is_bvh = is_dxbc
            && expected_stage == ShaderStage::Compute
            && crate::dxbc::dxbc_compute_may_use_bvh(bytes, expected_stage);
        let would_salt_bvh = is_dxbc
            && (effective_force_bvh_stub
                || norm_bvh_float_mode == gfx10_spv::spirv::BvhFloatMode::NativeFloatPreserve
                || norm_bvh_telemetry);
        // Keep `bvh_telemetry` active on non-BVH rooted compute DXBC shaders too so `#1067` `F_va`
        // read-miss / write-protect counters instrument VA builders when `NYXIA_RT_BVH_TELEMETRY=1`,
        // while keeping `force_bvh_stub` and `bvh_float_mode` strictly BVH-only (and keeping
        // `bvh_telemetry == false` 100% unsalted / zero-overhead).
        let (effective_force_bvh_stub, norm_bvh_float_mode, norm_bvh_telemetry) =
            if would_salt_bvh && !is_bvh {
                (
                    false,
                    gfx10_spv::spirv::BvhFloatMode::CheckedPortable,
                    compute_with_rs && options.bvh_telemetry,
                )
            } else {
                (
                    effective_force_bvh_stub,
                    norm_bvh_float_mode,
                    norm_bvh_telemetry,
                )
            };
        let norm_options = ShaderCompileOptions {
            force_sampler_table: norm_force,
            inline_sampler_base_offset: norm_base,
            param_widths: norm_param_widths,
            fssm_bvh_software_guest_va: compute_with_rs
                && !effective_force_bvh_stub
                && options.fssm_bvh_software_guest_va,
            force_bvh_stub: effective_force_bvh_stub,
            bvh_float_mode: norm_bvh_float_mode,
            bvh_telemetry: norm_bvh_telemetry,
            f32_denorm_mode: options.f32_denorm_mode,
        };
        let mut hasher = blake3::Hasher::new();
        hasher.update(bytes);
        if is_dxbc {
            if let Some(rs) = root_sig {
                rs.hash_into(&mut hasher);
            }
            if norm_options.force_sampler_table || norm_options.inline_sampler_base_offset.is_some()
            {
                hasher.update(b"NYXISAMP");
                hasher.update(&[u8::from(norm_options.force_sampler_table)]);
                match norm_options.inline_sampler_base_offset {
                    Some(base) => {
                        hasher.update(&[1]);
                        hasher.update(&base.to_le_bytes());
                    }
                    None => {
                        hasher.update(&[0]);
                    }
                }
            }
            if let Some(pw) = norm_options.param_widths {
                hasher.update(b"NYXIPW\0\x01");
                hasher.update(&pw.present_mask.to_le_bytes());
                hasher.update(&pw.rows);
            }
            if is_bvh {
                hasher.update(b"NYXIBVH\0EPOCH\x01");
                hasher.update(&gfx10_spv::SPIRV_BVH_EPOCH.to_le_bytes());
            }
            if norm_options.force_bvh_stub {
                hasher.update(b"NYXIBVH\0STUB\x01");
            } else if norm_options.bvh_float_mode
                == gfx10_spv::spirv::BvhFloatMode::NativeFloatPreserve
            {
                hasher.update(b"NYXIBVH\0NATF\x01");
            }
            if norm_options.bvh_telemetry {
                hasher.update(b"NYXIBVH\0TELEM\x01");
            }
            match norm_options.f32_denorm_mode {
                gfx10_spv::spirv::F32DenormMode::Software => {}
                gfx10_spv::spirv::F32DenormMode::HardwareFtz32 => {
                    hasher.update(b"NYXIF32D\0HWFTZ\x01");
                }
            }
        }
        let digest: [u8; 32] = *hasher.finalize().as_bytes();
        let key = (digest, stage_key(expected_stage));
        (key, norm_options, is_bvh)
    }

    pub(crate) fn contains_entry(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
        options: ShaderCompileOptions,
    ) -> bool {
        if bytes.len() < 4 {
            return false;
        }
        let (key, _, _) = Self::make_cache_key_with_bvh(bytes, expected_stage, root_sig, options);
        let guard = self.modules.read().unwrap_or_else(|p| p.into_inner());
        guard.contains_key(&key)
    }

    pub(crate) fn get_or_compile_with_translator<F>(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
        options: ShaderCompileOptions,
        max_words: usize,
        translate: F,
    ) -> Result<ShaderCompileResult, ShaderBridgeError>
    where
        F: FnOnce(ShaderCompileOptions) -> Result<CompiledSpirv, ShaderBridgeError>,
    {
        if bytes.len() < 4 {
            let err = ShaderBridgeError::Malformed("shader blob shorter than 4 bytes");
            crate::skip_ledger::note_refusal(bytes, || err.to_string());
            if let Some(capture) = &self.capture {
                // Too short to have a cache key; its digest stands in.
                let key = (*blake3::hash(bytes).as_bytes(), stage_key(expected_stage));
                capture.record_input(&key, bytes, expected_stage, root_sig, &options, max_words);
                CapturedRequest {
                    key,
                    bytes,
                    stage: expected_stage,
                    root_sig,
                    options,
                    max_words,
                }
                .refuse(capture, false, 0, err.to_string());
            }
            return Err(err);
        }
        let (key, norm_options, is_bvh) =
            Self::make_cache_key_with_bvh(bytes, expected_stage, root_sig, options);
        let Some(capture) = &self.capture else {
            let result = self.resolve_keyed(key, norm_options, is_bvh, bytes, max_words, translate);
            self.note_skip_reason(&key, bytes, max_words, &result);
            return result;
        };
        let request = CapturedRequest {
            key,
            bytes,
            stage: expected_stage,
            root_sig,
            options,
            max_words,
        };
        // Hits and misses alike, so a warm launch captures everything too.
        capture.record_input(&key, bytes, expected_stage, root_sig, &options, max_words);
        let panic_refusal = PanicRefusal(capture, request);
        let result = self.resolve_keyed(key, norm_options, is_bvh, bytes, max_words, translate);
        drop(panic_refusal);
        self.note_skip_reason(&key, bytes, max_words, &result);
        match &result {
            Err(err) if !capture.knows_refusal(&key, &options, max_words) => {
                let reason = self
                    .failure_message(&key)
                    .unwrap_or_else(|| err.to_string());
                request.refuse(capture, false, 0, reason);
            }
            Err(_) => {}
            Ok(res) => {
                if let Some(words) = res.exceeded_budget_words {
                    let reason =
                        format!("{words} SPIR-V words exceed the budget of {max_words} words");
                    request.refuse(capture, true, words as u64, reason);
                }
            }
        }
        result
    }

    /// Tell the skipped-work table why this shader has no usable translation.
    fn note_skip_reason(
        &self,
        key: &ShaderCacheKey,
        bytes: &[u8],
        max_words: usize,
        result: &Result<ShaderCompileResult, ShaderBridgeError>,
    ) {
        match result {
            Err(err) => crate::skip_ledger::note_refusal(bytes, || {
                self.failure_message(key).unwrap_or_else(|| err.to_string())
            }),
            Ok(res) => {
                if let Some(words) = res.exceeded_budget_words {
                    crate::skip_ledger::note_refusal(bytes, || {
                        format!("{words} SPIR-V words exceed the budget of {max_words} words")
                    });
                }
            }
        }
    }

    /// The stored failure message of `key`, which keeps the code offset that an entry reloaded
    /// from disk no longer reconstructs.
    pub(crate) fn failure_message(&self, key: &ShaderCacheKey) -> Option<String> {
        match self
            .modules
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
        {
            Some(CachedShaderEntry::Failed { message, .. }) => Some(message.clone()),
            _ => None,
        }
    }

    fn resolve_keyed<F>(
        &self,
        key: ShaderCacheKey,
        norm_options: ShaderCompileOptions,
        is_bvh: bool,
        bytes: &[u8],
        max_words: usize,
        translate: F,
    ) -> Result<ShaderCompileResult, ShaderBridgeError>
    where
        F: FnOnce(ShaderCompileOptions) -> Result<CompiledSpirv, ShaderBridgeError>,
    {
        let bucket = classify_shader_bucket(bytes);
        let in_flight_key = (key, max_words);

        // Fast path: cache hit without touching the in-flight mutex.
        let mut evicted_corrupt = false;
        let fast_pending = {
            let guard = self.modules.read().unwrap_or_else(|p| p.into_inner());
            self.lookup_cached_entry(&guard, &key, max_words)
        };
        if let Some(state) = fast_pending {
            if let Some(result) = self.resolve_cached_state(&key, state) {
                return result;
            }
            evicted_corrupt = true;
        }

        // Single-flight miss path. Lock order: `in_flight` -> `modules`.
        loop {
            let lookup = {
                let mut in_flight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                let guard = self.modules.read().unwrap_or_else(|e| e.into_inner());
                match self.lookup_cached_entry(&guard, &key, max_words) {
                    Some(state) => CacheLookup::Cached(state),
                    None => {
                        drop(guard);
                        if let Some(slot) = in_flight.get(&in_flight_key).cloned() {
                            CacheLookup::Wait(slot)
                        } else {
                            let slot = Arc::new(InFlightSlot::new());
                            in_flight.insert(in_flight_key, Arc::clone(&slot));
                            self.misses.fetch_add(1, Ordering::Relaxed);
                            CacheLookup::Lead(slot)
                        }
                    }
                }
            };

            match lookup {
                CacheLookup::Cached(state) => {
                    if let Some(result) = self.resolve_cached_state(&key, state) {
                        return result;
                    }
                    evicted_corrupt = true;
                }
                CacheLookup::Wait(slot) => {
                    let _cost =
                        crate::frame_cost::scope(crate::frame_cost::Category::TranslateWait);
                    return slot.wait();
                }
                CacheLookup::Lead(slot) => {
                    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Translate);
                    let _in_flight_guard = InFlightTranslateGuard::enter(&self.in_flight_compiles);
                    let guard = LeaderGuard {
                        cache: self,
                        key,
                        bucket,
                        is_bvh,
                        in_flight_key,
                        slot,
                        allow_overwrite_compiled: evicted_corrupt,
                        finished: false,
                    };
                    return match translate(norm_options) {
                        Ok(compiled) => {
                            let word_count = compiled.words.len();
                            if crate::device::exceeds_host_spirv_word_budget(word_count, max_words)
                            {
                                drop(compiled.words);
                                Ok(guard.finish_exceeded_budget(
                                    word_count,
                                    compiled.required_subgroup_size,
                                    compiled.inline_static_samplers,
                                    compiled.param_widths,
                                ))
                            } else {
                                Ok(guard.finish_compiled(compiled))
                            }
                        }
                        Err(err) => Err(guard.finish_err(err)),
                    };
                }
            }
        }
    }

    /// Resolve a shader blob into SPIR-V words using an optional [`crate::root_sig::NyrsRootSignature`]
    /// for DXBC `RootBlock` layout, caching by BLAKE3 digest of `(bytes, root_sig)`.
    pub fn get_or_compile_with_root(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
    ) -> Result<Arc<Vec<u32>>, ShaderBridgeError> {
        self.get_or_compile_with_root_info(bytes, expected_stage, root_sig)
            .map(|res| res.words)
    }
}

/// Decode or compile `bytes` (raw SPIR-V or `NYXS` package) without caching.
#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_spirv_bytes() -> Vec<u8> {
        // Minimal valid 5-word SPIR-V header for cache unit tests (no GPU compilation).
        let words: [u32; 5] = [SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn shader_cache_reports_hit_and_miss_and_preserves_compat_api() {
        let cache = ShaderCache::new();
        let blob = synthetic_spirv_bytes();

        let first = cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("first compile succeeds");
        assert!(!first.cache_hit);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 0);

        let second = cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("second compile hits cache");
        assert!(second.cache_hit);
        assert_eq!(first.words, second.words);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 1);

        let compat = cache
            .get_or_compile_with_root(&blob, ShaderStage::Compute, None)
            .expect("compat call hits cache");
        assert_eq!(compat, first.words);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 2);

        // Blobs shorter than 4 bytes fail before hashing and do not affect hit/miss counters.
        let err = cache.get_or_compile_with_root_info(&[0u8; 2], ShaderStage::Compute, None);
        assert!(matches!(err, Err(ShaderBridgeError::Malformed(_))));
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 2);

        // Deterministic failure (>= 4 bytes) is negatively cached on miss, then hits without recompiling.
        let bad_blob = [0xDE, 0xAD, 0xBE, 0xEF];
        let err_bad = cache.get_or_compile_with_root_info(&bad_blob, ShaderStage::Compute, None);
        assert!(matches!(err_bad, Err(ShaderBridgeError::Unsupported(_))));
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.hits(), 2);
        assert_eq!(cache.negative_hits(), 0);
        assert!(cache.is_dirty());

        let err_bad_hit =
            cache.get_or_compile_with_root_info(&bad_blob, ShaderStage::Compute, None);
        assert!(matches!(
            err_bad_hit,
            Err(ShaderBridgeError::Unsupported(
                "unrecognized shader blob (expected SPIR-V magic, NYXS container, or DXBC container)"
            ))
        ));
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.hits(), 3);
        assert_eq!(cache.negative_hits(), 1);
    }

    #[test]
    fn shader_cache_caches_budget_exceeded_without_retaining_words_and_recompiles_when_raised() {
        let cache = ShaderCache::new();
        let blob = synthetic_spirv_bytes(); // 5 words

        let over = cache
            .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 4)
            .expect("returns budget-exceeded outcome without retaining module");
        assert!(!over.cache_hit);
        assert!(over.words.is_empty());
        assert_eq!(over.exceeded_budget_words, Some(5));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.budget_hits(), 0);

        // Subsequent lookup within the same tight budget hits cache immediately.
        let over_hit = cache
            .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 4)
            .expect("returns cached budget-exceeded outcome");
        assert!(over_hit.cache_hit);
        assert!(over_hit.words.is_empty());
        assert_eq!(over_hit.exceeded_budget_words, Some(5));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.budget_hits(), 1);

        // Raising max_words to 5 bypasses the stale budget rejection and caches the compiled module.
        let exact = cache
            .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 5)
            .expect("exact limit recompiles and caches module");
        assert!(!exact.cache_hit);
        assert_eq!(exact.exceeded_budget_words, None);
        assert_eq!(exact.words.len(), 5);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.hits(), 1);

        let hit = cache
            .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 5)
            .expect("subsequent call hits compiled cache entry");
        assert!(hit.cache_hit);
        assert_eq!(hit.exceeded_budget_words, None);
        assert_eq!(hit.words.len(), 5);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.hits(), 2);

        // Lowering max_words below the cached compiled entry still reports exceeded_budget_words.
        let lowered = cache
            .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 3)
            .expect("lowered budget short-circuits against compiled entry word count");
        assert!(lowered.cache_hit);
        assert!(lowered.words.is_empty());
        assert_eq!(lowered.exceeded_budget_words, Some(5));
        assert_eq!(cache.budget_hits(), 2);
    }

    #[test]
    fn single_flight_coalesces_eight_racing_threads_to_one_translation() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;
        use std::thread;
        use std::time::Duration;

        let cache = Arc::new(ShaderCache::new());
        let translations = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(8));
        let blob = synthetic_spirv_bytes();

        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            let t = Arc::clone(&translations);
            let b = Arc::clone(&barrier);
            let blob = blob.clone();
            handles.push(thread::spawn(move || {
                b.wait();
                c.get_or_compile_with_translator(
                    &blob,
                    ShaderStage::Compute,
                    None,
                    ShaderCompileOptions::default(),
                    0,
                    |_| {
                        t.fetch_add(1, Ordering::SeqCst);
                        thread::sleep(Duration::from_millis(40));
                        Ok(CompiledSpirv::without_subgroup_size(vec![
                            SPIRV_MAGIC,
                            0x0001_0600,
                            0,
                            1,
                            0,
                        ]))
                    },
                )
                .expect("coalesced compile succeeds")
            }));
        }

        let mut leader_count = 0usize;
        let mut waiter_count = 0usize;
        let mut first_ptr = None;
        for h in handles {
            let res = h.join().unwrap();
            if res.cache_hit {
                waiter_count += 1;
            } else {
                leader_count += 1;
            }
            let ptr = Arc::as_ptr(&res.words);
            match first_ptr {
                None => first_ptr = Some(ptr),
                Some(p) => assert_eq!(ptr, p, "all threads must share the same Arc"),
            }
            assert_eq!(res.words.len(), 5);
            assert_eq!(res.exceeded_budget_words, None);
        }

        assert_eq!(translations.load(Ordering::SeqCst), 1);
        assert_eq!(cache.misses(), 1);
        assert_eq!(leader_count, 1);
        assert_eq!(waiter_count, 7);
        assert_eq!(cache.len(), 1);

        // Follow-up call hits cache directly.
        let hit = cache
            .get_or_compile_with_translator(
                &blob,
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| unreachable!("must hit cache"),
            )
            .expect("cache hit");
        assert!(hit.cache_hit);
        assert_eq!(Arc::as_ptr(&hit.words), first_ptr.unwrap());
    }

    #[test]
    fn single_flight_fans_out_failures_and_caches_negative_entry() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;
        use std::thread;
        use std::time::Duration;

        let cache = Arc::new(ShaderCache::new());
        let translations = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(8));
        let bad_blob = vec![0xDE, 0xAD, 0xBE, 0xEF];

        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            let t = Arc::clone(&translations);
            let b = Arc::clone(&barrier);
            let blob = bad_blob.clone();
            handles.push(thread::spawn(move || {
                b.wait();
                c.get_or_compile_with_translator(
                    &blob,
                    ShaderStage::Fragment,
                    None,
                    ShaderCompileOptions::default(),
                    0,
                    |_| {
                        t.fetch_add(1, Ordering::SeqCst);
                        thread::sleep(Duration::from_millis(30));
                        Err(ShaderBridgeError::Unsupported("synthetic boom"))
                    },
                )
            }));
        }

        for h in handles {
            let res = h.join().unwrap();
            assert!(matches!(
                res,
                Err(ShaderBridgeError::Unsupported("synthetic boom"))
            ));
        }

        assert_eq!(translations.load(Ordering::SeqCst), 1);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.len(), 1);

        let neg_before = cache.negative_hits();
        let neg_hit = cache.get_or_compile_with_translator(
            &bad_blob,
            ShaderStage::Fragment,
            None,
            ShaderCompileOptions::default(),
            0,
            |_| unreachable!("must hit negative cache"),
        );
        assert!(matches!(
            neg_hit,
            Err(ShaderBridgeError::Unsupported("synthetic boom"))
        ));
        assert_eq!(cache.negative_hits(), neg_before + 1);
    }

    #[test]
    fn single_flight_leader_panic_unblocks_waiters_without_poisoning_cache() {
        use std::sync::mpsc;
        use std::thread;

        let cache = Arc::new(ShaderCache::new());
        let blob = synthetic_spirv_bytes();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (go_panic_tx, go_panic_rx) = mpsc::channel();

        let c_leader = Arc::clone(&cache);
        let b_leader = blob.clone();
        let leader = thread::spawn(move || {
            c_leader.get_or_compile_with_translator(
                &b_leader,
                ShaderStage::Vertex,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| {
                    entered_tx.send(()).unwrap();
                    go_panic_rx.recv().unwrap();
                    panic!("simulated translator panic");
                },
            )
        });

        entered_rx.recv().unwrap();
        let c_waiter = Arc::clone(&cache);
        let b_waiter = blob.clone();
        let waiter = thread::spawn(move || {
            c_waiter.get_or_compile_with_translator(
                &b_waiter,
                ShaderStage::Vertex,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| unreachable!("waiter must coalesce on leader slot"),
            )
        });

        // The map and the leader hold the slot, and the waiter once it has found it there.
        nyxia_os::test_wait::wait_until(
            nyxia_os::test_wait::DEFAULT_TIMEOUT,
            "the waiter finds the leader's slot",
            || {
                let in_flight = cache.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                in_flight.values().any(|slot| Arc::strong_count(slot) >= 3)
            },
        );
        go_panic_tx.send(()).unwrap();

        assert!(leader.join().is_err());
        let waiter_res = waiter.join().unwrap();
        assert!(matches!(
            waiter_res,
            Err(ShaderBridgeError::Malformed("shader compilation panicked"))
        ));
        assert!(cache.is_empty());

        // Subsequent call retries cleanly.
        let ok = cache
            .get_or_compile_with_translator(
                &blob,
                ShaderStage::Vertex,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| {
                    Ok(CompiledSpirv::without_subgroup_size(vec![
                        SPIRV_MAGIC,
                        0x0001_0600,
                        0,
                        1,
                        0,
                    ]))
                },
            )
            .expect("retry after panic succeeds");
        assert!(!ok.cache_hit);
        assert_eq!(ok.words.len(), 5);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn single_flight_separates_different_max_words_budgets() {
        use std::sync::mpsc;
        use std::thread;

        let cache = Arc::new(ShaderCache::new());
        let blob = synthetic_spirv_bytes(); // 5 words
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();

        // Thread A starts with a tight budget (max_words = 4) and blocks inside translate.
        let c_small = Arc::clone(&cache);
        let b_small = blob.clone();
        let t_small = thread::spawn(move || {
            c_small
                .get_or_compile_with_translator(
                    &b_small,
                    ShaderStage::Compute,
                    None,
                    ShaderCompileOptions::default(),
                    4,
                    |_| {
                        entered_tx.send(()).unwrap();
                        release_rx.recv().unwrap();
                        Ok(CompiledSpirv::without_subgroup_size(vec![
                            SPIRV_MAGIC,
                            0x0001_0600,
                            0,
                            1,
                            0,
                        ]))
                    },
                )
                .expect("small budget completes")
        });

        entered_rx.recv().unwrap();

        // Thread B has a larger budget (max_words = 5) and MUST NOT block on Thread A's
        // in-flight slot (which will discard its result as ExceededBudget).
        let large_res = cache
            .get_or_compile_with_translator(
                &blob,
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                5,
                |_| {
                    Ok(CompiledSpirv::without_subgroup_size(vec![
                        SPIRV_MAGIC,
                        0x0001_0600,
                        0,
                        1,
                        0,
                    ]))
                },
            )
            .expect("larger budget compiles independently");
        assert!(!large_res.cache_hit);
        assert_eq!(large_res.exceeded_budget_words, None);
        assert_eq!(large_res.words.len(), 5);

        // Let Thread A finish; it returns ExceededBudget to itself but MUST NOT overwrite
        // the Compiled entry stored by Thread B.
        release_tx.send(()).unwrap();
        let small_res = t_small.join().unwrap();
        assert!(!small_res.cache_hit);
        assert!(small_res.words.is_empty());
        assert_eq!(small_res.exceeded_budget_words, Some(5));

        let hit = cache
            .get_or_compile_with_translator(
                &blob,
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                5,
                |_| unreachable!("Compiled entry must not be overwritten by ExceededBudget"),
            )
            .expect("compiled entry retained");
        assert!(hit.cache_hit);
        assert_eq!(hit.words.len(), 5);
        assert_eq!(hit.exceeded_budget_words, None);
    }

    #[test]
    fn shader_cache_in_flight_compiles_returns_to_zero_on_success_error_panic_and_concurrency() {
        use std::sync::mpsc;
        use std::thread;

        let cache = Arc::new(ShaderCache::new());
        let other_cache = ShaderCache::new();
        assert_eq!(cache.in_flight_compiles(), 0);
        assert_eq!(other_cache.in_flight_compiles(), 0);

        // Two distinct shaders compiling concurrently -> in_flight_compiles() == 2,
        // isolated from `other_cache`, returning to 0 on completion.
        let (entered_tx, entered_rx) = mpsc::channel();
        let (rel1_tx, rel1_rx) = mpsc::channel();
        let (rel2_tx, rel2_rx) = mpsc::channel();

        let blob_a = vec![0x01, 0x02, 0x03, 0x04];
        let blob_b = vec![0x05, 0x06, 0x07, 0x08];

        let c1 = Arc::clone(&cache);
        let e1 = entered_tx.clone();
        let t1 = thread::spawn(move || {
            c1.get_or_compile_with_translator(
                &blob_a,
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| {
                    e1.send(()).unwrap();
                    rel1_rx.recv().unwrap();
                    Ok(CompiledSpirv::without_subgroup_size(vec![
                        SPIRV_MAGIC,
                        0x0001_0600,
                        0,
                        1,
                        0,
                    ]))
                },
            )
        });

        let c2 = Arc::clone(&cache);
        let e2 = entered_tx;
        let t2 = thread::spawn(move || {
            c2.get_or_compile_with_translator(
                &blob_b,
                ShaderStage::Fragment,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| {
                    e2.send(()).unwrap();
                    rel2_rx.recv().unwrap();
                    Err(ShaderBridgeError::Unsupported("synthetic translation fail"))
                },
            )
        });

        entered_rx.recv().unwrap();
        entered_rx.recv().unwrap();
        assert_eq!(cache.in_flight_compiles(), 2);
        assert_eq!(other_cache.in_flight_compiles(), 0);

        rel1_tx.send(()).unwrap();
        assert!(t1.join().unwrap().is_ok());
        assert_eq!(cache.in_flight_compiles(), 1);

        rel2_tx.send(()).unwrap();
        assert!(t2.join().unwrap().is_err());
        assert_eq!(cache.in_flight_compiles(), 0);

        // Panic inside leader translation also drops the RAII guard cleanly to 0.
        let c3 = Arc::clone(&cache);
        let blob_c = vec![0x09, 0x0A, 0x0B, 0x0C];
        let panic_res = thread::spawn(move || {
            let _ = c3.get_or_compile_with_translator(
                &blob_c,
                ShaderStage::Vertex,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| panic!("synthetic translate panic"),
            );
        })
        .join();
        assert!(panic_res.is_err());
        assert_eq!(cache.in_flight_compiles(), 0);
    }

    fn build_test_dxbc_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let header = 32 + chunks.len() * 4;
        let mut body = Vec::new();
        let mut offsets = Vec::new();
        for &(tag, data) in chunks {
            offsets.push((header + body.len()) as u32);
            body.extend_from_slice(tag);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
        }
        let total = (header + body.len()) as u32;
        let mut out = Vec::with_capacity(total as usize);
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&total.to_le_bytes());
        out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&body);
        out
    }

    fn build_test_nobc_dxbc(stage_kind: u32, isa_words: &[u32]) -> Vec<u8> {
        use std::io::Write as _;

        use flate2::Compression;
        use flate2::write::ZlibEncoder;

        let isa: Vec<u8> = isa_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let code_off = crate::nobc_fssm::FSSM_MIN_HEADER_BYTES;
        let code_size = isa.len();
        let code_end = code_off + code_size;
        let mut fssm = vec![0u8; code_end];
        fssm[0x00..0x04].copy_from_slice(&crate::nobc_fssm::FSSM_MAGIC);
        fssm[0x04..0x08].copy_from_slice(&crate::nobc_fssm::FSSM_VERSION.to_le_bytes());
        fssm[0x08..0x0C].copy_from_slice(&((code_end - 16) as u32).to_le_bytes());
        fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
        fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
        fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
        fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
        fssm[code_off..code_end].copy_from_slice(&isa);

        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&fssm).expect("zlib write");
        let compressed = enc.finish().expect("zlib finish");

        let mut xbch = vec![0u8; crate::nobc_fssm::XBCH_HEADER_BYTES + compressed.len()];
        xbch[0x00..0x04].copy_from_slice(&crate::nobc_fssm::XBCH_MAGIC);
        xbch[0x04..0x08].copy_from_slice(&crate::nobc_fssm::XBCH_VERSION.to_le_bytes());
        xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
        xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
        xbch[crate::nobc_fssm::XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

        let program_version = (stage_kind << 16) | (6u32 << 4);
        let total_dxil_len = 24 + crate::nobc_fssm::NOBC_MAGIC.len() + xbch.len();
        let mut dxil = Vec::with_capacity(total_dxil_len);
        dxil.extend_from_slice(&program_version.to_le_bytes());
        dxil.extend_from_slice(&(total_dxil_len.div_ceil(4) as u32).to_le_bytes());
        dxil.extend_from_slice(b"DXIL");
        dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
        dxil.extend_from_slice(&16u32.to_le_bytes());
        dxil.extend_from_slice(&(crate::nobc_fssm::NOBC_MAGIC.len() as u32).to_le_bytes());
        dxil.extend_from_slice(&crate::nobc_fssm::NOBC_MAGIC);
        dxil.extend_from_slice(&xbch);

        build_test_dxbc_container(&[(b"DXIL", &dxil)])
    }

    fn build_test_root_sig() -> crate::root_sig::NyrsRootSignature {
        crate::root_sig::NyrsRootSignature {
            parameters: vec![crate::root_sig::RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            }],
            static_samplers: Vec::new(),
        }
    }

    #[test]
    fn make_cache_key_scopes_bvh_salts_to_bvh_shaders_lazily_and_fails_closed() {
        use gfx10_spv::spirv::BvhFloatMode;

        const S_ENDPGM: u32 = crate::nobc_fssm::S_ENDPGM;
        const S_NOP_0: u32 = 0xBF80_0000;
        // MIMG `image_bvh_intersect_ray v[12:15], v[1:11], s[8:11] dmask:0xf unorm r128`.
        const IMAGE_BVH_W0: u32 = 0xF198_9F01;
        const IMAGE_BVH_W1: u32 = 0x0002_0C01;
        // MIMG `image_bvh64_intersect_ray` (opcode 0xE7 = 0xE6 + 1).
        const IMAGE_BVH64_W0: u32 = 0xF19C_9F01;

        let rs = build_test_root_sig();
        let non_bvh_cs = build_test_nobc_dxbc(5, &[S_NOP_0, S_ENDPGM]);
        let bvh_cs = build_test_nobc_dxbc(5, &[IMAGE_BVH_W0, IMAGE_BVH_W1, S_ENDPGM]);
        let bvh64_cs = build_test_nobc_dxbc(5, &[IMAGE_BVH64_W0, IMAGE_BVH_W1, S_ENDPGM]);
        let malformed_cs = {
            let mut bad = vec![0u8; 32];
            bad[..4].copy_from_slice(b"DXBC");
            bad
        };

        let opts_default = ShaderCompileOptions {
            fssm_bvh_software_guest_va: true,
            ..ShaderCompileOptions::default()
        };
        let opts_native = ShaderCompileOptions {
            fssm_bvh_software_guest_va: true,
            bvh_float_mode: BvhFloatMode::NativeFloatPreserve,
            ..ShaderCompileOptions::default()
        };
        let opts_stub = ShaderCompileOptions {
            fssm_bvh_software_guest_va: true,
            force_bvh_stub: true,
            ..ShaderCompileOptions::default()
        };

        let expected_hash =
            |bytes: &[u8], bvh_epoch: bool, salt: Option<&[u8]>| -> ShaderCacheKey {
                let mut h = blake3::Hasher::new();
                h.update(bytes);
                rs.hash_into(&mut h);
                if bvh_epoch {
                    h.update(b"NYXIBVH\0EPOCH\x01");
                    h.update(&gfx10_spv::SPIRV_BVH_EPOCH.to_le_bytes());
                }
                if let Some(tag) = salt {
                    h.update(tag);
                }
                (*h.finalize().as_bytes(), stage_key(ShaderStage::Compute))
            };

        // 1. Default CheckedPortable path scans compute DXBC once to decide `SPIRV_BVH_EPOCH`
        //    salting and the per-entry BVH flag; non-BVH shaders carry zero BVH salts.
        crate::dxbc::reset_dxbc_bvh_scan_calls();
        let (k_bvh_def, norm_bvh_def, is_bvh_flag) = ShaderCache::make_cache_key_with_bvh(
            &bvh_cs,
            ShaderStage::Compute,
            Some(&rs),
            opts_default,
        );
        assert_eq!(crate::dxbc::dxbc_bvh_scan_calls(), 1);
        assert!(is_bvh_flag);
        assert_eq!(k_bvh_def, expected_hash(&bvh_cs, true, None));
        assert_eq!(norm_bvh_def.bvh_float_mode, BvhFloatMode::CheckedPortable);
        assert!(!norm_bvh_def.force_bvh_stub);

        // 2. Non-BVH rooted compute collapses NativeFloatPreserve and stub to CheckedPortable
        //    and omits `SPIRV_BVH_EPOCH` with `is_bvh = false`.
        let (k_nb_def, _, nb_is_bvh) = ShaderCache::make_cache_key_with_bvh(
            &non_bvh_cs,
            ShaderStage::Compute,
            Some(&rs),
            opts_default,
        );
        assert!(!nb_is_bvh);
        crate::dxbc::reset_dxbc_bvh_scan_calls();
        let (k_nb_nat, norm_nb_nat) =
            ShaderCache::make_cache_key(&non_bvh_cs, ShaderStage::Compute, Some(&rs), opts_native);
        assert_eq!(crate::dxbc::dxbc_bvh_scan_calls(), 1);
        assert_eq!(k_nb_nat, k_nb_def);
        assert_eq!(k_nb_nat, expected_hash(&non_bvh_cs, false, None));
        assert_eq!(norm_nb_nat.bvh_float_mode, BvhFloatMode::CheckedPortable);
        assert!(!norm_nb_nat.force_bvh_stub);

        crate::dxbc::reset_dxbc_bvh_scan_calls();
        let (k_nb_stub, norm_nb_stub) =
            ShaderCache::make_cache_key(&non_bvh_cs, ShaderStage::Compute, Some(&rs), opts_stub);
        assert_eq!(crate::dxbc::dxbc_bvh_scan_calls(), 1);
        assert_eq!(k_nb_stub, k_nb_def);
        assert_eq!(norm_nb_stub.bvh_float_mode, BvhFloatMode::CheckedPortable);
        assert!(!norm_nb_stub.force_bvh_stub);

        // 3. BVH and BVH64 compute shaders keep exact tag bytes, `SPIRV_BVH_EPOCH`, and distinct keys.
        for bvh_blob in [&bvh_cs, &bvh64_cs] {
            let (k_def, _) = ShaderCache::make_cache_key(
                bvh_blob,
                ShaderStage::Compute,
                Some(&rs),
                opts_default,
            );
            let (k_nat, norm_nat) =
                ShaderCache::make_cache_key(bvh_blob, ShaderStage::Compute, Some(&rs), opts_native);
            let (k_stub, norm_stub) =
                ShaderCache::make_cache_key(bvh_blob, ShaderStage::Compute, Some(&rs), opts_stub);
            assert_eq!(k_def, expected_hash(bvh_blob, true, None));
            assert_eq!(
                k_nat,
                expected_hash(bvh_blob, true, Some(b"NYXIBVH\0NATF\x01"))
            );
            assert_eq!(
                k_stub,
                expected_hash(bvh_blob, true, Some(b"NYXIBVH\0STUB\x01"))
            );
            assert_ne!(k_nat, k_def);
            assert_ne!(k_stub, k_def);
            assert_ne!(k_nat, k_stub);
            assert_eq!(norm_nat.bvh_float_mode, BvhFloatMode::NativeFloatPreserve);
            assert!(norm_stub.force_bvh_stub);
        }

        // 4. Malformed DXBC fails closed and retains `SPIRV_BVH_EPOCH` and both salts.
        let (k_bad_def, _, bad_is_bvh) = ShaderCache::make_cache_key_with_bvh(
            &malformed_cs,
            ShaderStage::Compute,
            Some(&rs),
            opts_default,
        );
        assert!(bad_is_bvh);
        let (k_bad_nat, norm_bad_nat) = ShaderCache::make_cache_key(
            &malformed_cs,
            ShaderStage::Compute,
            Some(&rs),
            opts_native,
        );
        let (k_bad_stub, norm_bad_stub) =
            ShaderCache::make_cache_key(&malformed_cs, ShaderStage::Compute, Some(&rs), opts_stub);
        assert_eq!(k_bad_def, expected_hash(&malformed_cs, true, None));
        assert_eq!(
            k_bad_nat,
            expected_hash(&malformed_cs, true, Some(b"NYXIBVH\0NATF\x01"))
        );
        assert_eq!(
            k_bad_stub,
            expected_hash(&malformed_cs, true, Some(b"NYXIBVH\0STUB\x01"))
        );
        assert_eq!(
            norm_bad_nat.bvh_float_mode,
            BvhFloatMode::NativeFloatPreserve
        );
        assert!(norm_bad_stub.force_bvh_stub);

        // 5. `bvh_telemetry` salts BVH/BVH64 compute keys distinctly while keeping non-BVH and
        //    stub-forced keys unchanged.
        let opts_telem = ShaderCompileOptions {
            bvh_telemetry: true,
            ..ShaderCompileOptions::default()
        };
        let opts_telem_stub = ShaderCompileOptions {
            bvh_telemetry: true,
            force_bvh_stub: true,
            ..ShaderCompileOptions::default()
        };
        let (k_nb_telem, norm_nb_telem) =
            ShaderCache::make_cache_key(&non_bvh_cs, ShaderStage::Compute, Some(&rs), opts_telem);
        assert_eq!(
            k_nb_telem,
            expected_hash(&non_bvh_cs, false, Some(b"NYXIBVH\0TELEM\x01"))
        );
        assert!(norm_nb_telem.bvh_telemetry);
        for bvh_blob in [&bvh_cs, &bvh64_cs] {
            let (k_def, _) = ShaderCache::make_cache_key(
                bvh_blob,
                ShaderStage::Compute,
                Some(&rs),
                opts_default,
            );
            let (k_telem, norm_telem) =
                ShaderCache::make_cache_key(bvh_blob, ShaderStage::Compute, Some(&rs), opts_telem);
            let (k_telem_stub, norm_telem_stub) = ShaderCache::make_cache_key(
                bvh_blob,
                ShaderStage::Compute,
                Some(&rs),
                opts_telem_stub,
            );
            assert_eq!(
                k_telem,
                expected_hash(bvh_blob, true, Some(b"NYXIBVH\0TELEM\x01"))
            );
            assert_ne!(k_telem, k_def);
            assert!(norm_telem.bvh_telemetry);
            assert_eq!(
                k_telem_stub,
                expected_hash(bvh_blob, true, Some(b"NYXIBVH\0STUB\x01"))
            );
            assert!(!norm_telem_stub.bvh_telemetry);
        }

        // 6. `F32DenormMode::HardwareFtz32` salts DXBC keys distinctly from `Software`.
        let opts_hw_ftz = ShaderCompileOptions {
            f32_denorm_mode: gfx10_spv::spirv::F32DenormMode::HardwareFtz32,
            ..ShaderCompileOptions::default()
        };
        let (k_nb_sw, _) = ShaderCache::make_cache_key(
            &non_bvh_cs,
            ShaderStage::Compute,
            Some(&rs),
            ShaderCompileOptions::default(),
        );
        let (k_nb_hw, norm_nb_hw) =
            ShaderCache::make_cache_key(&non_bvh_cs, ShaderStage::Compute, Some(&rs), opts_hw_ftz);
        assert_eq!(k_nb_sw, expected_hash(&non_bvh_cs, false, None));
        assert_eq!(
            k_nb_hw,
            expected_hash(&non_bvh_cs, false, Some(b"NYXIF32D\0HWFTZ\x01"))
        );
        assert_ne!(k_nb_hw, k_nb_sw);
        assert_eq!(
            norm_nb_hw.f32_denorm_mode,
            gfx10_spv::spirv::F32DenormMode::HardwareFtz32
        );
        // Feature-off host resolution always falls back to `Software` (even with `hw_ftz` override).
        assert_eq!(crate::nobc_fssm::parse_f32_denorm_mode_override(None), None);
        assert_eq!(
            crate::nobc_fssm::parse_f32_denorm_mode_override(Some(" software ")),
            Some(gfx10_spv::spirv::F32DenormMode::Software)
        );
        assert_eq!(
            crate::nobc_fssm::parse_f32_denorm_mode_override(Some(" HW_FTZ ")),
            Some(gfx10_spv::spirv::F32DenormMode::HardwareFtz32)
        );
        assert_eq!(
            crate::nobc_fssm::parse_f32_denorm_mode_override(Some("invalid")),
            None
        );
        assert_eq!(
            crate::nobc_fssm::resolve_f32_denorm_mode(None, false),
            gfx10_spv::spirv::F32DenormMode::Software
        );
        assert_eq!(
            crate::nobc_fssm::resolve_f32_denorm_mode(
                Some(gfx10_spv::spirv::F32DenormMode::HardwareFtz32),
                false,
            ),
            gfx10_spv::spirv::F32DenormMode::Software
        );
        assert_eq!(
            crate::nobc_fssm::resolve_f32_denorm_mode(None, true),
            gfx10_spv::spirv::F32DenormMode::HardwareFtz32
        );
        assert_eq!(
            crate::nobc_fssm::resolve_f32_denorm_mode(
                Some(gfx10_spv::spirv::F32DenormMode::Software),
                true,
            ),
            gfx10_spv::spirv::F32DenormMode::Software
        );
    }

    fn large_repetitive_spirv_words(word_count: usize, tag: u32) -> Vec<u32> {
        let mut words = vec![SPIRV_MAGIC, 0x0001_0600, tag, 1, 0];
        let pattern = [0x0004_0015u32, 0x0001_0000, 0x0002_0020, 0x0000_0042];
        while words.len() < word_count {
            words.push(pattern[words.len() % pattern.len()]);
        }
        words
    }

    fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    #[test]
    fn budget_hit_on_compressed_entry_does_not_decompress() {
        let cache = ShaderCache::new();
        let words = large_repetitive_spirv_words(2048, 1); // 8 KiB
        let blob = words_to_le_bytes(&words);
        let (key, _) = ShaderCache::make_cache_key(
            &blob,
            ShaderStage::Compute,
            None,
            ShaderCompileOptions::default(),
        );

        // Store a corrupt Zstd payload whose word_count exceeds max_words. If lookup attempted
        // to decompress before checking the word budget, it would evict and recompile.
        {
            let mut guard = cache.modules.write().unwrap_or_else(|e| e.into_inner());
            guard.insert(
                key,
                CachedShaderEntry::Compiled {
                    bucket: TranslatorBucket::Raw,
                    is_bvh: false,
                    words: SpirvWordStore::Zstd {
                        compressed: b"corrupt-zstd-frame".as_slice().into(),
                        word_count: 2048,
                        live: Default::default(),
                    },
                    required_subgroup_size: None,
                    inline_static_samplers: Arc::new(Vec::new()),
                    param_widths: CachedShaderEntry::new_param_widths_slot(None),
                },
            );
        }

        let res = cache
            .get_or_compile_with_translator(
                &blob,
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                1024,
                |_| unreachable!("budget hit must not decompress or recompile"),
            )
            .expect("budget hit succeeds without decompression");
        assert!(res.cache_hit);
        assert!(res.words.is_empty());
        assert_eq!(res.exceeded_budget_words, Some(2048));
        assert_eq!(cache.budget_hits(), 1);
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.misses(), 0);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn corrupt_zstd_entry_is_evicted_and_recompiled_fail_closed() {
        let cache = ShaderCache::new();
        let expected_words = large_repetitive_spirv_words(2048, 9);
        let blob = words_to_le_bytes(&expected_words);
        let (key, _) = ShaderCache::make_cache_key(
            &blob,
            ShaderStage::Compute,
            None,
            ShaderCompileOptions::default(),
        );

        {
            let mut guard = cache.modules.write().unwrap_or_else(|e| e.into_inner());
            guard.insert(
                key,
                CachedShaderEntry::Compiled {
                    bucket: TranslatorBucket::Raw,
                    is_bvh: false,
                    words: SpirvWordStore::Zstd {
                        compressed: b"corrupt-zstd-payload".as_slice().into(),
                        word_count: expected_words.len(),
                        live: Default::default(),
                    },
                    required_subgroup_size: None,
                    inline_static_samplers: Arc::new(Vec::new()),
                    param_widths: CachedShaderEntry::new_param_widths_slot(None),
                },
            );
        }

        // First lookup fails decompression, evicts the corrupt entry, and recompiles cleanly.
        let healed = cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("corrupt entry recompiles cleanly");
        assert!(!healed.cache_hit);
        assert_eq!(*healed.words, expected_words);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.len(), 1);

        // Subsequent lookup hits the healed compressed entry and returns bit-identical words.
        let hit = cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("healed entry hits cache");
        assert!(hit.cache_hit);
        assert_eq!(*hit.words, expected_words);
        assert_eq!(cache.hits(), 1);
    }

    #[test]
    fn single_flight_large_compressed_leader_and_waiters_share_original_arc() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;
        use std::thread;
        use std::time::Duration;

        let cache = Arc::new(ShaderCache::new());
        let translations = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(8));
        let expected_words = large_repetitive_spirv_words(4096, 17); // 16 KiB
        let blob = words_to_le_bytes(&expected_words);

        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            let t = Arc::clone(&translations);
            let b = Arc::clone(&barrier);
            let blob = blob.clone();
            let words = expected_words.clone();
            handles.push(thread::spawn(move || {
                b.wait();
                c.get_or_compile_with_translator(
                    &blob,
                    ShaderStage::Compute,
                    None,
                    ShaderCompileOptions::default(),
                    0,
                    |_| {
                        t.fetch_add(1, Ordering::SeqCst);
                        thread::sleep(Duration::from_millis(40));
                        Ok(CompiledSpirv::without_subgroup_size(words))
                    },
                )
                .expect("coalesced large compile succeeds")
            }));
        }

        let mut first_ptr = None;
        let mut leader_count = 0usize;
        let mut waiter_count = 0usize;
        for h in handles {
            let res = h.join().unwrap();
            if res.cache_hit {
                waiter_count += 1;
            } else {
                leader_count += 1;
            }
            let ptr = Arc::as_ptr(&res.words);
            match first_ptr {
                None => first_ptr = Some(ptr),
                Some(p) => assert_eq!(ptr, p, "leader and waiters must share the original Arc"),
            }
            assert_eq!(*res.words, expected_words);
        }

        assert_eq!(translations.load(Ordering::SeqCst), 1);
        assert_eq!(leader_count, 1);
        assert_eq!(waiter_count, 7);

        let stats = cache.stats();
        assert_eq!(stats.in_memory_uncompressed_bytes, (4096 * 4) as u64);
        assert!(
            stats.in_memory_compressed_bytes < stats.in_memory_uncompressed_bytes / 2,
            "expected >2x compression, got {} / {}",
            stats.in_memory_compressed_bytes,
            stats.in_memory_uncompressed_bytes
        );

        // Subsequent cache hit decompresses to bit-identical words.
        let hit = cache
            .get_or_compile_with_translator(
                &blob,
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| unreachable!("must hit cache"),
            )
            .expect("compressed cache hit");
        assert!(hit.cache_hit);
        assert_eq!(*hit.words, expected_words);
    }

    #[test]
    fn hits_on_a_compressed_module_share_words_only_while_someone_holds_them() {
        let cache = ShaderCache::new();
        let words = large_repetitive_spirv_words(2048, 21);
        let blob = words_to_le_bytes(&words);
        let get = || {
            cache
                .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
                .expect("compile or hit")
        };

        let leader = get();
        let first_hit = get();
        assert!(first_hit.cache_hit);
        assert!(Arc::ptr_eq(&leader.words, &first_hit.words));
        let released = Arc::downgrade(&leader.words);
        drop((leader, first_hit));
        assert!(released.upgrade().is_none());

        let a = get();
        let b = get();
        assert!(a.cache_hit && b.cache_hit);
        assert!(Arc::ptr_eq(&a.words, &b.words));
        assert_eq!(*a.words, words);
    }

    #[test]
    fn stats_reports_compressed_ratio_on_large_repetitive_module() {
        let cache = ShaderCache::new();
        let words = large_repetitive_spirv_words(8192, 5); // 32 KiB
        let blob = words_to_le_bytes(&words);

        let compiled = cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("compile large repetitive module");
        assert!(!compiled.cache_hit);
        assert_eq!(*compiled.words, words);

        let stats = cache.stats();
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.in_memory_uncompressed_bytes, (8192 * 4) as u64);
        assert!(
            stats.in_memory_compressed_bytes < stats.in_memory_uncompressed_bytes / 2,
            "expected compressed ({}) < uncompressed / 2 ({})",
            stats.in_memory_compressed_bytes,
            stats.in_memory_uncompressed_bytes / 2
        );

        // Second insert of the same key (already cached) does not drift stats.
        let _ = cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("cache hit");
        let stats_after = cache.stats();
        assert_eq!(
            stats_after.in_memory_compressed_bytes,
            stats.in_memory_compressed_bytes
        );
        assert_eq!(
            stats_after.in_memory_uncompressed_bytes,
            stats.in_memory_uncompressed_bytes
        );
    }

    #[test]
    fn compiled_entries_snapshot_is_sorted_counts_negatives_and_round_trips_v6_disk_cache() {
        let dir =
            std::env::temp_dir().join(format!("nyxia-shader-snapshot-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cache_path = dir.join("test.spvcache");

        let cache = ShaderCache::new();
        let vs_words = vec![SPIRV_MAGIC, 0x0001_0600, 10, 1, 0];
        let ps_words = vec![SPIRV_MAGIC, 0x0001_0600, 20, 1, 0];
        let cs_words = large_repetitive_spirv_words(2048, 30);
        let vs_blob = words_to_le_bytes(&vs_words);
        let ps_blob = words_to_le_bytes(&ps_words);
        let cs_blob = words_to_le_bytes(&cs_words);

        cache
            .get_or_compile_with_root_info(&cs_blob, ShaderStage::Compute, None)
            .expect("compile compute");
        cache
            .get_or_compile_with_root_info(&ps_blob, ShaderStage::Fragment, None)
            .expect("compile fragment");
        cache
            .get_or_compile_with_root_info(&vs_blob, ShaderStage::Vertex, None)
            .expect("compile vertex");

        // Add one ExceededBudget entry and one Failed entry.
        let mut big_words = vec![SPIRV_MAGIC, 0x0001_0600, 40, 1, 0];
        big_words.resize(64, 0x0001_0000);
        let big_blob = words_to_le_bytes(&big_words);
        let over = cache
            .get_or_compile_with_root_info_and_budget(&big_blob, ShaderStage::Compute, None, 16)
            .expect("exceeded budget result");
        assert!(over.exceeded_budget_words.is_some());

        let bad_blob = vec![0xDE, 0xAD, 0xBE, 0xEF];
        assert!(
            cache
                .get_or_compile_with_root_info(&bad_blob, ShaderStage::Compute, None)
                .is_err()
        );

        let save = cache.save_to_path(&cache_path).expect("save v6 cache");
        assert!(save.saved);

        let (reloaded, outcome) = ShaderCache::load_from_path(&cache_path);
        assert_eq!(
            outcome.status,
            crate::shader_disk_cache::ShaderDiskCacheLoadStatus::Loaded
        );
        assert_eq!(outcome.loaded_compiled, 3);
        assert_eq!(outcome.loaded_exceeded_budget, 1);
        assert_eq!(outcome.loaded_failed, 1);
        assert_eq!(
            outcome.dropped_by_bucket,
            [0; crate::TRANSLATOR_BUCKET_COUNT]
        );

        let snap = reloaded.compiled_entries_snapshot();
        assert_eq!(snap.compiled.len(), 3);
        assert_eq!(snap.materialize_failed, 0);
        assert_eq!(snap.exceeded_budget, 1);
        assert_eq!(snap.failed, 1);
        // Sorted deterministically by (stage_tag, digest): Vertex(0), Fragment(1), Compute(2).
        assert_eq!(snap.compiled[0].stage_tag, stage_key(ShaderStage::Vertex));
        assert_eq!(*snap.compiled[0].words, vs_words);
        assert_eq!(snap.compiled[1].stage_tag, stage_key(ShaderStage::Fragment));
        assert_eq!(*snap.compiled[1].words, ps_words);
        assert_eq!(snap.compiled[2].stage_tag, stage_key(ShaderStage::Compute));
        assert_eq!(snap.compiled[2].word_count, 2048);
        assert_eq!(*snap.compiled[2].words, cs_words);

        // Corrupt zstd entry is counted as materialize_failed without panicking.
        let mut corrupt_map = HashMap::new();
        corrupt_map.insert(
            ([0xAA; 32], stage_key(ShaderStage::Compute)),
            CachedShaderEntry::Compiled {
                bucket: TranslatorBucket::Raw,
                is_bvh: false,
                words: SpirvWordStore::Zstd {
                    compressed: b"not-valid-zstd".as_slice().into(),
                    word_count: 1024,
                    live: Default::default(),
                },
                required_subgroup_size: None,
                inline_static_samplers: Arc::new(Vec::new()),
                param_widths: CachedShaderEntry::new_param_widths_slot(None),
            },
        );
        let corrupt_cache = ShaderCache::from_loaded_entries(corrupt_map, 1, 0, 0);
        let corrupt_snap = corrupt_cache.compiled_entries_snapshot();
        assert!(corrupt_snap.compiled.is_empty());
        assert_eq!(corrupt_snap.materialize_failed, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
