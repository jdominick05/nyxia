use super::super::*;

/// Maximum number of unique `fssm_sgpr_diag` lines emitted per stage per process.
pub const MAX_FSSM_SGPR_DIAG_LINES: u32 = 64;

/// Maximum number of unique `fssm_hdr_diag` lines emitted per stage per process.
pub const MAX_FSSM_HDR_DIAG_LINES: u32 = 48;

/// Maximum number of unique `fssm_vgpr_diag` lines emitted per stage per process.
pub const MAX_FSSM_VGPR_DIAG_LINES: u32 = 32;

/// Maximum number of unique `fssm_exp_target_diag` lines emitted per stage per process.
pub const MAX_FSSM_EXP_TARGET_DIAG_LINES: u32 = 32;

/// Maximum number of unique `fssm_spv_err_diag` lines emitted per stage per process.
pub const MAX_FSSM_SPV_ERR_DIAG_LINES: u32 = 64;

/// Maximum number of `fssm_spv_err_diag` samples emitted per normalized
/// `(stage, phase, normalized_err)` signature within each stage's budget.
pub const MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG: u32 = 4;

pub(in super::super) struct DiagDeduper<K> {
    cap: u32,
    emitted: AtomicU32,
    seen: OnceLock<Mutex<HashSet<K>>>,
}

impl<K: Eq + Hash> DiagDeduper<K> {
    pub(in super::super) const fn new(cap: u32) -> Self {
        Self {
            cap,
            emitted: AtomicU32::new(0),
            seen: OnceLock::new(),
        }
    }

    #[inline]
    pub(in super::super) fn is_full(&self) -> bool {
        self.emitted.load(Ordering::Relaxed) >= self.cap
    }

    pub(in super::super) fn try_acquire(&self, key: K) -> bool {
        if self.is_full() {
            return false;
        }
        let seen = self.seen.get_or_init(|| Mutex::new(HashSet::new()));
        let mut guard = seen.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() as u32 >= self.cap {
            self.emitted.store(self.cap, Ordering::Release);
            return false;
        }
        if !guard.insert(key) {
            return false;
        }
        self.emitted.store(guard.len() as u32, Ordering::Release);
        true
    }

    #[cfg(test)]
    pub(in super::super) fn emitted_count(&self) -> u32 {
        self.emitted.load(Ordering::Relaxed)
    }
}

const STAGE_DIAG_BUCKETS: usize = 5; // Vertex, Fragment, Compute, Mesh, Unknown

#[inline]
const fn stage_diag_bucket(stage: Option<ShaderStage>) -> usize {
    match stage {
        Some(ShaderStage::Vertex) => 0,
        Some(ShaderStage::Fragment) => 1,
        Some(ShaderStage::Compute) => 2,
        Some(ShaderStage::Mesh) => 3,
        _ => 4,
    }
}

pub(in super::super) struct StagedDiagDeduper<K> {
    per_stage: [DiagDeduper<K>; STAGE_DIAG_BUCKETS],
}

impl<K: Eq + Hash> StagedDiagDeduper<K> {
    pub(in super::super) const fn new(cap_per_stage: u32) -> Self {
        Self {
            per_stage: [
                DiagDeduper::new(cap_per_stage),
                DiagDeduper::new(cap_per_stage),
                DiagDeduper::new(cap_per_stage),
                DiagDeduper::new(cap_per_stage),
                DiagDeduper::new(cap_per_stage),
            ],
        }
    }

    #[inline]
    pub(in super::super) fn is_full(&self, stage: Option<ShaderStage>) -> bool {
        self.per_stage[stage_diag_bucket(stage)].is_full()
    }

    pub(in super::super) fn try_acquire(&self, stage: Option<ShaderStage>, key: K) -> bool {
        self.per_stage[stage_diag_bucket(stage)].try_acquire(key)
    }

    #[cfg(test)]
    pub(in super::super) fn emitted_count(&self, stage: Option<ShaderStage>) -> u32 {
        self.per_stage[stage_diag_bucket(stage)].emitted_count()
    }
}

/// Normalize hex PC offsets (`at 0x[0-9a-fA-F]+:`) in a `gfx10-spv` error
/// message to `at 0x<pc>:` so repeated error classes at different PCs group
/// under a single deduplication signature.
#[must_use]
pub fn normalize_spv_err_for_dedup(err: &str) -> String {
    const PREFIX: &str = "at 0x";
    let mut out = String::with_capacity(err.len());
    let mut rest = err;
    while let Some(pos) = rest.find(PREFIX) {
        out.push_str(&rest[..pos]);
        let after_prefix = &rest[pos + PREFIX.len()..];
        let hex_len = after_prefix
            .bytes()
            .take_while(|b| b.is_ascii_hexdigit())
            .count();
        if hex_len > 0 && after_prefix.as_bytes().get(hex_len) == Some(&b':') {
            out.push_str("at 0x<pc>:");
            rest = &after_prefix[hex_len + 1..];
        } else {
            out.push_str(PREFIX);
            rest = after_prefix;
        }
    }
    out.push_str(rest);
    out
}

type SpvErrSigKey = (&'static str, &'static str, String, String);
type SpvErrHdrFingerprint = (u32, usize, usize, u32, u32, Option<([u32; 3], u32)>);
type SpvErrExactKey = (&'static str, &'static str, String, SpvErrHdrFingerprint);

struct SpvErrStageState {
    cap: u32,
    max_per_sig: u32,
    emitted: u32,
    exact_seen: HashSet<SpvErrExactKey>,
    sig_counts: HashMap<SpvErrSigKey, u32>,
}

impl SpvErrStageState {
    fn new(cap: u32, max_per_sig: u32) -> Self {
        Self {
            cap,
            max_per_sig,
            emitted: 0,
            exact_seen: HashSet::new(),
            sig_counts: HashMap::new(),
        }
    }

    fn try_acquire(
        &mut self,
        exact_key: SpvErrExactKey,
        sig_key: SpvErrSigKey,
    ) -> Option<(u32, u32)> {
        if self.emitted >= self.cap {
            return None;
        }
        if self.exact_seen.contains(&exact_key) {
            return None;
        }
        let count = self.sig_counts.get(&sig_key).copied().unwrap_or(0);
        if count >= self.max_per_sig {
            return None;
        }
        let sample = count + 1;
        self.exact_seen.insert(exact_key);
        self.sig_counts.insert(sig_key, sample);
        self.emitted += 1;
        Some((sample, self.max_per_sig))
    }
}

struct SpvErrStageSlot {
    cap: u32,
    max_per_sig: u32,
    emitted: AtomicU32,
    state: OnceLock<Mutex<SpvErrStageState>>,
}

impl SpvErrStageSlot {
    const fn new(cap: u32, max_per_sig: u32) -> Self {
        Self {
            cap,
            max_per_sig,
            emitted: AtomicU32::new(0),
            state: OnceLock::new(),
        }
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.emitted.load(Ordering::Relaxed) >= self.cap
    }

    fn try_acquire(&self, exact_key: SpvErrExactKey, sig_key: SpvErrSigKey) -> Option<(u32, u32)> {
        if self.is_full() {
            return None;
        }
        let state = self
            .state
            .get_or_init(|| Mutex::new(SpvErrStageState::new(self.cap, self.max_per_sig)));
        let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
        let res = guard.try_acquire(exact_key, sig_key);
        if guard.emitted >= self.cap || res.is_some() {
            self.emitted.store(guard.emitted, Ordering::Release);
        }
        res
    }
}

pub(in super::super) struct SpvErrDiagDeduper {
    per_stage: [SpvErrStageSlot; STAGE_DIAG_BUCKETS],
}

impl SpvErrDiagDeduper {
    pub(in super::super) const fn new(cap_per_stage: u32, max_per_sig: u32) -> Self {
        Self {
            per_stage: [
                SpvErrStageSlot::new(cap_per_stage, max_per_sig),
                SpvErrStageSlot::new(cap_per_stage, max_per_sig),
                SpvErrStageSlot::new(cap_per_stage, max_per_sig),
                SpvErrStageSlot::new(cap_per_stage, max_per_sig),
                SpvErrStageSlot::new(cap_per_stage, max_per_sig),
            ],
        }
    }

    #[inline]
    pub(in super::super) fn is_full(&self, stage: Option<ShaderStage>) -> bool {
        self.per_stage[stage_diag_bucket(stage)].is_full()
    }

    pub(in super::super) fn try_acquire(
        &self,
        stage: Option<ShaderStage>,
        exact_key: SpvErrExactKey,
        sig_key: SpvErrSigKey,
    ) -> Option<(u32, u32)> {
        self.per_stage[stage_diag_bucket(stage)].try_acquire(exact_key, sig_key)
    }

    #[cfg(test)]
    pub(in super::super) fn emitted_count(&self, stage: Option<ShaderStage>) -> u32 {
        self.per_stage[stage_diag_bucket(stage)]
            .emitted
            .load(Ordering::Relaxed)
    }
}

type SgprDiagKey = (
    &'static str,
    &'static str,
    Vec<u8>,
    String,
    String,
    Option<&'static str>,
    Option<String>,
    Option<&'static str>,
);
type HdrDiagKey = (
    &'static str,
    &'static str,
    u32,
    usize,
    Option<u32>,
    u32,
    String,
    String,
    String,
    String,
    String,
);
type VgprDiagKey = (
    &'static str,
    &'static str,
    Vec<u8>,
    Vec<u8>,
    String,
    String,
    Vec<u8>,
    Vec<u8>,
    u32,
    usize,
);

pub(in super::super) static SGPR_DIAG_DEDUPER: StagedDiagDeduper<SgprDiagKey> =
    StagedDiagDeduper::new(MAX_FSSM_SGPR_DIAG_LINES);
pub(super) static HDR_DIAG_DEDUPER: StagedDiagDeduper<HdrDiagKey> =
    StagedDiagDeduper::new(MAX_FSSM_HDR_DIAG_LINES);
pub(super) static VGPR_DIAG_DEDUPER: StagedDiagDeduper<VgprDiagKey> =
    StagedDiagDeduper::new(MAX_FSSM_VGPR_DIAG_LINES);
pub(super) static EXP_TARGET_DIAG_DEDUPER: StagedDiagDeduper<u8> =
    StagedDiagDeduper::new(MAX_FSSM_EXP_TARGET_DIAG_LINES);
pub(super) static SPV_ERR_DIAG_DEDUPER: SpvErrDiagDeduper = SpvErrDiagDeduper::new(
    MAX_FSSM_SPV_ERR_DIAG_LINES,
    MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG,
);
