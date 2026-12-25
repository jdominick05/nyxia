//! SPIR-V metadata scanning for workgroup size and BDA/PSB provenance guard flags.

use std::collections::HashMap;

use crate::root_sig::RootParamMeta;

/// BDA/PSB guard flags of a graphics-family (mesh) pipeline, unioned over its stage modules.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphicsSpirvMeta {
    /// Whether any stage converts an unrooted address to a `PhysicalStorageBuffer` pointer.
    pub uses_unrooted_bda: bool,
    /// Whether any stage bitcasts a non-`PhysicalStorageBuffer` value to a
    /// `PhysicalStorageBuffer` pointer without an exact bounds guard.
    pub uses_unbounded_psb_bitcast: bool,
}

/// Parsed compute-pipeline metadata scanned directly from compiled SPIR-V words.
///
/// Scanning lives in `pipeline.rs` (outside `TRANSLATOR_FILES`) so persistent
/// shader-cache fingerprints remain unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeSpirvMeta {
    /// Declared compute workgroup dimensions (`LocalSize` / resolved `LocalSizeId`),
    /// guaranteed non-zero per axis (`[1, 1, 1]` when absent, unresolvable, or invalid).
    pub workgroup_size: [u32; 3],
    /// `true` when the `"main"` `GLCompute` entry point (directly or via helper functions)
    /// converts an unrooted address — one not anchored to a host-translated `PushConstant`
    /// `uvec4`/`uvec2` root descriptor, table, heap, or 1-hop descriptor-table/heap V# load — to
    /// a `PhysicalStorageBuffer` (`5349`) pointer via `OpConvertUToPtr` or `OpBitcast`.
    ///
    /// Distinguishes shaders performing raw-guest-VA / second-order BDA dereferences (e.g.
    /// `global_load_*` / `xbox.global_load_*` using addresses loaded from guest buffer memory or
    /// `u32` root constants) from non-BDA shaders whose translators declare unused
    /// `PhysicalStorageBuffer` pointer types or dereference host-translated root descriptors and
    /// 1-hop descriptor-table/heap entries.
    pub uses_unrooted_bda: bool,
    /// `true` when any function reachable from the `"main"` `GLCompute` entry point performs
    /// `OpBitcast` converting a non-`PhysicalStorageBuffer` value directly to a
    /// `PhysicalStorageBuffer` (`5349`) pointer type that is either not guarded by an exact
    /// `#715` overflow-safe V# byte-size bounds check or whose derived pointer reaches a
    /// mutating memory operation or untracked consumer (only `#715`-guarded read-only `OpLoad` /
    /// `OpAtomicLoad` bitcasts are admitted on Xbox command lists).
    pub uses_unbounded_psb_bitcast: bool,
}

impl Default for ComputeSpirvMeta {
    fn default() -> Self {
        Self {
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: false,
            uses_unbounded_psb_bitcast: false,
        }
    }
}

/// Normalize a workgroup size triple, falling back to `[1, 1, 1]` if any axis is zero.
#[inline]
#[must_use]
pub(crate) const fn sanitize_workgroup_size(size: [u32; 3]) -> [u32; 3] {
    if size[0] == 0 || size[1] == 0 || size[2] == 0 {
        [1, 1, 1]
    } else {
        size
    }
}

/// Compare a SPIR-V NUL-terminated UTF-8 literal string packed in little-endian `u32` words
/// against `expected` without allocating. Returns `None` if no NUL terminator exists in `words`.
fn spirv_literal_string_eq(words: &[u32], expected: &str) -> Option<bool> {
    let expected = expected.as_bytes();
    let mut pos = 0usize;
    let mut matched = true;
    for &word in words {
        for byte in word.to_le_bytes() {
            if byte == 0 {
                return Some(matched && pos == expected.len());
            }
            if pos >= expected.len() || expected[pos] != byte {
                matched = false;
            }
            pos += 1;
        }
    }
    None
}

fn resolve_local_size_id(
    ids: [u32; 3],
    int32_types: &HashMap<u32, u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
) -> Option<[u32; 3]> {
    let mut out = [0u32; 3];
    for (slot, id) in out.iter_mut().zip(ids) {
        let &(ty_id, raw) = const_u32_words.get(&id)?;
        let &signedness = int32_types.get(&ty_id)?;
        let val = match signedness {
            0 => raw,
            1 => u32::try_from(raw as i32).ok()?,
            _ => return None,
        };
        if val == 0 {
            return None;
        }
        *slot = val;
    }
    Some(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RootTier {
    Buffer,
    Table,
}

const MAX_DNF_CLAUSES: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ParamClause {
    /// Bit `i`: caller argument `i` must be `>= Buffer` (`Buffer` or `Table`).
    /// Invariant: `table_all` is always a subset of `buf_all`.
    buf_all: u32,
    /// Bit `i`: caller argument `i` must be `Table`.
    table_all: u32,
}

impl ParamClause {
    pub(super) const TRUE: Self = Self {
        buf_all: 0,
        table_all: 0,
    };

    #[inline]
    pub(super) const fn new(buf_all: u32, table_all: u32) -> Self {
        Self {
            buf_all: buf_all | table_all,
            table_all,
        }
    }

    #[inline]
    const fn is_true(self) -> bool {
        self.buf_all == 0 && self.table_all == 0
    }

    #[inline]
    const fn weight(self) -> u32 {
        self.buf_all.count_ones() + self.table_all.count_ones()
    }

    /// `true` when `self` is weaker than or equal to `other` (i.e. `other` implies `self`).
    #[inline]
    pub(super) const fn subsumes(self, other: Self) -> bool {
        (self.buf_all & other.buf_all) == self.buf_all
            && (self.table_all & other.table_all) == self.table_all
    }

    /// Logical conjunction (`self && other`).
    #[inline]
    const fn conjoin(self, other: Self) -> Self {
        Self::new(
            self.buf_all | other.buf_all,
            self.table_all | other.table_all,
        )
    }

    #[inline]
    const fn cmp_canonical(self, other: Self) -> std::cmp::Ordering {
        let wa = self.weight();
        let wb = other.weight();
        if wa < wb {
            std::cmp::Ordering::Less
        } else if wa > wb {
            std::cmp::Ordering::Greater
        } else if self.buf_all < other.buf_all {
            std::cmp::Ordering::Less
        } else if self.buf_all > other.buf_all {
            std::cmp::Ordering::Greater
        } else if self.table_all < other.table_all {
            std::cmp::Ordering::Less
        } else if self.table_all > other.table_all {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    }
}

impl PartialOrd for ParamClause {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ParamClause {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.cmp_canonical(*other)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CondEval {
    top: bool,
    cond: ClauseSet,
}

impl CondEval {
    const FALSE: Self = Self {
        top: false,
        cond: ClauseSet::EMPTY,
    };
    const TRUE: Self = Self {
        top: false,
        cond: ClauseSet::TRUE,
    };
    const TOP: Self = Self {
        top: true,
        cond: ClauseSet::TRUE,
    };

    #[inline]
    fn union(self, other: Self) -> Self {
        if self.top || other.top {
            Self::TOP
        } else {
            Self {
                top: false,
                cond: self.cond.union(other.cond),
            }
        }
    }

    #[inline]
    fn intersect(self, other: Self) -> Self {
        if self.top {
            other
        } else if other.top {
            self
        } else {
            Self {
                top: false,
                cond: self.cond.intersect(other.cond),
            }
        }
    }
}

/// Canonical, canonically sorted, subsumption-pruned DNF formula of at most
/// [`MAX_DNF_CLAUSES`] conjunctive [`ParamClause`]s.
///
/// Unused trailing slots are always normalized to [`ParamClause::TRUE`].
/// Overflow past [`MAX_DNF_CLAUSES`] drops the heaviest clauses (shrinking the
/// rooted set), which is always fail-closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ClauseSet {
    len: u8,
    clauses: [ParamClause; MAX_DNF_CLAUSES],
}

impl ClauseSet {
    pub(super) const EMPTY: Self = Self {
        len: 0,
        clauses: [ParamClause::TRUE; MAX_DNF_CLAUSES],
    };

    pub(super) const TRUE: Self = Self {
        len: 1,
        clauses: [ParamClause::TRUE; MAX_DNF_CLAUSES],
    };

    #[inline]
    const fn single(clause: ParamClause) -> Self {
        Self {
            len: 1,
            clauses: [
                clause,
                ParamClause::TRUE,
                ParamClause::TRUE,
                ParamClause::TRUE,
            ],
        }
    }

    #[inline]
    pub(super) const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(super) const fn is_true(self) -> bool {
        self.len == 1 && self.clauses[0].is_true()
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[ParamClause] {
        &self.clauses[..self.len as usize]
    }

    pub(super) fn insert(&mut self, clause: ParamClause) {
        let cur_len = self.len as usize;
        // 1. Already subsumed by (or equal to) an existing clause.
        let mut i = 0;
        while i < cur_len {
            if self.clauses[i].subsumes(clause) {
                return;
            }
            i += 1;
        }
        // 2. Remove existing clauses subsumed by `clause` (preserving canonical order).
        let mut write = 0;
        let mut read = 0;
        while read < cur_len {
            if !clause.subsumes(self.clauses[read]) {
                self.clauses[write] = self.clauses[read];
                write += 1;
            }
            read += 1;
        }
        // 3. Find canonical sorted insertion position.
        let mut pos = 0;
        while pos < write && self.clauses[pos] < clause {
            pos += 1;
        }
        // 4. Overflow past MAX_DNF_CLAUSES drops heaviest clause(s) (fail-closed).
        if pos >= MAX_DNF_CLAUSES {
            let mut k = write;
            while k < MAX_DNF_CLAUSES {
                self.clauses[k] = ParamClause::TRUE;
                k += 1;
            }
            self.len = write as u8;
            return;
        }
        let new_len = (write + 1).min(MAX_DNF_CLAUSES);
        let mut j = new_len - 1;
        while j > pos {
            self.clauses[j] = self.clauses[j - 1];
            j -= 1;
        }
        self.clauses[pos] = clause;
        let mut k = new_len;
        while k < MAX_DNF_CLAUSES {
            self.clauses[k] = ParamClause::TRUE;
            k += 1;
        }
        self.len = new_len as u8;
    }

    fn union(self, other: Self) -> Self {
        let mut out = self;
        for &clause in other.as_slice() {
            out.insert(clause);
        }
        out
    }

    fn intersect(self, other: Self) -> Self {
        if self.is_empty() || other.is_empty() {
            return Self::EMPTY;
        }
        let mut out = Self::EMPTY;
        for &a in self.as_slice() {
            for &b in other.as_slice() {
                out.insert(a.conjoin(b));
            }
        }
        out
    }

    fn eval_with_origins(self, arg_origins: &[AddrOrigin]) -> CondEval {
        let mut out = CondEval::FALSE;
        for &clause in self.as_slice() {
            let mut c_eval: Option<CondEval> = None;
            let mut m = clause.buf_all;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let Some(&ao) = arg_origins.get(bit) else {
                    c_eval = Some(CondEval::FALSE);
                    break;
                };
                let lit = if ao.top {
                    CondEval::TOP
                } else if (clause.table_all & (1u32 << bit)) != 0 {
                    CondEval {
                        top: false,
                        cond: ao.table_cond,
                    }
                } else {
                    CondEval {
                        top: false,
                        cond: ao.buf_cond,
                    }
                };
                let next = match c_eval {
                    Some(cur) => cur.intersect(lit),
                    None => lit,
                };
                c_eval = Some(next);
                if !next.top && next.cond.is_empty() {
                    break;
                }
            }
            let c_eval = c_eval.unwrap_or(CondEval::TRUE);
            out = out.union(c_eval);
            if out.top || out.cond.is_true() {
                return out;
            }
        }
        out
    }

    pub(super) fn instantiate(self, arg_origins: &[AddrOrigin]) -> Self {
        self.eval_with_origins(arg_origins).cond
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AddrOrigin {
    /// Optimistic lattice top used during fixed-point iteration over loops/Phis.
    top: bool,
    /// DNF condition under which this value is guaranteed `>= Table`.
    table_cond: ClauseSet,
    /// DNF condition under which this value is guaranteed `>= Buffer`.
    buf_cond: ClauseSet,
}

impl AddrOrigin {
    pub(super) const UNROOTED: Self = Self {
        top: false,
        table_cond: ClauseSet::EMPTY,
        buf_cond: ClauseSet::EMPTY,
    };
    pub(super) const BUFFER_ROOTED: Self = Self {
        top: false,
        table_cond: ClauseSet::EMPTY,
        buf_cond: ClauseSet::TRUE,
    };
    pub(super) const TABLE_ROOTED: Self = Self {
        top: false,
        table_cond: ClauseSet::TRUE,
        buf_cond: ClauseSet::TRUE,
    };
    pub(super) const TOP: Self = Self {
        top: true,
        table_cond: ClauseSet::TRUE,
        buf_cond: ClauseSet::TRUE,
    };

    #[inline]
    const fn from_tier(tier: RootTier) -> Self {
        match tier {
            RootTier::Buffer => Self::BUFFER_ROOTED,
            RootTier::Table => Self::TABLE_ROOTED,
        }
    }

    #[inline]
    const fn is_concretely_rooted(self) -> bool {
        self.top || self.buf_cond.is_true() || self.table_cond.is_true()
    }

    #[inline]
    pub(super) const fn param(idx: usize) -> Self {
        if idx < 32 {
            let bit = 1u32 << idx;
            Self {
                top: false,
                table_cond: ClauseSet::single(ParamClause::new(bit, bit)),
                buf_cond: ClauseSet::single(ParamClause::new(bit, 0)),
            }
        } else {
            Self::UNROOTED
        }
    }

    #[inline]
    pub(super) fn union(self, other: Self) -> Self {
        if self.top || other.top {
            return Self::TOP;
        }
        Self {
            top: false,
            table_cond: self.table_cond.union(other.table_cond),
            buf_cond: self.buf_cond.union(other.buf_cond),
        }
    }

    #[inline]
    pub(super) fn intersect(self, other: Self) -> Self {
        if self.top {
            return other;
        }
        if other.top {
            return self;
        }
        Self {
            top: false,
            table_cond: self.table_cond.intersect(other.table_cond),
            buf_cond: self.buf_cond.intersect(other.buf_cond),
        }
    }

    /// 1-hop `OpLoad` from a `PhysicalStorageBuffer` pointer with provenance `self`:
    /// `Table -> Buffer`, `Buffer -> Unrooted`, `Unrooted -> Unrooted`, and `table_cond -> buf_cond`.
    #[inline]
    pub(super) const fn demote_load(self) -> Self {
        if self.top {
            return Self::TOP;
        }
        Self {
            top: false,
            table_cond: ClauseSet::EMPTY,
            buf_cond: self.table_cond,
        }
    }

    /// Instantiate a callee's return provenance with caller argument provenances
    /// (intersect within each clause, union across clauses).
    pub(super) fn instantiate(self, arg_origins: &[Self]) -> Self {
        if self.top {
            return Self::TOP;
        }
        let table_eval = self.table_cond.eval_with_origins(arg_origins);
        let buf_eval = self.buf_cond.eval_with_origins(arg_origins);
        if table_eval.top || buf_eval.top {
            return Self::TOP;
        }
        Self {
            top: false,
            table_cond: table_eval.cond,
            buf_cond: buf_eval.cond.union(table_eval.cond),
        }
    }
}

struct SpirvFuncInst {
    opcode: u32,
    start: usize,
    len: usize,
}

impl SpirvFuncInst {
    #[inline]
    fn ops<'a>(&self, words: &'a [u32]) -> &'a [u32] {
        &words[self.start + 1..self.start + self.len]
    }
}

struct SpirvFunc {
    id: u32,
    /// `(type_id, param_id)` pairs from `OpFunctionParameter`.
    params: Vec<(u32, u32)>,
    insts: Vec<SpirvFuncInst>,
}

/// Map `RootParamMeta` entries to `PushConstant` `RootBlock` member indices that hold
/// `RootParamMeta::ResourceHeap` or `RootParamMeta::SamplerHeap` (`uvec4`, `TableRooted`).
///
/// Mirrors Gantry's `RootBlock::members()` layout:
/// - `Constants { dword_count }` -> `dword_count` `u32` members
/// - `Cbv` / `Srv` / `Uav` / `ResourceHeap` / `SamplerHeap` -> 1 `uvec4` member
/// - `Table { ranges }` -> `coalesce_host_table_ranges(ranges).len()` `uvec2` members
/// - Optional trailing static sampler table -> 1 `uvec2` member (always `TableRooted` by type)
fn collect_heap_uvec4_members(
    root_params: Option<&[RootParamMeta]>,
) -> std::collections::HashSet<usize> {
    let mut heap_members = std::collections::HashSet::new();
    let Some(params) = root_params else {
        return heap_members;
    };
    let mut cursor: usize = 0;
    for param in params {
        match param {
            RootParamMeta::Constants { dword_count, .. } => {
                cursor = cursor.saturating_add(*dword_count as usize);
            }
            RootParamMeta::Cbv { .. } | RootParamMeta::Srv { .. } | RootParamMeta::Uav { .. } => {
                cursor = cursor.saturating_add(1);
            }
            RootParamMeta::ResourceHeap | RootParamMeta::SamplerHeap => {
                heap_members.insert(cursor);
                cursor = cursor.saturating_add(1);
            }
            RootParamMeta::Table { ranges, .. } => {
                let host_ranges = crate::root_sig::coalesce_host_table_ranges(ranges);
                cursor = cursor.saturating_add(host_ranges.len());
            }
        }
    }
    heap_members
}

/// Combined result of the entry-reachable SPIR-V `PhysicalStorageBuffer` analysis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SpirvPsbFlags {
    pub(super) uses_unrooted_bda: bool,
    pub(super) uses_unbounded_psb_bitcast: bool,
}

/// Interprocedural 2-tier SSA provenance and reachability check over SPIR-V functions determining:
/// - `uses_unrooted_bda`: whether any target entry point in `entry_ids` (directly or through
///   helper `OpFunctionCall`s) converts an unrooted address to a `PhysicalStorageBuffer` pointer
///   type (`OpConvertUToPtr` or `OpBitcast`).
/// - `uses_unbounded_psb_bitcast`: whether any function reachable from `entry_ids` executes
///   `OpBitcast` from a non-`PhysicalStorageBuffer` value to a `PhysicalStorageBuffer` pointer
///   type that is either not function-locally guarded by an exact `#715` overflow-safe V#
///   byte-size bounds check correlated to the bitcast address, or whose derived pointer reaches
///   a mutating memory operation (`OpStore`, `OpCopyMemory*` destination, mutating `OpAtomic*`)
///   or an untracked consumer (only proven read-only `OpLoad` / `OpAtomicLoad` uses are admitted).
#[allow(clippy::too_many_arguments)]
fn analyze_psb_in_entries(
    words: &[u32],
    entry_ids: &[u32],
    funcs: &[SpirvFunc],
    int32_types: &HashMap<u32, u32>,
    float32_types: &std::collections::HashSet<u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    struct_members: &HashMap<u32, Vec<u32>>,
    ptr_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &std::collections::HashSet<u32>,
    pc_vars: &HashMap<u32, u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
    const_ids: &std::collections::HashSet<u32>,
    const_zero_ids: &std::collections::HashSet<u32>,
    undef_ids: &std::collections::HashSet<u32>,
    root_params: Option<&[RootParamMeta]>,
) -> SpirvPsbFlags {
    const OP_UNDEF: u32 = 1;
    const OP_EXT_INST: u32 = 12;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_PARAMETER: u32 = 55;
    const OP_FUNCTION_END: u32 = 56;
    const OP_FUNCTION_CALL: u32 = 57;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_COPY_MEMORY: u32 = 63;
    const OP_COPY_MEMORY_SIZED: u32 = 64;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_PTR_ACCESS_CHAIN: u32 = 67;
    const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u32 = 70;
    const OP_VECTOR_SHUFFLE: u32 = 79;
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_COMPOSITE_INSERT: u32 = 82;
    const OP_COPY_OBJECT: u32 = 83;
    const OP_LINE: u32 = 8;
    const OP_NOP: u32 = 0;
    const OP_NO_LINE: u32 = 317;
    const OP_U_CONVERT: u32 = 113;
    const OP_S_CONVERT: u32 = 114;
    const OP_CONVERT_PTR_TO_U: u32 = 117;
    const OP_CONVERT_U_TO_PTR: u32 = 120;
    const OP_BITCAST: u32 = 124;
    const OP_I_ADD: u32 = 128;
    const OP_I_SUB: u32 = 130;
    const OP_I_ADD_CARRY: u32 = 149;
    const OP_I_SUB_BORROW: u32 = 150;
    const OP_SELECT: u32 = 169;
    const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
    const OP_SHIFT_RIGHT_ARITHMETIC: u32 = 195;
    const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
    const OP_BITWISE_OR: u32 = 197;
    const OP_BITWISE_XOR: u32 = 198;
    const OP_BITWISE_AND: u32 = 199;
    const OP_NOT: u32 = 200;
    const OP_ATOMIC_LOAD: u32 = 227;
    const OP_ATOMIC_STORE: u32 = 228;
    const OP_ATOMIC_EXCHANGE: u32 = 229;
    const OP_ATOMIC_COMPARE_EXCHANGE: u32 = 230;
    const OP_ATOMIC_COMPARE_EXCHANGE_WEAK: u32 = 231;
    const OP_ATOMIC_I_INCREMENT: u32 = 232;
    const OP_ATOMIC_I_DECREMENT: u32 = 233;
    const OP_ATOMIC_I_ADD: u32 = 234;
    const OP_ATOMIC_I_SUB: u32 = 235;
    const OP_ATOMIC_S_MIN: u32 = 236;
    const OP_ATOMIC_U_MIN: u32 = 237;
    const OP_ATOMIC_S_MAX: u32 = 238;
    const OP_ATOMIC_U_MAX: u32 = 239;
    const OP_ATOMIC_AND: u32 = 240;
    const OP_ATOMIC_OR: u32 = 241;
    const OP_ATOMIC_XOR: u32 = 242;
    const OP_PHI: u32 = 245;
    const OP_LOOP_MERGE: u32 = 246;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_LABEL: u32 = 248;
    const OP_BRANCH: u32 = 249;
    const OP_BRANCH_CONDITIONAL: u32 = 250;
    const OP_SWITCH: u32 = 251;
    const OP_KILL: u32 = 252;
    const OP_RETURN: u32 = 253;
    const OP_RETURN_VALUE: u32 = 254;
    const OP_UNREACHABLE: u32 = 255;
    const OP_LIFETIME_START: u32 = 256;
    const OP_LIFETIME_STOP: u32 = 257;
    const OP_ATOMIC_FLAG_TEST_AND_SET: u32 = 318;
    const OP_ATOMIC_FLAG_CLEAR: u32 = 319;
    const OP_GROUP_NON_UNIFORM_BROADCAST: u32 = 337;
    const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u32 = 338;
    const OP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 345;
    const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u32 = 346;
    const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u32 = 347;
    const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u32 = 348;
    const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u32 = 365;
    const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u32 = 366;
    const OP_TERMINATE_INVOCATION: u32 = 4416;
    const OP_EXT_INST_WITH_FORWARD_REFS_KHR: u32 = 4433;
    const OP_ATOMIC_F_MIN_EXT: u32 = 5614;
    const OP_ATOMIC_F_MAX_EXT: u32 = 5615;
    const OP_ATOMIC_F_ADD_EXT: u32 = 6035;
    const STORAGE_CLASS_FUNCTION: u32 = 7;

    if psb_ptr_types.is_empty() || funcs.is_empty() || entry_ids.is_empty() {
        return SpirvPsbFlags::default();
    }

    let heap_uvec4_members = collect_heap_uvec4_members(root_params);

    let pc_member_tier = |member_idx: u32, member_ty: u32| -> Option<RootTier> {
        let &(elem, count) = vec_types.get(&member_ty)?;
        if !int32_types.contains_key(&elem) {
            return None;
        }
        match count {
            2 => Some(RootTier::Table),
            4 => Some(if heap_uvec4_members.contains(&(member_idx as usize)) {
                RootTier::Table
            } else {
                RootTier::Buffer
            }),
            _ => None,
        }
    };
    let const_u32_val = |id: u32| -> Option<u32> {
        let &(ty, raw) = const_u32_words.get(&id)?;
        int32_types.get(&ty)?;
        Some(raw)
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct ParamSink {
        /// DNF condition over callee parameters that must hold for the converted
        /// address to be at least `Buffer`-rooted.
        cond: ClauseSet,
    }

    /// Provenance of a value derived from a non-PSB -> `PhysicalStorageBuffer` `OpBitcast`
    /// or a function parameter that might receive one.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct PsbTaint {
        bitcast: bool,
        params: u64,
        overflow: bool,
    }

    impl PsbTaint {
        const EMPTY: Self = Self {
            bitcast: false,
            params: 0,
            overflow: false,
        };
        const BITCAST: Self = Self {
            bitcast: true,
            params: 0,
            overflow: false,
        };

        #[inline]
        fn param(idx: usize) -> Self {
            if idx < 64 {
                Self {
                    bitcast: false,
                    params: 1u64 << idx,
                    overflow: false,
                }
            } else {
                Self {
                    bitcast: false,
                    params: 0,
                    overflow: true,
                }
            }
        }

        #[inline]
        fn is_empty(self) -> bool {
            !self.bitcast && self.params == 0 && !self.overflow
        }

        #[inline]
        fn union(self, other: Self) -> Self {
            Self {
                bitcast: self.bitcast || other.bitcast,
                params: self.params | other.params,
                overflow: self.overflow || other.overflow,
            }
        }

        fn instantiate(self, arg_taints: &[Self]) -> Self {
            let mut out = if self.bitcast {
                Self::BITCAST
            } else {
                Self::EMPTY
            };
            let mut mask = self.params;
            while mask != 0 {
                let p = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if let Some(&at) = arg_taints.get(p) {
                    out = out.union(at);
                }
            }
            if self.overflow {
                for &at in arg_taints.iter().skip(64) {
                    out = out.union(at);
                }
            }
            out
        }
    }

    // Per-function summary computed to fixed-point over return origins, then propagated across
    // `OpFunctionCall` sinks:
    // - `unrooted`: function performs a direct unrooted PSB conversion.
    // - `unguarded_psb_bitcast`: function performs a non-PSB -> PSB `OpBitcast` not guarded by
    //   an exact `#715` bounds check.
    // - `psb_write_sink`: bitcast/param taint reaching any mutating memory op or untracked sink.
    // - `psb_taint_calls`: `(callee_id, arg_taints)` for interprocedural write-sink propagation.
    // - `param_sinks`: each sink requires caller arguments satisfying `cond`.
    // - `calls`: `(callee_id, arg_origins)` for interprocedural sink propagation.
    #[derive(Default)]
    struct FuncSummary {
        unrooted: bool,
        unguarded_psb_bitcast: bool,
        psb_write_sink: PsbTaint,
        psb_taint_calls: Vec<(u32, Vec<PsbTaint>)>,
        param_sinks: Vec<ParamSink>,
        calls: Vec<(u32, Vec<AddrOrigin>)>,
    }

    let mut fn_index: HashMap<u32, usize> = HashMap::with_capacity(funcs.len());
    for (idx, func) in funcs.iter().enumerate() {
        fn_index.insert(func.id, idx);
    }

    let mut func_return_origins: Vec<AddrOrigin> = vec![AddrOrigin::UNROOTED; funcs.len()];
    let mut psb_ptr_vals_by_fn: Vec<std::collections::HashSet<u32>> = (0..funcs.len())
        .map(|_| std::collections::HashSet::new())
        .collect();
    let mut local_vars_by_fn: Vec<std::collections::HashSet<u32>> = (0..funcs.len())
        .map(|_| std::collections::HashSet::new())
        .collect();
    let mut summaries: Vec<FuncSummary> =
        (0..funcs.len()).map(|_| FuncSummary::default()).collect();

    let origin_of = |origins: &HashMap<u32, AddrOrigin>, id: u32| -> AddrOrigin {
        origins.get(&id).copied().unwrap_or(AddrOrigin::UNROOTED)
    };

    // Bounded outer fixed-point over helper return provenances (e.g. `guarded_load` /
    // `smem_heap_load_dword` returning a 1-hop load from a `TableRooted` address parameter).
    let max_return_iters = funcs.len().min(16) + 2;
    for _ in 0..max_return_iters {
        let mut return_changed = false;

        for (idx, func) in funcs.iter().enumerate() {
            let mut origins: HashMap<u32, AddrOrigin> = HashMap::new();
            let mut psb_ptr_origins: HashMap<u32, AddrOrigin> = HashMap::new();
            let mut psb_ptr_vals: std::collections::HashSet<u32> = std::collections::HashSet::new();
            let mut val_types: HashMap<u32, u32> = HashMap::new();
            let mut carry_struct_vals: std::collections::HashSet<u32> =
                std::collections::HashSet::new();
            let mut pc_ptr_tiers: HashMap<u32, RootTier> = HashMap::new();
            let mut pc_vec_ptr_tiers: HashMap<u32, RootTier> = HashMap::new();
            let mut local_vars: HashMap<u32, Option<u32>> = HashMap::new();
            let mut local_stores: HashMap<u32, Vec<u32>> = HashMap::new();
            let mut fn_undef_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
            let mut fn_const_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();

            for (p_idx, &(p_ty, p_id)) in func.params.iter().enumerate() {
                val_types.insert(p_id, p_ty);
                let origin = AddrOrigin::param(p_idx);
                if psb_ptr_types.contains(&p_ty) {
                    psb_ptr_vals.insert(p_id);
                    psb_ptr_origins.insert(p_id, origin);
                } else {
                    origins.insert(p_id, origin);
                }
            }

            // First scan: classify PushConstant access chains, PSB pointer values, local Function
            // vars/stores, and initialize tracked SSA values to lattice TOP.
            for inst in &func.insts {
                let ops = inst.ops(words);
                match inst.opcode {
                    OP_UNDEF => {
                        if ops.len() == 2 {
                            fn_undef_ids.insert(ops[1]);
                        }
                    }
                    OP_VARIABLE => {
                        if ops.len() >= 3 && ops[2] == STORAGE_CLASS_FUNCTION {
                            let init = ops.get(3).copied();
                            local_vars.insert(ops[1], init);
                        }
                    }
                    OP_STORE => {
                        if ops.len() >= 2 && local_vars.contains_key(&ops[0]) {
                            local_stores.entry(ops[0]).or_default().push(ops[1]);
                        }
                    }
                    OP_ACCESS_CHAIN
                    | OP_IN_BOUNDS_ACCESS_CHAIN
                    | OP_PTR_ACCESS_CHAIN
                    | OP_IN_BOUNDS_PTR_ACCESS_CHAIN => {
                        if ops.len() >= 3 {
                            let res_ty = ops[0];
                            let res_id = ops[1];
                            let base = ops[2];
                            val_types.insert(res_id, res_ty);
                            if psb_ptr_types.contains(&res_ty) {
                                psb_ptr_vals.insert(res_id);
                                psb_ptr_origins.insert(res_id, AddrOrigin::TOP);
                            } else if matches!(
                                inst.opcode,
                                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN
                            ) && ops.len() >= 4
                            {
                                if let Some(&st_ty) = pc_vars.get(&base)
                                    && let Some(member_idx) = const_u32_val(ops[3])
                                    && let Some(&member_ty) = struct_members
                                        .get(&st_ty)
                                        .and_then(|m| m.get(member_idx as usize))
                                    && let Some(tier) = pc_member_tier(member_idx, member_ty)
                                {
                                    if ops.len() == 4 {
                                        pc_ptr_tiers.insert(res_id, tier);
                                        pc_vec_ptr_tiers.insert(res_id, tier);
                                    } else if ops.len() == 5
                                        && const_u32_val(ops[4]).is_some_and(|lane| lane <= 1)
                                    {
                                        pc_ptr_tiers.insert(res_id, tier);
                                    }
                                } else if let Some(&tier) = pc_vec_ptr_tiers.get(&base)
                                    && ops.len() == 4
                                    && const_u32_val(ops[3]).is_some_and(|lane| lane <= 1)
                                {
                                    pc_ptr_tiers.insert(res_id, tier);
                                }
                            }
                        }
                    }
                    OP_CONVERT_U_TO_PTR => {
                        if ops.len() == 3 {
                            val_types.insert(ops[1], ops[0]);
                            if psb_ptr_types.contains(&ops[0]) {
                                psb_ptr_vals.insert(ops[1]);
                                psb_ptr_origins.insert(ops[1], AddrOrigin::TOP);
                            }
                        }
                    }
                    OP_PHI => {
                        if ops.len() >= 4 {
                            val_types.insert(ops[1], ops[0]);
                            if psb_ptr_types.contains(&ops[0]) {
                                psb_ptr_vals.insert(ops[1]);
                                psb_ptr_origins.insert(ops[1], AddrOrigin::TOP);
                            } else {
                                origins.insert(ops[1], AddrOrigin::TOP);
                            }
                        }
                    }
                    OP_LOAD
                    | OP_COPY_OBJECT
                    | OP_U_CONVERT
                    | OP_S_CONVERT
                    | OP_CONVERT_PTR_TO_U
                    | OP_BITCAST
                    | OP_I_ADD
                    | OP_I_SUB
                    | OP_I_ADD_CARRY
                    | OP_I_SUB_BORROW
                    | OP_SELECT
                    | OP_SHIFT_LEFT_LOGICAL
                    | OP_SHIFT_RIGHT_LOGICAL
                    | OP_SHIFT_RIGHT_ARITHMETIC
                    | OP_BITWISE_AND
                    | OP_BITWISE_OR
                    | OP_COMPOSITE_CONSTRUCT
                    | OP_COMPOSITE_EXTRACT
                    | OP_VECTOR_SHUFFLE
                    | OP_FUNCTION_CALL
                    | OP_GROUP_NON_UNIFORM_BROADCAST
                    | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
                    | OP_GROUP_NON_UNIFORM_SHUFFLE
                    | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
                    | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
                    | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
                    | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
                    | OP_GROUP_NON_UNIFORM_QUAD_SWAP => {
                        if ops.len() >= 2 {
                            let res_ty = ops[0];
                            let res_id = ops[1];
                            val_types.insert(res_id, res_ty);
                            if inst.opcode == OP_COPY_OBJECT && ops.len() == 3 {
                                if let Some(&tier) = pc_ptr_tiers.get(&ops[2]) {
                                    pc_ptr_tiers.insert(res_id, tier);
                                }
                                if let Some(&tier) = pc_vec_ptr_tiers.get(&ops[2]) {
                                    pc_vec_ptr_tiers.insert(res_id, tier);
                                }
                            }
                            if psb_ptr_types.contains(&res_ty) {
                                psb_ptr_vals.insert(res_id);
                                psb_ptr_origins.insert(res_id, AddrOrigin::TOP);
                            } else {
                                origins.insert(res_id, AddrOrigin::TOP);
                            }
                        }
                        if matches!(inst.opcode, OP_I_ADD_CARRY | OP_I_SUB_BORROW) && ops.len() >= 2
                        {
                            carry_struct_vals.insert(ops[1]);
                        }
                    }
                    _ => {}
                }
            }

            // Derive pure constant expressions inside the function (never including `OpUndef`).
            for _ in 0..16 {
                let mut const_changed = false;
                for inst in &func.insts {
                    let ops = inst.ops(words);
                    let derived_id = match inst.opcode {
                        OP_COPY_OBJECT | OP_U_CONVERT | OP_S_CONVERT | OP_BITCAST | OP_NOT
                            if ops.len() == 3
                                && !psb_ptr_types.contains(&ops[0])
                                && (const_ids.contains(&ops[2])
                                    || fn_const_ids.contains(&ops[2])) =>
                        {
                            Some(ops[1])
                        }
                        OP_I_ADD
                        | OP_I_SUB
                        | OP_SHIFT_RIGHT_LOGICAL
                        | OP_SHIFT_RIGHT_ARITHMETIC
                        | OP_SHIFT_LEFT_LOGICAL
                        | OP_BITWISE_OR
                        | OP_BITWISE_XOR
                        | OP_BITWISE_AND
                            if ops.len() == 4
                                && (const_ids.contains(&ops[2])
                                    || fn_const_ids.contains(&ops[2]))
                                && (const_ids.contains(&ops[3])
                                    || fn_const_ids.contains(&ops[3])) =>
                        {
                            Some(ops[1])
                        }
                        _ => None,
                    };
                    if let Some(id) = derived_id
                        && fn_const_ids.insert(id)
                    {
                        const_changed = true;
                    }
                }
                if !const_changed {
                    break;
                }
            }

            // Heuristic matching untaken-predecessor SSA arms emitted by `gfx10-spv`:
            // `OpUndef` is ignored alongside `const_zero_ids` only in `OpPhi`/`OpSelect`
            // (without proving branch unreachability) and stays excluded from `const_ids` /
            // `fn_const_ids` so bitwise ops with undef remain unrooted.
            let is_zero_or_undef = |id: u32| -> bool {
                const_zero_ids.contains(&id)
                    || undef_ids.contains(&id)
                    || fn_undef_ids.contains(&id)
            };
            let is_const_expr =
                |id: u32| -> bool { const_ids.contains(&id) || fn_const_ids.contains(&id) };

            // Fixed-point provenance propagation inside the function (bounded iterations).
            for _ in 0..16 {
                let mut changed = false;
                for inst in &func.insts {
                    let ops = inst.ops(words);
                    let mut next_val: Option<(u32, AddrOrigin)> = None;
                    let mut next_psb: Option<(u32, AddrOrigin)> = None;

                    match inst.opcode {
                        OP_LOAD if ops.len() >= 3 => {
                            let ptr = ops[2];
                            let o = if let Some(&tier) = pc_ptr_tiers.get(&ptr) {
                                AddrOrigin::from_tier(tier)
                            } else if let Some(&init_opt) = local_vars.get(&ptr) {
                                let stores = local_stores.get(&ptr);
                                let mut acc: Option<AddrOrigin> = None;
                                if let Some(init) = init_opt
                                    && !const_zero_ids.contains(&init)
                                {
                                    acc = Some(origin_of(&origins, init));
                                }
                                if let Some(vals) = stores {
                                    for &v in vals {
                                        if const_zero_ids.contains(&v) {
                                            continue;
                                        }
                                        let vo = origin_of(&origins, v);
                                        acc = Some(match acc {
                                            Some(cur) => cur.intersect(vo),
                                            None => vo,
                                        });
                                    }
                                }
                                acc.unwrap_or(AddrOrigin::UNROOTED)
                            } else if psb_ptr_vals.contains(&ptr) {
                                origin_of(&psb_ptr_origins, ptr).demote_load()
                            } else {
                                AddrOrigin::UNROOTED
                            };
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], o));
                            } else {
                                next_val = Some((ops[1], o));
                            }
                        }
                        OP_CONVERT_U_TO_PTR
                            if ops.len() == 3 && psb_ptr_types.contains(&ops[0]) =>
                        {
                            next_psb = Some((ops[1], origin_of(&origins, ops[2])));
                        }
                        OP_CONVERT_PTR_TO_U if ops.len() == 3 => {
                            let o = if psb_ptr_vals.contains(&ops[2]) {
                                origin_of(&psb_ptr_origins, ops[2])
                            } else {
                                origin_of(&origins, ops[2])
                            };
                            next_val = Some((ops[1], o));
                        }
                        OP_ACCESS_CHAIN
                        | OP_IN_BOUNDS_ACCESS_CHAIN
                        | OP_PTR_ACCESS_CHAIN
                        | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                            if ops.len() >= 3 && psb_ptr_types.contains(&ops[0]) =>
                        {
                            next_psb = Some((ops[1], origin_of(&psb_ptr_origins, ops[2])));
                        }
                        OP_COPY_OBJECT if ops.len() == 3 => {
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], origin_of(&psb_ptr_origins, ops[2])));
                            } else {
                                next_val = Some((ops[1], origin_of(&origins, ops[2])));
                            }
                        }
                        OP_GROUP_NON_UNIFORM_BROADCAST
                        | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
                        | OP_GROUP_NON_UNIFORM_SHUFFLE
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
                        | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
                        | OP_GROUP_NON_UNIFORM_QUAD_SWAP
                            if ops.len() >= 4 =>
                        {
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], origin_of(&psb_ptr_origins, ops[3])));
                            } else {
                                next_val = Some((ops[1], origin_of(&origins, ops[3])));
                            }
                        }
                        OP_U_CONVERT | OP_S_CONVERT if ops.len() == 3 => {
                            next_val = Some((ops[1], origin_of(&origins, ops[2])));
                        }
                        OP_BITCAST if ops.len() == 3 => {
                            let src_is_vec4 = val_types
                                .get(&ops[2])
                                .and_then(|ty| vec_types.get(ty))
                                .is_some_and(|&(_, count)| count == 4);
                            let dst_is_vec4 =
                                vec_types.get(&ops[0]).is_some_and(|&(_, count)| count == 4);
                            let src_o = if src_is_vec4 && !dst_is_vec4 {
                                // Reinterpreting a 4-lane vector (whose lanes 2..=3 hold unrooted
                                // metadata) into a non-vec4 shape breaks the `lane <= 1` guard in
                                // `OpCompositeExtract` / `OpVectorShuffle` (e.g. `uvec4 -> u64vec2`
                                // lane 1). Fail closed to `UNROOTED`.
                                AddrOrigin::UNROOTED
                            } else if psb_ptr_vals.contains(&ops[2]) {
                                origin_of(&psb_ptr_origins, ops[2])
                            } else {
                                origin_of(&origins, ops[2])
                            };
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], src_o));
                            } else {
                                next_val = Some((ops[1], src_o));
                            }
                        }
                        OP_SHIFT_LEFT_LOGICAL
                        | OP_SHIFT_RIGHT_LOGICAL
                        | OP_SHIFT_RIGHT_ARITHMETIC
                            if ops.len() == 4 =>
                        {
                            next_val = Some((ops[1], origin_of(&origins, ops[2])));
                        }
                        OP_I_ADD | OP_I_SUB | OP_I_ADD_CARRY | OP_I_SUB_BORROW
                            if ops.len() == 4 =>
                        {
                            let o = origin_of(&origins, ops[2]).union(origin_of(&origins, ops[3]));
                            next_val = Some((ops[1], o));
                        }
                        OP_BITWISE_AND | OP_BITWISE_OR if ops.len() == 4 => {
                            let a = ops[2];
                            let b = ops[3];
                            let o = if is_const_expr(b) {
                                origin_of(&origins, a)
                            } else if is_const_expr(a) {
                                origin_of(&origins, b)
                            } else {
                                origin_of(&origins, a).intersect(origin_of(&origins, b))
                            };
                            next_val = Some((ops[1], o));
                        }
                        OP_COMPOSITE_EXTRACT if ops.len() >= 4 => {
                            let comp = ops[2];
                            let idx0 = ops[3];
                            let o = if carry_struct_vals.contains(&comp) {
                                if idx0 == 0 {
                                    origin_of(&origins, comp)
                                } else {
                                    AddrOrigin::UNROOTED
                                }
                            } else if val_types
                                .get(&comp)
                                .and_then(|ty| vec_types.get(ty))
                                .is_some_and(|&(_, count)| count == 4)
                            {
                                if idx0 <= 1 {
                                    origin_of(&origins, comp)
                                } else {
                                    AddrOrigin::UNROOTED
                                }
                            } else {
                                origin_of(&origins, comp)
                            };
                            next_val = Some((ops[1], o));
                        }
                        OP_VECTOR_SHUFFLE if ops.len() >= 5 => {
                            let v1 = ops[2];
                            let v2 = ops[3];
                            let v1_len = val_types
                                .get(&v1)
                                .and_then(|ty| vec_types.get(ty))
                                .map(|&(_, n)| n)
                                .unwrap_or(0);
                            let v2_is_vec4 = val_types
                                .get(&v2)
                                .and_then(|ty| vec_types.get(ty))
                                .is_some_and(|&(_, n)| n == 4);
                            let mut acc: Option<AddrOrigin> = None;
                            for &sel in &ops[4..] {
                                let lane_o = if sel < v1_len {
                                    if v1_len == 4 && sel > 1 {
                                        AddrOrigin::UNROOTED
                                    } else {
                                        origin_of(&origins, v1)
                                    }
                                } else if v1_len > 0 && sel != u32::MAX {
                                    let lane = sel - v1_len;
                                    if v2_is_vec4 && lane > 1 {
                                        AddrOrigin::UNROOTED
                                    } else {
                                        origin_of(&origins, v2)
                                    }
                                } else {
                                    AddrOrigin::UNROOTED
                                };
                                acc = Some(match acc {
                                    Some(cur) => cur.intersect(lane_o),
                                    None => lane_o,
                                });
                            }
                            next_val = Some((ops[1], acc.unwrap_or(AddrOrigin::UNROOTED)));
                        }
                        OP_COMPOSITE_CONSTRUCT if ops.len() >= 3 => {
                            let is_vec4_scalars = ops.len() == 6
                                && vec_types.get(&ops[0]).is_some_and(|&(_, count)| count == 4);
                            let elems = if is_vec4_scalars {
                                &ops[2..4]
                            } else {
                                &ops[2..]
                            };
                            let mut acc = origin_of(&origins, elems[0]);
                            for &elem in &elems[1..] {
                                acc = acc.intersect(origin_of(&origins, elem));
                            }
                            next_val = Some((ops[1], acc));
                        }
                        OP_SELECT if ops.len() == 5 => {
                            let a = ops[3];
                            let b = ops[4];
                            let is_psb = psb_ptr_types.contains(&ops[0]);
                            let map = if is_psb { &psb_ptr_origins } else { &origins };
                            let a_ignored = is_zero_or_undef(a);
                            let b_ignored = is_zero_or_undef(b);
                            let o = match (a_ignored, b_ignored) {
                                (true, true) => AddrOrigin::UNROOTED,
                                (true, false) => origin_of(map, b),
                                (false, true) => origin_of(map, a),
                                (false, false) => origin_of(map, a).intersect(origin_of(map, b)),
                            };
                            if is_psb {
                                next_psb = Some((ops[1], o));
                            } else {
                                next_val = Some((ops[1], o));
                            }
                        }
                        OP_PHI if ops.len() >= 4 => {
                            let is_psb = psb_ptr_types.contains(&ops[0]);
                            let map = if is_psb { &psb_ptr_origins } else { &origins };
                            let mut acc: Option<AddrOrigin> = None;
                            let mut i = 2;
                            while i + 1 < ops.len() {
                                let val_id = ops[i];
                                if !is_zero_or_undef(val_id) {
                                    let vo = origin_of(map, val_id);
                                    acc = Some(match acc {
                                        Some(cur) => cur.intersect(vo),
                                        None => vo,
                                    });
                                }
                                i += 2;
                            }
                            let o = acc.unwrap_or(AddrOrigin::UNROOTED);
                            if is_psb {
                                next_psb = Some((ops[1], o));
                            } else {
                                next_val = Some((ops[1], o));
                            }
                        }
                        OP_FUNCTION_CALL if ops.len() >= 3 => {
                            let callee = ops[2];
                            let o = if let Some(&c_idx) = fn_index.get(&callee) {
                                let callee_ret = func_return_origins[c_idx];
                                if callee_ret == AddrOrigin::UNROOTED {
                                    AddrOrigin::UNROOTED
                                } else {
                                    let arg_origins: Vec<AddrOrigin> = ops[3..]
                                        .iter()
                                        .map(|&a| {
                                            if psb_ptr_vals.contains(&a) {
                                                origin_of(&psb_ptr_origins, a)
                                            } else {
                                                origin_of(&origins, a)
                                            }
                                        })
                                        .collect();
                                    callee_ret.instantiate(&arg_origins)
                                }
                            } else {
                                AddrOrigin::UNROOTED
                            };
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], o));
                            } else {
                                next_val = Some((ops[1], o));
                            }
                        }
                        _ => {}
                    }

                    if let Some((res_id, new_origin)) = next_val
                        && origins.get(&res_id).copied() != Some(new_origin)
                    {
                        origins.insert(res_id, new_origin);
                        changed = true;
                    }
                    if let Some((res_id, new_origin)) = next_psb
                        && psb_ptr_origins.get(&res_id).copied() != Some(new_origin)
                    {
                        psb_ptr_origins.insert(res_id, new_origin);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }

            // Clamp any unreachable self-referential values still at TOP back to UNROOTED.
            for origin in origins.values_mut() {
                if origin.top {
                    *origin = AddrOrigin::UNROOTED;
                }
            }
            for origin in psb_ptr_origins.values_mut() {
                if origin.top {
                    *origin = AddrOrigin::UNROOTED;
                }
            }

            // Collect direct PSB conversion sites, outgoing function calls, and return provenance.
            let mut unrooted = false;
            let mut has_non_psb_bitcast = false;
            let mut param_sinks: Vec<ParamSink> = Vec::new();
            let mut calls: Vec<(u32, Vec<AddrOrigin>)> = Vec::new();
            let mut ret_acc: Option<AddrOrigin> = None;

            for inst in &func.insts {
                let ops = inst.ops(words);
                match inst.opcode {
                    OP_CONVERT_U_TO_PTR if ops.len() == 3 && psb_ptr_types.contains(&ops[0]) => {
                        let addr_origin = origin_of(&origins, ops[2]);
                        if !addr_origin.is_concretely_rooted() {
                            if addr_origin.buf_cond.is_empty() {
                                unrooted = true;
                            } else {
                                let sink = ParamSink {
                                    cond: addr_origin.buf_cond,
                                };
                                if !param_sinks.contains(&sink) {
                                    param_sinks.push(sink);
                                }
                            }
                        }
                    }
                    OP_BITCAST
                        if ops.len() == 3
                            && psb_ptr_types.contains(&ops[0])
                            && !psb_ptr_vals.contains(&ops[2]) =>
                    {
                        has_non_psb_bitcast = true;
                        let addr_origin = origin_of(&origins, ops[2]);
                        if !addr_origin.is_concretely_rooted() {
                            if addr_origin.buf_cond.is_empty() {
                                unrooted = true;
                            } else {
                                let sink = ParamSink {
                                    cond: addr_origin.buf_cond,
                                };
                                if !param_sinks.contains(&sink) {
                                    param_sinks.push(sink);
                                }
                            }
                        }
                    }
                    OP_FUNCTION_CALL if ops.len() >= 3 => {
                        let callee = ops[2];
                        let arg_origins: Vec<AddrOrigin> = ops[3..]
                            .iter()
                            .map(|&a| {
                                if psb_ptr_vals.contains(&a) {
                                    origin_of(&psb_ptr_origins, a)
                                } else {
                                    origin_of(&origins, a)
                                }
                            })
                            .collect();
                        calls.push((callee, arg_origins));
                    }
                    OP_RETURN_VALUE if ops.len() == 1 => {
                        let ret_id = ops[0];
                        if !const_zero_ids.contains(&ret_id) {
                            let ro = if psb_ptr_vals.contains(&ret_id) {
                                origin_of(&psb_ptr_origins, ret_id)
                            } else {
                                origin_of(&origins, ret_id)
                            };
                            ret_acc = Some(match ret_acc {
                                Some(cur) => cur.intersect(ro),
                                None => ro,
                            });
                        }
                    }
                    _ => {}
                }
            }

            let unguarded_psb_bitcast = has_non_psb_bitcast
                && has_unguarded_psb_bitcast(
                    words,
                    func,
                    int32_types,
                    float32_types,
                    vec_types,
                    ptr_types,
                    psb_ptr_types,
                    &psb_ptr_vals,
                    const_u32_words,
                );
            psb_ptr_vals_by_fn[idx] = psb_ptr_vals;
            local_vars_by_fn[idx] = local_vars.into_keys().collect();
            let new_ret = ret_acc.unwrap_or(AddrOrigin::UNROOTED);
            if func_return_origins[idx] != new_ret {
                func_return_origins[idx] = new_ret;
                return_changed = true;
            }
            summaries[idx] = FuncSummary {
                unrooted,
                unguarded_psb_bitcast,
                psb_write_sink: PsbTaint::EMPTY,
                psb_taint_calls: Vec::new(),
                param_sinks,
                calls,
            };
        }

        if !return_changed {
            break;
        }
    }

    // Interprocedural read-only PSB-bitcast taint analysis (#730):
    // Even when a non-PSB -> `PhysicalStorageBuffer` `OpBitcast` passes the exact `#715`
    // bounds check, fail closed unless every derived pointer is proven read-only (`OpLoad` /
    // `OpAtomicLoad`).
    let mut func_ret_taints: Vec<PsbTaint> = vec![PsbTaint::EMPTY; funcs.len()];
    let mut ret_taint_converged = false;
    let max_taint_ret_iters = funcs.len().min(64) + 2;
    for _ in 0..max_taint_ret_iters {
        let mut ret_taint_changed = false;
        for (idx, func) in funcs.iter().enumerate() {
            let psb_ptr_vals = &psb_ptr_vals_by_fn[idx];
            let local_vars = &local_vars_by_fn[idx];
            let mut val_taints: HashMap<u32, PsbTaint> = HashMap::new();
            let mut local_var_taints: HashMap<u32, PsbTaint> = HashMap::new();
            for (p_idx, &(_, p_id)) in func.params.iter().enumerate() {
                val_taints.insert(p_id, PsbTaint::param(p_idx));
            }
            let get_taint =
                |vt: &HashMap<u32, PsbTaint>, lvt: &HashMap<u32, PsbTaint>, id: u32| -> PsbTaint {
                    vt.get(&id)
                        .copied()
                        .unwrap_or_else(|| lvt.get(&id).copied().unwrap_or(PsbTaint::EMPTY))
                };
            let merge_taint = |map: &mut HashMap<u32, PsbTaint>, id: u32, t: PsbTaint| -> bool {
                if t.is_empty() {
                    return false;
                }
                let prev = map.get(&id).copied().unwrap_or(PsbTaint::EMPTY);
                let next = prev.union(t);
                if next != prev {
                    map.insert(id, next);
                    true
                } else {
                    false
                }
            };

            let mut intra_converged = false;
            for _ in 0..64 {
                let mut changed = false;
                for inst in &func.insts {
                    let ops = inst.ops(words);
                    match inst.opcode {
                        OP_VARIABLE => {
                            if ops.len() >= 4 && local_vars.contains(&ops[1]) {
                                let t = get_taint(&val_taints, &local_var_taints, ops[3]);
                                changed |= merge_taint(&mut local_var_taints, ops[1], t);
                            }
                        }
                        OP_LOAD if ops.len() >= 3 => {
                            let ptr = ops[2];
                            if local_vars.contains(&ptr) {
                                let t = local_var_taints
                                    .get(&ptr)
                                    .copied()
                                    .unwrap_or(PsbTaint::EMPTY);
                                changed |= merge_taint(&mut val_taints, ops[1], t);
                            }
                        }
                        OP_STORE if ops.len() >= 2 => {
                            if local_vars.contains(&ops[0]) {
                                let t = get_taint(&val_taints, &local_var_taints, ops[1]);
                                changed |= merge_taint(&mut local_var_taints, ops[0], t);
                            }
                        }
                        OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED if ops.len() >= 2 => {
                            if local_vars.contains(&ops[0]) && local_vars.contains(&ops[1]) {
                                let t = local_var_taints
                                    .get(&ops[1])
                                    .copied()
                                    .unwrap_or(PsbTaint::EMPTY);
                                changed |= merge_taint(&mut local_var_taints, ops[0], t);
                            }
                        }
                        OP_ACCESS_CHAIN
                        | OP_IN_BOUNDS_ACCESS_CHAIN
                        | OP_PTR_ACCESS_CHAIN
                        | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                            if ops.len() >= 3 =>
                        {
                            let t = get_taint(&val_taints, &local_var_taints, ops[2]);
                            changed |= merge_taint(&mut val_taints, ops[1], t);
                        }
                        OP_COPY_OBJECT if ops.len() == 3 => {
                            let t = get_taint(&val_taints, &local_var_taints, ops[2]);
                            changed |= merge_taint(&mut val_taints, ops[1], t);
                        }
                        OP_BITCAST if ops.len() == 3 && psb_ptr_types.contains(&ops[0]) => {
                            let t = if !psb_ptr_vals.contains(&ops[2]) {
                                PsbTaint::BITCAST
                            } else {
                                get_taint(&val_taints, &local_var_taints, ops[2])
                            };
                            changed |= merge_taint(&mut val_taints, ops[1], t);
                        }
                        OP_PHI if ops.len() >= 4 => {
                            let mut acc = PsbTaint::EMPTY;
                            let mut i = 2;
                            while i + 1 < ops.len() {
                                acc = acc.union(get_taint(&val_taints, &local_var_taints, ops[i]));
                                i += 2;
                            }
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                        }
                        OP_SELECT if ops.len() == 5 => {
                            let acc = get_taint(&val_taints, &local_var_taints, ops[3])
                                .union(get_taint(&val_taints, &local_var_taints, ops[4]));
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                        }
                        OP_COMPOSITE_CONSTRUCT if ops.len() >= 3 => {
                            let mut acc = PsbTaint::EMPTY;
                            for &elem in &ops[2..] {
                                acc = acc.union(get_taint(&val_taints, &local_var_taints, elem));
                            }
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                        }
                        OP_COMPOSITE_INSERT if ops.len() >= 4 => {
                            let acc = get_taint(&val_taints, &local_var_taints, ops[2])
                                .union(get_taint(&val_taints, &local_var_taints, ops[3]));
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                        }
                        OP_COMPOSITE_EXTRACT if ops.len() >= 3 => {
                            let t = get_taint(&val_taints, &local_var_taints, ops[2]);
                            changed |= merge_taint(&mut val_taints, ops[1], t);
                        }
                        OP_VECTOR_SHUFFLE if ops.len() >= 4 => {
                            let acc = get_taint(&val_taints, &local_var_taints, ops[2])
                                .union(get_taint(&val_taints, &local_var_taints, ops[3]));
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                        }
                        OP_FUNCTION_CALL if ops.len() >= 3 => {
                            if let Some(&c_idx) = fn_index.get(&ops[2]) {
                                let callee_ret = func_ret_taints[c_idx];
                                if !callee_ret.is_empty() {
                                    let arg_taints: Vec<PsbTaint> = ops[3..]
                                        .iter()
                                        .map(|&a| get_taint(&val_taints, &local_var_taints, a))
                                        .collect();
                                    let t = callee_ret.instantiate(&arg_taints);
                                    changed |= merge_taint(&mut val_taints, ops[1], t);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if !changed {
                    intra_converged = true;
                    break;
                }
            }

            let mut write_sink = if !intra_converged {
                // Fail closed if intraprocedural taint propagation did not converge.
                if val_taints.values().any(|t| t.bitcast)
                    || local_var_taints.values().any(|t| t.bitcast)
                {
                    PsbTaint::BITCAST
                } else {
                    PsbTaint::EMPTY
                }
            } else {
                PsbTaint::EMPTY
            };
            let mut taint_calls: Vec<(u32, Vec<PsbTaint>)> = Vec::new();
            let mut ret_taint = PsbTaint::EMPTY;

            for inst in &func.insts {
                let ops = inst.ops(words);
                match inst.opcode {
                    OP_NOP
                    | OP_UNDEF
                    | OP_LINE
                    | OP_NO_LINE
                    | OP_FUNCTION
                    | OP_FUNCTION_PARAMETER
                    | OP_FUNCTION_END
                    | OP_LABEL
                    | OP_LOOP_MERGE
                    | OP_SELECTION_MERGE
                    | OP_BRANCH
                    | OP_KILL
                    | OP_RETURN
                    | OP_UNREACHABLE
                    | OP_LIFETIME_START
                    | OP_LIFETIME_STOP
                    | OP_TERMINATE_INVOCATION => {}
                    OP_VARIABLE => {
                        if ops.len() >= 4 && !local_vars.contains(&ops[1]) {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, ops[3]));
                        }
                    }
                    OP_LOAD if ops.len() >= 3 => {
                        if !local_vars.contains(&ops[2]) && psb_ptr_types.contains(&ops[0]) {
                            // Loading a PSB pointer value out of tainted PSB memory is untracked.
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, ops[2]));
                        }
                    }
                    OP_STORE if ops.len() >= 2 => {
                        if !local_vars.contains(&ops[0]) {
                            write_sink = write_sink
                                .union(get_taint(&val_taints, &local_var_taints, ops[0]))
                                .union(get_taint(&val_taints, &local_var_taints, ops[1]));
                        }
                    }
                    OP_COPY_MEMORY if ops.len() >= 2 => {
                        if !local_vars.contains(&ops[0]) {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, ops[0]));
                            if local_vars.contains(&ops[1]) {
                                write_sink = write_sink.union(
                                    local_var_taints
                                        .get(&ops[1])
                                        .copied()
                                        .unwrap_or(PsbTaint::EMPTY),
                                );
                            }
                        }
                    }
                    OP_COPY_MEMORY_SIZED if ops.len() >= 3 => {
                        if !local_vars.contains(&ops[0]) {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, ops[0]));
                            if local_vars.contains(&ops[1]) {
                                write_sink = write_sink.union(
                                    local_var_taints
                                        .get(&ops[1])
                                        .copied()
                                        .unwrap_or(PsbTaint::EMPTY),
                                );
                            }
                        }
                        write_sink =
                            write_sink.union(get_taint(&val_taints, &local_var_taints, ops[2]));
                    }
                    OP_ACCESS_CHAIN
                    | OP_IN_BOUNDS_ACCESS_CHAIN
                    | OP_PTR_ACCESS_CHAIN
                    | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                        if ops.len() >= 3 =>
                    {
                        for &idx_id in &ops[3..] {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, idx_id));
                        }
                    }
                    OP_COPY_OBJECT
                    | OP_COMPOSITE_CONSTRUCT
                    | OP_COMPOSITE_INSERT
                    | OP_COMPOSITE_EXTRACT
                    | OP_VECTOR_SHUFFLE => {}
                    OP_PHI => {}
                    OP_SELECT if ops.len() == 5 => {
                        write_sink =
                            write_sink.union(get_taint(&val_taints, &local_var_taints, ops[2]));
                    }
                    OP_BITCAST if ops.len() == 3 => {
                        if !psb_ptr_types.contains(&ops[0]) {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, ops[2]));
                        }
                    }
                    OP_ATOMIC_LOAD if ops.len() >= 3 => {
                        if psb_ptr_types.contains(&ops[0]) {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, ops[2]));
                        }
                        for &op_id in &ops[3..] {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, op_id));
                        }
                    }
                    OP_ATOMIC_STORE | OP_ATOMIC_FLAG_CLEAR => {
                        for &op_id in ops {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, op_id));
                        }
                    }
                    OP_ATOMIC_EXCHANGE
                    | OP_ATOMIC_COMPARE_EXCHANGE
                    | OP_ATOMIC_COMPARE_EXCHANGE_WEAK
                    | OP_ATOMIC_I_INCREMENT
                    | OP_ATOMIC_I_DECREMENT
                    | OP_ATOMIC_I_ADD
                    | OP_ATOMIC_I_SUB
                    | OP_ATOMIC_S_MIN
                    | OP_ATOMIC_U_MIN
                    | OP_ATOMIC_S_MAX
                    | OP_ATOMIC_U_MAX
                    | OP_ATOMIC_AND
                    | OP_ATOMIC_OR
                    | OP_ATOMIC_XOR
                    | OP_ATOMIC_FLAG_TEST_AND_SET
                    | OP_ATOMIC_F_MIN_EXT
                    | OP_ATOMIC_F_MAX_EXT
                    | OP_ATOMIC_F_ADD_EXT => {
                        for &op_id in ops.iter().skip(2) {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, op_id));
                        }
                    }
                    OP_BRANCH_CONDITIONAL | OP_SWITCH if !ops.is_empty() => {
                        write_sink =
                            write_sink.union(get_taint(&val_taints, &local_var_taints, ops[0]));
                    }
                    OP_EXT_INST | OP_EXT_INST_WITH_FORWARD_REFS_KHR if ops.len() >= 4 => {
                        for &op_id in &ops[4..] {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, op_id));
                        }
                    }
                    OP_FUNCTION_CALL if ops.len() >= 3 => {
                        let callee = ops[2];
                        let arg_taints: Vec<PsbTaint> = ops[3..]
                            .iter()
                            .map(|&a| get_taint(&val_taints, &local_var_taints, a))
                            .collect();
                        if fn_index.contains_key(&callee) {
                            taint_calls.push((callee, arg_taints));
                        } else {
                            // Fail closed when any tainted value is passed to an unknown callee.
                            for at in arg_taints {
                                write_sink = write_sink.union(at);
                            }
                        }
                    }
                    OP_RETURN_VALUE if ops.len() == 1 => {
                        ret_taint =
                            ret_taint.union(get_taint(&val_taints, &local_var_taints, ops[0]));
                    }
                    _ => {
                        // Any other/unhandled opcode consuming a tainted ID fails closed.
                        for &op_id in ops {
                            if let Some(&t) = val_taints.get(&op_id) {
                                write_sink = write_sink.union(t);
                            } else if let Some(&t) = local_var_taints.get(&op_id) {
                                write_sink = write_sink.union(t);
                            }
                        }
                    }
                }
            }

            if func_ret_taints[idx] != ret_taint {
                func_ret_taints[idx] = ret_taint;
                ret_taint_changed = true;
            }
            summaries[idx].psb_write_sink = write_sink;
            summaries[idx].psb_taint_calls = taint_calls;
        }
        if !ret_taint_changed {
            ret_taint_converged = true;
            break;
        }
    }
    if !ret_taint_converged {
        for summary in &mut summaries {
            summary.psb_write_sink.bitcast = true;
        }
    }

    // Interprocedural sink propagation across helper `OpFunctionCall`s (bounded fixed-point).
    let max_iters = summaries.len().min(64) + 1;
    let mut sinks_converged = false;
    for _ in 0..max_iters {
        let mut changed = false;
        for idx in 0..summaries.len() {
            let mut new_unrooted = summaries[idx].unrooted;
            let mut new_write_sink = summaries[idx].psb_write_sink;
            let mut add_sinks: Vec<ParamSink> = Vec::new();
            for (callee_id, arg_origins) in &summaries[idx].calls {
                let Some(&c_idx) = fn_index.get(callee_id) else {
                    continue;
                };
                if summaries[c_idx].unrooted {
                    new_unrooted = true;
                }
                for &sink in &summaries[c_idx].param_sinks {
                    let combined = sink.cond.instantiate(arg_origins);
                    if !combined.is_true() {
                        if combined.is_empty() {
                            new_unrooted = true;
                        } else {
                            let propagated = ParamSink { cond: combined };
                            if !summaries[idx].param_sinks.contains(&propagated)
                                && !add_sinks.contains(&propagated)
                            {
                                add_sinks.push(propagated);
                            }
                        }
                    }
                }
            }
            for (callee_id, arg_taints) in &summaries[idx].psb_taint_calls {
                let Some(&c_idx) = fn_index.get(callee_id) else {
                    continue;
                };
                let callee_sink = summaries[c_idx].psb_write_sink;
                if !callee_sink.is_empty() {
                    new_write_sink = new_write_sink.union(callee_sink.instantiate(arg_taints));
                }
            }
            if new_unrooted && !summaries[idx].unrooted {
                summaries[idx].unrooted = true;
                changed = true;
            }
            if new_write_sink != summaries[idx].psb_write_sink {
                summaries[idx].psb_write_sink = new_write_sink;
                changed = true;
            }
            if !add_sinks.is_empty() {
                summaries[idx].param_sinks.extend(add_sinks);
                changed = true;
            }
        }
        if !changed {
            sinks_converged = true;
            break;
        }
    }
    if !sinks_converged {
        for summary in &mut summaries {
            if !summary.psb_taint_calls.is_empty() {
                summary.psb_write_sink.bitcast = true;
            }
        }
    }

    let uses_unrooted_bda = entry_ids.iter().any(|entry_id| {
        fn_index
            .get(entry_id)
            .is_some_and(|&idx| summaries[idx].unrooted)
    });

    // Exact DFS reachability over the call graph from `entry_ids` for `unbounded_psb_bitcast`:
    // fail closed on any reachable unguarded bitcast OR any reachable bitcast-derived mutation
    // or untracked consumer.
    let mut visited = vec![false; summaries.len()];
    let mut stack: Vec<usize> = entry_ids
        .iter()
        .filter_map(|id| fn_index.get(id).copied())
        .collect();
    let mut uses_unbounded_psb_bitcast = false;
    while let Some(idx) = stack.pop() {
        if visited[idx] {
            continue;
        }
        visited[idx] = true;
        if summaries[idx].unguarded_psb_bitcast || summaries[idx].psb_write_sink.bitcast {
            uses_unbounded_psb_bitcast = true;
            break;
        }
        for (callee_id, _) in &summaries[idx].calls {
            if let Some(&c_idx) = fn_index.get(callee_id)
                && !visited[c_idx]
            {
                stack.push(c_idx);
            }
        }
    }

    SpirvPsbFlags {
        uses_unrooted_bda,
        uses_unbounded_psb_bitcast,
    }
}

/// Returns `true` if `func` executes any non-PSB -> `ptr PhysicalStorageBuffer` `OpBitcast`
/// that is NOT function-locally inside the true-edge selection region of an exact `#715`
/// overflow-safe V# byte-size bounds check correlated to the bitcast address.
///
/// Fails closed (returns `true`) on any malformed CFG, duplicate SSA/label definition,
/// unrecognized pointer element width, unrelated branch condition, or mismatched offset.
#[allow(clippy::too_many_arguments)]
fn has_unguarded_psb_bitcast(
    words: &[u32],
    func: &SpirvFunc,
    int32_types: &HashMap<u32, u32>,
    float32_types: &std::collections::HashSet<u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    ptr_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &std::collections::HashSet<u32>,
    psb_ptr_vals: &std::collections::HashSet<u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
) -> bool {
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_BITCAST: u32 = 124;
    const OP_I_ADD: u32 = 128;
    const OP_I_SUB: u32 = 130;
    const OP_I_ADD_CARRY: u32 = 149;
    const OP_U_MUL_EXTENDED: u32 = 151;
    const OP_LOGICAL_AND: u32 = 167;
    const OP_SELECT: u32 = 169;
    const OP_I_EQUAL: u32 = 170;
    const OP_I_NOT_EQUAL: u32 = 171;
    const OP_U_LESS_THAN_EQUAL: u32 = 178;
    const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
    const OP_BITWISE_AND: u32 = 199;
    const OP_LOOP_MERGE: u32 = 246;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_LABEL: u32 = 248;
    const OP_BRANCH: u32 = 249;
    const OP_BRANCH_CONDITIONAL: u32 = 250;
    const OP_SWITCH: u32 = 251;
    const OP_KILL: u32 = 252;
    const OP_RETURN: u32 = 253;
    const OP_RETURN_VALUE: u32 = 254;
    const OP_UNREACHABLE: u32 = 255;
    const OP_TERMINATE_INVOCATION: u32 = 4416;
    const STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
    const MAX_AND_NODES: usize = 64;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct BoundsGuard {
        byte_size_id: u32,
        byte_off_id: u32,
        access_bytes: u32,
    }

    struct RawBlock {
        /// `(merge_lbl, cond_id, true_lbl, false_lbl)` for a valid `OpSelectionMerge`
        /// immediately followed by `OpBranchConditional`.
        selection: Option<(u32, u32, u32, u32)>,
        succ_labels: Vec<u32>,
    }

    let const_u32_val = |id: u32| -> Option<u32> {
        let &(ty, raw) = const_u32_words.get(&id)?;
        int32_types.get(&ty)?;
        Some(raw)
    };

    let psb_ptr_elem_bytes = |ptr_ty: u32| -> Option<u32> {
        let &(sc, pointee) = ptr_types.get(&ptr_ty)?;
        if sc != STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER {
            return None;
        }
        if int32_types.contains_key(&pointee) || float32_types.contains(&pointee) {
            return Some(4);
        }
        let &(elem, count) = vec_types.get(&pointee)?;
        if (int32_types.contains_key(&elem) || float32_types.contains(&elem)) && count == 4 {
            return Some(16);
        }
        None
    };

    // Pass 1: build unique SSA definition map, basic blocks, and collect non-PSB -> PSB bitcasts.
    let mut def_inst: HashMap<u32, &SpirvFuncInst> = HashMap::new();
    let mut dup_defs: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut blocks: Vec<RawBlock> = Vec::new();
    let mut label_to_block: HashMap<u32, usize> = HashMap::new();
    let mut bitcast_sites: Vec<(usize, u32, u32)> = Vec::new();
    let mut cur_block: Option<usize> = None;
    let mut pending_merge: Option<u32> = None;
    let mut prev_was_sel_merge = false;
    let mut merge_conflict = false;
    let mut terminated = false;

    for inst in &func.insts {
        let ops = inst.ops(words);
        match inst.opcode {
            OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_I_ADD
            | OP_I_SUB
            | OP_I_ADD_CARRY
            | OP_U_MUL_EXTENDED
            | OP_LOGICAL_AND
            | OP_SELECT
            | OP_I_EQUAL
            | OP_I_NOT_EQUAL
            | OP_U_LESS_THAN_EQUAL
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_BITWISE_AND
                if ops.len() >= 2 =>
            {
                let res_id = ops[1];
                if !dup_defs.contains(&res_id) && def_inst.insert(res_id, inst).is_some() {
                    def_inst.remove(&res_id);
                    dup_defs.insert(res_id);
                }
            }
            _ => {}
        }

        if inst.opcode == OP_LABEL {
            if ops.len() != 1 {
                return true;
            }
            let lbl = ops[0];
            let idx = blocks.len();
            if label_to_block.insert(lbl, idx).is_some() {
                return true;
            }
            blocks.push(RawBlock {
                selection: None,
                succ_labels: Vec::new(),
            });
            cur_block = Some(idx);
            pending_merge = None;
            prev_was_sel_merge = false;
            merge_conflict = false;
            terminated = false;
            continue;
        }

        if inst.opcode == OP_BITCAST
            && ops.len() == 3
            && psb_ptr_types.contains(&ops[0])
            && !psb_ptr_vals.contains(&ops[2])
        {
            let Some(b_idx) = cur_block else {
                return true;
            };
            if terminated {
                return true;
            }
            bitcast_sites.push((b_idx, ops[0], ops[2]));
        }

        let Some(b_idx) = cur_block else {
            continue;
        };
        if terminated {
            continue;
        }

        match inst.opcode {
            OP_SELECTION_MERGE => {
                if ops.len() == 2 && pending_merge.is_none() && !merge_conflict {
                    pending_merge = Some(ops[0]);
                    prev_was_sel_merge = true;
                } else {
                    pending_merge = None;
                    prev_was_sel_merge = false;
                    merge_conflict = true;
                }
            }
            OP_LOOP_MERGE => {
                pending_merge = None;
                prev_was_sel_merge = false;
                merge_conflict = true;
            }
            OP_BRANCH => {
                if ops.len() == 1 {
                    blocks[b_idx].succ_labels.push(ops[0]);
                }
                pending_merge = None;
                prev_was_sel_merge = false;
                terminated = true;
            }
            OP_BRANCH_CONDITIONAL => {
                if ops.len() >= 3 {
                    let cond_id = ops[0];
                    let true_lbl = ops[1];
                    let false_lbl = ops[2];
                    blocks[b_idx].succ_labels.push(true_lbl);
                    if false_lbl != true_lbl {
                        blocks[b_idx].succ_labels.push(false_lbl);
                    }
                    if prev_was_sel_merge
                        && !merge_conflict
                        && let Some(merge_lbl) = pending_merge
                    {
                        blocks[b_idx].selection = Some((merge_lbl, cond_id, true_lbl, false_lbl));
                    }
                }
                pending_merge = None;
                prev_was_sel_merge = false;
                terminated = true;
            }
            OP_SWITCH => {
                if ops.len() >= 2 {
                    let push_unique = |v: &mut Vec<u32>, lbl: u32| {
                        if !v.contains(&lbl) {
                            v.push(lbl);
                        }
                    };
                    push_unique(&mut blocks[b_idx].succ_labels, ops[1]);
                    let mut i = 2;
                    while i + 1 < ops.len() {
                        push_unique(&mut blocks[b_idx].succ_labels, ops[i + 1]);
                        i += 2;
                    }
                }
                pending_merge = None;
                prev_was_sel_merge = false;
                terminated = true;
            }
            OP_KILL | OP_RETURN | OP_RETURN_VALUE | OP_UNREACHABLE | OP_TERMINATE_INVOCATION => {
                pending_merge = None;
                prev_was_sel_merge = false;
                terminated = true;
            }
            _ => {
                prev_was_sel_merge = false;
            }
        }
    }

    if blocks.is_empty() || bitcast_sites.is_empty() {
        return !bitcast_sites.is_empty();
    }

    // Build successor / predecessor adjacency lists over resolved block indices.
    let mut succs: Vec<Vec<usize>> = Vec::with_capacity(blocks.len());
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    for (b_idx, block) in blocks.iter().enumerate() {
        let mut s = Vec::with_capacity(block.succ_labels.len());
        for &lbl in &block.succ_labels {
            if let Some(&target) = label_to_block.get(&lbl)
                && !s.contains(&target)
            {
                s.push(target);
                preds[target].push(b_idx);
            }
        }
        succs.push(s);
    }

    // Entry reachability from block 0.
    let mut reachable_from_entry = vec![false; blocks.len()];
    let mut stack = vec![0usize];
    reachable_from_entry[0] = true;
    while let Some(b) = stack.pop() {
        for &next in &succs[b] {
            if !reachable_from_entry[next] {
                reachable_from_entry[next] = true;
                stack.push(next);
            }
        }
    }

    let get_def = |id: u32, expected_op: u32| -> Option<&[u32]> {
        let inst = def_inst.get(&id)?;
        (inst.opcode == expected_op).then(|| inst.ops(words))
    };

    // Decompose `cond_id` through `OpLogicalAnd` and extract all exact `#715` bounds-check pairs:
    // `OpULessThanEqual(access_const, byte_size)` AND
    // `OpULessThanEqual(byte_off, OpISub(byte_size, access_const))`
    // with the same `byte_size` ID and the same non-zero `u32` constant `access_const`.
    let extract_bounds_guards = |root_cond: u32| -> Vec<BoundsGuard> {
        let mut visited: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut work = vec![root_cond];
        let mut conjuncts: Vec<u32> = Vec::new();
        let mut nodes = 0usize;
        while let Some(id) = work.pop() {
            if !visited.insert(id) {
                continue;
            }
            nodes += 1;
            if nodes > MAX_AND_NODES {
                return Vec::new();
            }
            if let Some(ops) = get_def(id, OP_LOGICAL_AND)
                && ops.len() == 4
            {
                work.push(ops[2]);
                work.push(ops[3]);
            } else {
                conjuncts.push(id);
            }
        }

        let mut guards: Vec<BoundsGuard> = Vec::new();
        for &c1 in &conjuncts {
            let Some(ops1) = get_def(c1, OP_U_LESS_THAN_EQUAL) else {
                continue;
            };
            if ops1.len() != 4 {
                continue;
            }
            let Some(access_bytes) = const_u32_val(ops1[2]) else {
                continue;
            };
            if access_bytes == 0 {
                continue;
            }
            let byte_size_id = ops1[3];

            for &c2 in &conjuncts {
                if c2 == c1 {
                    continue;
                }
                let Some(ops2) = get_def(c2, OP_U_LESS_THAN_EQUAL) else {
                    continue;
                };
                if ops2.len() != 4 {
                    continue;
                }
                let byte_off_id = ops2[2];
                let max_off_id = ops2[3];
                let Some(sub_ops) = get_def(max_off_id, OP_I_SUB) else {
                    continue;
                };
                if sub_ops.len() == 4
                    && sub_ops[2] == byte_size_id
                    && const_u32_val(sub_ops[3]) == Some(access_bytes)
                {
                    let g = BoundsGuard {
                        byte_size_id,
                        byte_off_id,
                        access_bytes,
                    };
                    if !guards.contains(&g) {
                        guards.push(g);
                    }
                }
            }
        }
        guards
    };

    // Match `add_u64_offset` / `add_u64_offset_raw`:
    //   lo     = OpCompositeExtract(base_va, 0)
    //   hi     = OpCompositeExtract(base_va, 1)
    //   sum    = OpIAddCarry(lo, off_id)
    //   new_lo = OpCompositeExtract(sum, 0)
    //   carry  = OpCompositeExtract(sum, 1)
    //   new_hi = OpIAdd(hi, carry)
    //   addr   = OpCompositeConstruct(v2u32, new_lo, new_hi)
    let extract_add_u64_offset = |addr_id: u32| -> Option<u32> {
        let ctor = get_def(addr_id, OP_COMPOSITE_CONSTRUCT)?;
        if ctor.len() != 4 {
            return None;
        }
        let new_lo = ctor[2];
        let new_hi = ctor[3];
        let lo_ext = get_def(new_lo, OP_COMPOSITE_EXTRACT)?;
        if lo_ext.len() != 4 || lo_ext[3] != 0 {
            return None;
        }
        let sum_id = lo_ext[2];
        let hi_add = get_def(new_hi, OP_I_ADD)?;
        if hi_add.len() != 4 {
            return None;
        }
        let match_hi_pair = |hi_id: u32, carry_id: u32| -> Option<u32> {
            let carry_ext = get_def(carry_id, OP_COMPOSITE_EXTRACT)?;
            if carry_ext.len() != 4 || carry_ext[2] != sum_id || carry_ext[3] != 1 {
                return None;
            }
            let hi_ext = get_def(hi_id, OP_COMPOSITE_EXTRACT)?;
            if hi_ext.len() != 4 || hi_ext[3] != 1 {
                return None;
            }
            Some(hi_ext[2])
        };
        let base_va =
            match_hi_pair(hi_add[2], hi_add[3]).or_else(|| match_hi_pair(hi_add[3], hi_add[2]))?;
        let sum_ops = get_def(sum_id, OP_I_ADD_CARRY)?;
        if sum_ops.len() != 4 {
            return None;
        }
        let is_base_lo = |id: u32| -> bool {
            get_def(id, OP_COMPOSITE_EXTRACT)
                .is_some_and(|ops| ops.len() == 4 && ops[2] == base_va && ops[3] == 0)
        };
        if is_base_lo(sum_ops[2]) {
            Some(sum_ops[3])
        } else if is_base_lo(sum_ops[3]) {
            Some(sum_ops[2])
        } else {
            None
        }
    };

    // Match `base_va` produced by `extract_vsharp_base_and_size` (`dxil/emit/descriptors.rs`).
    let vsharp_from_base = |base_id: u32| -> Option<u32> {
        let ctor = get_def(base_id, OP_COMPOSITE_CONSTRUCT)?;
        if ctor.len() != 4 {
            return None;
        }
        let lo_ext = get_def(ctor[2], OP_COMPOSITE_EXTRACT)?;
        if lo_ext.len() != 4 || lo_ext[3] != 0 {
            return None;
        }
        let vsharp = lo_ext[2];
        let hi_and = get_def(ctor[3], OP_BITWISE_AND)?;
        if hi_and.len() != 4 {
            return None;
        }
        let is_hi_raw = |id: u32| -> bool {
            get_def(id, OP_COMPOSITE_EXTRACT)
                .is_some_and(|ops| ops.len() == 4 && ops[2] == vsharp && ops[3] == 1)
        };
        let mask_ok = (is_hi_raw(hi_and[2]) && const_u32_val(hi_and[3]) == Some(0xFFFF))
            || (is_hi_raw(hi_and[3]) && const_u32_val(hi_and[2]) == Some(0xFFFF));
        mask_ok.then_some(vsharp)
    };

    // Match `byte_size` produced by `extract_vsharp_base_and_size` (both root and stride-normalized).
    let vsharp_from_byte_size = |sz_id: u32| -> Option<u32> {
        if let Some(ext) = get_def(sz_id, OP_COMPOSITE_EXTRACT)
            && ext.len() == 4
            && ext[3] == 2
        {
            return Some(ext[2]);
        }
        // Normalized path: OpSelect(stride == 0, num_records, OpSelect(mul_hi != 0, u32::MAX, mul_lo)).
        let outer = get_def(sz_id, OP_SELECT)?;
        if outer.len() != 5 {
            return None;
        }
        let is_raw = outer[2];
        let num_records_id = outer[3];
        let struct_bytes_id = outer[4];
        let nr_ext = get_def(num_records_id, OP_COMPOSITE_EXTRACT)?;
        if nr_ext.len() != 4 || nr_ext[3] != 2 {
            return None;
        }
        let vsharp = nr_ext[2];
        let eq_raw = get_def(is_raw, OP_I_EQUAL)?;
        if eq_raw.len() != 4 {
            return None;
        }
        let stride_id = if const_u32_val(eq_raw[3]) == Some(0) {
            eq_raw[2]
        } else if const_u32_val(eq_raw[2]) == Some(0) {
            eq_raw[3]
        } else {
            return None;
        };
        let stride_and = get_def(stride_id, OP_BITWISE_AND)?;
        if stride_and.len() != 4 {
            return None;
        }
        let stride_shifted_id = if const_u32_val(stride_and[3]) == Some(0x3FFF) {
            stride_and[2]
        } else if const_u32_val(stride_and[2]) == Some(0x3FFF) {
            stride_and[3]
        } else {
            return None;
        };
        let sh = get_def(stride_shifted_id, OP_SHIFT_RIGHT_LOGICAL)?;
        if sh.len() != 4 || const_u32_val(sh[3]) != Some(16) {
            return None;
        }
        let hi_raw_ext = get_def(sh[2], OP_COMPOSITE_EXTRACT)?;
        if hi_raw_ext.len() != 4 || hi_raw_ext[2] != vsharp || hi_raw_ext[3] != 1 {
            return None;
        }
        let inner = get_def(struct_bytes_id, OP_SELECT)?;
        if inner.len() != 5 || const_u32_val(inner[3]) != Some(u32::MAX) {
            return None;
        }
        let lo_ext = get_def(inner[4], OP_COMPOSITE_EXTRACT)?;
        if lo_ext.len() != 4 || lo_ext[3] != 0 {
            return None;
        }
        let mul_id = lo_ext[2];
        let ne_ovf = get_def(inner[2], OP_I_NOT_EQUAL)?;
        if ne_ovf.len() != 4 {
            return None;
        }
        let hi_mul_id = if const_u32_val(ne_ovf[3]) == Some(0) {
            ne_ovf[2]
        } else if const_u32_val(ne_ovf[2]) == Some(0) {
            ne_ovf[3]
        } else {
            return None;
        };
        let hi_ext = get_def(hi_mul_id, OP_COMPOSITE_EXTRACT)?;
        if hi_ext.len() != 4 || hi_ext[2] != mul_id || hi_ext[3] != 1 {
            return None;
        }
        let mul = get_def(mul_id, OP_U_MUL_EXTENDED)?;
        if mul.len() != 4 {
            return None;
        }
        let ops_match = (mul[2] == num_records_id && mul[3] == stride_id)
            || (mul[3] == num_records_id && mul[2] == stride_id);
        ops_match.then_some(vsharp)
    };

    // Match `off_id` as `guarded_byte_off` or `guarded_byte_off + k`, returning `Some(k)`.
    let match_displaced_off = |off_id: u32, byte_off_id: u32| -> Option<u32> {
        if off_id == byte_off_id {
            return Some(0);
        }
        let add = get_def(off_id, OP_I_ADD)?;
        if add.len() != 4 {
            return None;
        }
        if add[2] == byte_off_id {
            const_u32_val(add[3])
        } else if add[3] == byte_off_id {
            const_u32_val(add[2])
        } else {
            None
        }
    };

    let addr_matches_guard = |addr_id: u32, elem_bytes: u32, g: BoundsGuard| -> bool {
        if let Some(off_id) = extract_add_u64_offset(addr_id) {
            if let Some(k) = match_displaced_off(off_id, g.byte_off_id) {
                return k
                    .checked_add(elem_bytes)
                    .is_some_and(|end| end <= g.access_bytes);
            }
            // Sub-dword aligned word offset: `word_off = (byte_off [+ k]) & !3u32`.
            if elem_bytes == 4
                && let Some(and_ops) = get_def(off_id, OP_BITWISE_AND)
                && and_ops.len() == 4
            {
                let total_off = if const_u32_val(and_ops[3]) == Some(!3u32) {
                    Some(and_ops[2])
                } else if const_u32_val(and_ops[2]) == Some(!3u32) {
                    Some(and_ops[3])
                } else {
                    None
                };
                if let Some(to) = total_off
                    && let Some(k) = match_displaced_off(to, g.byte_off_id)
                {
                    return k < g.access_bytes;
                }
            }
            return false;
        }
        // Static zero-offset `cbufferLoadLegacy` omits `add_u64_offset` and bitcasts `cb_base`
        // directly; require `byte_off == 0`, sufficient `access_bytes`, and matching V# root.
        if const_u32_val(g.byte_off_id) == Some(0)
            && elem_bytes <= g.access_bytes
            && let Some(v_base) = vsharp_from_base(addr_id)
            && vsharp_from_byte_size(g.byte_size_id) == Some(v_base)
        {
            return true;
        }
        false
    };

    struct GuardHeader {
        hdr_idx: usize,
        true_idx: usize,
        merge_idx: usize,
        guards: Vec<BoundsGuard>,
        /// Lazily computed exact set of blocks strictly guarded by edge `hdr_idx -> true_idx`.
        region_cache: Option<Vec<bool>>,
    }

    let mut guard_headers: Vec<GuardHeader> = Vec::new();
    for (h_idx, block) in blocks.iter().enumerate() {
        if !reachable_from_entry[h_idx] {
            continue;
        }
        let Some((merge_lbl, cond_id, true_lbl, false_lbl)) = block.selection else {
            continue;
        };
        if true_lbl == merge_lbl || true_lbl == false_lbl {
            continue;
        }
        let (Some(&merge_idx), Some(&true_idx)) = (
            label_to_block.get(&merge_lbl),
            label_to_block.get(&true_lbl),
        ) else {
            continue;
        };
        let guards = extract_bounds_guards(cond_id);
        if guards.is_empty() {
            continue;
        }
        guard_headers.push(GuardHeader {
            hdr_idx: h_idx,
            true_idx,
            merge_idx,
            guards,
            region_cache: None,
        });
    }

    if guard_headers.is_empty() {
        return true;
    }

    let header_guards_block = |gh: &mut GuardHeader, target_idx: usize| -> bool {
        if target_idx == gh.hdr_idx || target_idx == gh.merge_idx {
            return false;
        }
        if target_idx == gh.true_idx
            && target_idx != 0
            && preds[target_idx].len() == 1
            && preds[target_idx][0] == gh.hdr_idx
        {
            return true;
        }
        let region = gh.region_cache.get_or_insert_with(|| {
            // Blocks reachable from entry without traversing the single edge `hdr_idx -> true_idx`.
            let mut without_ht = vec![false; blocks.len()];
            let mut s = vec![0usize];
            without_ht[0] = true;
            while let Some(b) = s.pop() {
                for &next in &succs[b] {
                    if b == gh.hdr_idx && next == gh.true_idx {
                        continue;
                    }
                    if !without_ht[next] {
                        without_ht[next] = true;
                        s.push(next);
                    }
                }
            }
            // Blocks reachable from `true_idx` without entering `merge_idx`.
            let mut guarded = vec![false; blocks.len()];
            if !without_ht[gh.true_idx] && gh.true_idx != gh.hdr_idx && gh.true_idx != gh.merge_idx
            {
                let mut s = vec![gh.true_idx];
                guarded[gh.true_idx] = true;
                while let Some(b) = s.pop() {
                    for &next in &succs[b] {
                        if next == gh.merge_idx || next == gh.hdr_idx || without_ht[next] {
                            continue;
                        }
                        if !guarded[next] {
                            guarded[next] = true;
                            s.push(next);
                        }
                    }
                }
            }
            guarded
        });
        region[target_idx]
    };

    for (b_idx, ptr_ty, addr_id) in bitcast_sites {
        let Some(elem_bytes) = psb_ptr_elem_bytes(ptr_ty) else {
            return true;
        };
        let mut is_guarded = false;
        for gh in &mut guard_headers {
            if !header_guards_block(gh, b_idx) {
                continue;
            }
            if gh
                .guards
                .iter()
                .any(|&g| addr_matches_guard(addr_id, elem_bytes, g))
            {
                is_guarded = true;
                break;
            }
        }
        if !is_guarded {
            return true;
        }
    }

    false
}

struct ParsedSpirvModule {
    main_entries: Vec<(u32, u32)>, // (exec_model, entry_id)
    local_sizes: Vec<(u32, [u32; 3])>,
    local_size_ids: Vec<(u32, [u32; 3])>,
    int32_types: HashMap<u32, u32>,
    float32_types: std::collections::HashSet<u32>,
    vec_types: HashMap<u32, (u32, u32)>,
    struct_members: HashMap<u32, Vec<u32>>,
    ptr_types: HashMap<u32, (u32, u32)>,
    psb_ptr_types: std::collections::HashSet<u32>,
    pc_vars: HashMap<u32, u32>,
    const_u32_words: HashMap<u32, (u32, u32)>,
    const_ids: std::collections::HashSet<u32>,
    const_zero_ids: std::collections::HashSet<u32>,
    undef_ids: std::collections::HashSet<u32>,
    funcs: Vec<SpirvFunc>,
}

fn parse_spirv_module_for_meta(words: &[u32]) -> Option<ParsedSpirvModule> {
    const SPIRV_MAGIC: u32 = 0x0723_0203;
    const SPIRV_HEADER_WORDS: usize = 5;
    const OP_UNDEF: u32 = 1;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_TYPE_FORWARD_POINTER: u32 = 39;
    const OP_CONSTANT_TRUE: u32 = 41;
    const OP_CONSTANT_FALSE: u32 = 42;
    const OP_CONSTANT: u32 = 43;
    const OP_CONSTANT_COMPOSITE: u32 = 44;
    const OP_CONSTANT_NULL: u32 = 46;
    const OP_SPEC_CONSTANT_TRUE: u32 = 48;
    const OP_SPEC_CONSTANT_FALSE: u32 = 49;
    const OP_SPEC_CONSTANT: u32 = 50;
    const OP_SPEC_CONSTANT_COMPOSITE: u32 = 51;
    const OP_SPEC_CONSTANT_OP: u32 = 52;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_PARAMETER: u32 = 55;
    const OP_FUNCTION_END: u32 = 56;
    const OP_VARIABLE: u32 = 59;
    const OP_EXECUTION_MODE_ID: u32 = 331;
    const EXEC_MODE_LOCAL_SIZE: u32 = 17;
    const EXEC_MODE_LOCAL_SIZE_ID: u32 = 38;
    const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;
    const STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

    if words.len() < SPIRV_HEADER_WORDS || words[0] != SPIRV_MAGIC {
        return None;
    }

    let mut in_functions = false;
    let mut main_entries: Vec<(u32, u32)> = Vec::new();
    let mut local_sizes: Vec<(u32, [u32; 3])> = Vec::new();
    let mut local_size_ids: Vec<(u32, [u32; 3])> = Vec::new();
    let mut int32_types: HashMap<u32, u32> = HashMap::new();
    let mut float32_types: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut vec_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut struct_members: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut ptr_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut psb_ptr_types: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut pc_vars: HashMap<u32, u32> = HashMap::new();
    let mut const_u32_words: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut const_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut const_zero_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut undef_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut funcs: Vec<SpirvFunc> = Vec::new();
    let mut cur_func: Option<SpirvFunc> = None;

    let mut at = SPIRV_HEADER_WORDS;
    while at < words.len() {
        let header = words[at];
        let wc = (header >> 16) as usize;
        let opcode = header & 0xFFFF;
        let end = at.checked_add(wc)?;
        if wc == 0 || end > words.len() {
            return None;
        }
        let ops = &words[at + 1..end];
        if opcode == OP_FUNCTION {
            if cur_func.is_some() || ops.len() < 4 {
                return None;
            }
            in_functions = true;
            cur_func = Some(SpirvFunc {
                id: ops[1],
                params: Vec::new(),
                insts: Vec::new(),
            });
        } else if opcode == OP_FUNCTION_END {
            let f = cur_func.take()?;
            funcs.push(f);
        } else if let Some(ref mut f) = cur_func {
            if opcode == OP_FUNCTION_PARAMETER {
                if ops.len() < 2 {
                    return None;
                }
                f.params.push((ops[0], ops[1]));
            } else {
                f.insts.push(SpirvFuncInst {
                    opcode,
                    start: at,
                    len: wc,
                });
            }
        } else if !in_functions {
            match opcode {
                OP_ENTRY_POINT => {
                    if ops.len() < 3 {
                        return None;
                    }
                    let is_main = spirv_literal_string_eq(&ops[2..], "main")?;
                    if is_main {
                        main_entries.push((ops[0], ops[1]));
                    }
                }
                OP_EXECUTION_MODE => {
                    if ops.len() < 2 {
                        return None;
                    }
                    if ops[1] == EXEC_MODE_LOCAL_SIZE {
                        if ops.len() != 5 {
                            return None;
                        }
                        local_sizes.push((ops[0], [ops[2], ops[3], ops[4]]));
                    }
                }
                OP_EXECUTION_MODE_ID => {
                    if ops.len() < 2 {
                        return None;
                    }
                    if ops[1] == EXEC_MODE_LOCAL_SIZE_ID {
                        if ops.len() != 5 {
                            return None;
                        }
                        local_size_ids.push((ops[0], [ops[2], ops[3], ops[4]]));
                    }
                }
                OP_TYPE_INT => {
                    if ops.len() == 3 && ops[1] == 32 && (ops[2] == 0 || ops[2] == 1) {
                        int32_types.insert(ops[0], ops[2]);
                    }
                }
                OP_TYPE_FLOAT => {
                    if ops.len() == 2 && ops[1] == 32 {
                        float32_types.insert(ops[0]);
                    }
                }
                OP_TYPE_VECTOR => {
                    if ops.len() == 3 {
                        vec_types.insert(ops[0], (ops[1], ops[2]));
                    }
                }
                OP_TYPE_STRUCT => {
                    if !ops.is_empty() {
                        struct_members.insert(ops[0], ops[1..].to_vec());
                    }
                }
                OP_TYPE_POINTER => {
                    if ops.len() == 3 {
                        ptr_types.insert(ops[0], (ops[1], ops[2]));
                        if ops[1] == STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER {
                            psb_ptr_types.insert(ops[0]);
                        }
                    }
                }
                OP_TYPE_FORWARD_POINTER => {
                    if ops.len() == 2 && ops[1] == STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER {
                        psb_ptr_types.insert(ops[0]);
                    }
                }
                OP_UNDEF => {
                    if ops.len() == 2 {
                        undef_ids.insert(ops[1]);
                    }
                }
                OP_CONSTANT => {
                    if ops.len() >= 2 {
                        const_ids.insert(ops[1]);
                    }
                    if ops.len() >= 3 && ops[2..].iter().all(|&w| w == 0) {
                        const_zero_ids.insert(ops[1]);
                    }
                    if ops.len() == 3 {
                        const_u32_words.insert(ops[1], (ops[0], ops[2]));
                    }
                }
                OP_CONSTANT_NULL => {
                    if ops.len() == 2 {
                        const_ids.insert(ops[1]);
                        const_zero_ids.insert(ops[1]);
                        if int32_types.contains_key(&ops[0]) {
                            const_u32_words.insert(ops[1], (ops[0], 0));
                        }
                    }
                }
                OP_CONSTANT_COMPOSITE => {
                    if ops.len() >= 2 {
                        const_ids.insert(ops[1]);
                    }
                    if ops.len() >= 3 && ops[2..].iter().all(|id| const_zero_ids.contains(id)) {
                        const_zero_ids.insert(ops[1]);
                    }
                }
                OP_CONSTANT_TRUE
                | OP_CONSTANT_FALSE
                | OP_SPEC_CONSTANT_TRUE
                | OP_SPEC_CONSTANT_FALSE
                | OP_SPEC_CONSTANT
                | OP_SPEC_CONSTANT_COMPOSITE
                | OP_SPEC_CONSTANT_OP => {
                    if ops.len() >= 2 {
                        const_ids.insert(ops[1]);
                    }
                }
                OP_VARIABLE => {
                    if ops.len() >= 3
                        && ops[2] == STORAGE_CLASS_PUSH_CONSTANT
                        && let Some(&(sc, pointee)) = ptr_types.get(&ops[0])
                        && sc == STORAGE_CLASS_PUSH_CONSTANT
                    {
                        pc_vars.insert(ops[1], pointee);
                    }
                }
                _ => {}
            }
        }
        at = end;
    }

    if cur_func.is_some() {
        return None;
    }

    Some(ParsedSpirvModule {
        main_entries,
        local_sizes,
        local_size_ids,
        int32_types,
        float32_types,
        vec_types,
        struct_members,
        ptr_types,
        psb_ptr_types,
        pc_vars,
        const_u32_words,
        const_ids,
        const_zero_ids,
        undef_ids,
        funcs,
    })
}

/// Scan compiled compute SPIR-V `words` for the `"main"` `GLCompute` entry point's
/// workgroup size (`OpExecutionMode LocalSize` or constant-resolved
/// `OpExecutionModeId LocalSizeId`) and whether it performs unrooted
/// `PhysicalStorageBuffer` (`5349`) BDA pointer conversions.
///
/// Forwards to [`parse_compute_spirv_meta_with_roots`] with `root_params = None` (treating every
/// `PushConstant` `uvec4` member as `BufferRooted` and every `uvec2` member as `TableRooted`).
/// Fails closed to [`ComputeSpirvMeta::default`] (`workgroup_size = [1, 1, 1]`,
/// `uses_unrooted_bda = false`) on malformed or truncated SPIR-V.
#[must_use]
pub fn parse_compute_spirv_meta(words: &[u32]) -> ComputeSpirvMeta {
    parse_compute_spirv_meta_with_roots(words, None)
}

/// Scan compiled compute SPIR-V `words` with optional root-signature parameter metadata so
/// `RootParamMeta::ResourceHeap` and `RootParamMeta::SamplerHeap` `uvec4` `PushConstant` members
/// are classified as `TableRooted` while root descriptors (`Cbv`/`Srv`/`Uav`) stay `BufferRooted`.
///
/// Fails closed to [`ComputeSpirvMeta::default`] on malformed or truncated SPIR-V.
#[must_use]
pub fn parse_compute_spirv_meta_with_roots(
    words: &[u32],
    root_params: Option<&[RootParamMeta]>,
) -> ComputeSpirvMeta {
    const EXEC_MODEL_GL_COMPUTE: u32 = 5;

    let Some(parsed) = parse_spirv_module_for_meta(words) else {
        return ComputeSpirvMeta::default();
    };

    let main_entry_id = parsed
        .main_entries
        .iter()
        .find_map(|&(model, id)| (model == EXEC_MODEL_GL_COMPUTE).then_some(id));

    let workgroup_size = if let Some(entry_id) = main_entry_id {
        if let Some(&(_, dims)) = parsed.local_sizes.iter().find(|&&(id, _)| id == entry_id) {
            sanitize_workgroup_size(dims)
        } else if let Some(&(_, id_dims)) = parsed
            .local_size_ids
            .iter()
            .find(|&&(id, _)| id == entry_id)
        {
            resolve_local_size_id(id_dims, &parsed.int32_types, &parsed.const_u32_words)
                .map(sanitize_workgroup_size)
                .unwrap_or([1, 1, 1])
        } else {
            [1, 1, 1]
        }
    } else {
        [1, 1, 1]
    };

    let psb_flags = main_entry_id.map_or_else(SpirvPsbFlags::default, |entry_id| {
        analyze_psb_in_entries(
            words,
            &[entry_id],
            &parsed.funcs,
            &parsed.int32_types,
            &parsed.float32_types,
            &parsed.vec_types,
            &parsed.struct_members,
            &parsed.ptr_types,
            &parsed.psb_ptr_types,
            &parsed.pc_vars,
            &parsed.const_u32_words,
            &parsed.const_ids,
            &parsed.const_zero_ids,
            &parsed.undef_ids,
            root_params,
        )
    });

    ComputeSpirvMeta {
        workgroup_size,
        uses_unrooted_bda: psb_flags.uses_unrooted_bda,
        uses_unbounded_psb_bitcast: psb_flags.uses_unbounded_psb_bitcast,
    }
}

/// Union of the BDA/PSB guard flags over every stage module of a graphics-family pipeline
/// (vertex/mesh plus fragment), scanned with the pipeline's base root-signature layout.
///
/// Lives in `pipeline.rs` (outside `TRANSLATOR_FILES`). Deferred mesh PSOs (#783) compute it
/// inside their single-flight translation, before the first bind completes.
#[must_use]
pub(crate) fn parse_graphics_spirv_meta_with_roots(
    stage_words: &[&[u32]],
    root_params: Option<&[RootParamMeta]>,
) -> GraphicsSpirvMeta {
    let mut meta = GraphicsSpirvMeta::default();
    for words in stage_words {
        let flags = parse_spirv_psb_flags(words, root_params);
        meta.uses_unrooted_bda |= flags.uses_unrooted_bda;
        meta.uses_unbounded_psb_bitcast |= flags.uses_unbounded_psb_bitcast;
    }
    meta
}

fn parse_spirv_psb_flags(words: &[u32], root_params: Option<&[RootParamMeta]>) -> SpirvPsbFlags {
    const EXEC_MODEL_VERTEX: u32 = 0;
    const EXEC_MODEL_FRAGMENT: u32 = 4;
    const EXEC_MODEL_GL_COMPUTE: u32 = 5;
    const EXEC_MODEL_MESH_EXT: u32 = 5365;

    let Some(parsed) = parse_spirv_module_for_meta(words) else {
        return SpirvPsbFlags::default();
    };

    let entry_ids: Vec<u32> = parsed
        .main_entries
        .iter()
        .filter_map(|&(model, id)| {
            matches!(
                model,
                EXEC_MODEL_VERTEX
                    | EXEC_MODEL_FRAGMENT
                    | EXEC_MODEL_GL_COMPUTE
                    | EXEC_MODEL_MESH_EXT
            )
            .then_some(id)
        })
        .collect();

    analyze_psb_in_entries(
        words,
        &entry_ids,
        &parsed.funcs,
        &parsed.int32_types,
        &parsed.float32_types,
        &parsed.vec_types,
        &parsed.struct_members,
        &parsed.ptr_types,
        &parsed.psb_ptr_types,
        &parsed.pc_vars,
        &parsed.const_u32_words,
        &parsed.const_ids,
        &parsed.const_zero_ids,
        &parsed.undef_ids,
        root_params,
    )
}

/// Scan compiled SPIR-V `words` across `Vertex` (`0`), `Fragment` (`4`), and `GLCompute` (`5`)
/// `"main"` entry points to determine whether any entry converts an unrooted address to a
/// `PhysicalStorageBuffer` (`5349`) pointer.
///
/// Uses 2-tier host-rooted provenance with optional `root_params` so 1-hop loads from `uvec2`
/// descriptor tables and `ResourceHeap`/`SamplerHeap` `uvec4` roots are classified as
/// `BufferRooted`, while 2-hop buffer pointer chases, root constants, and constants remain
/// `Unrooted`. Fails closed to `false` on malformed or truncated SPIR-V.
#[must_use]
pub fn parse_spirv_unrooted_bda(words: &[u32], root_params: Option<&[RootParamMeta]>) -> bool {
    parse_spirv_psb_flags(words, root_params).uses_unrooted_bda
}

/// Scan compiled SPIR-V `words` across `Vertex` (`0`), `Fragment` (`4`), and `GLCompute` (`5`)
/// `"main"` entry points to determine whether any reachable function executes `OpBitcast`
/// converting a non-`PhysicalStorageBuffer` value directly to a `PhysicalStorageBuffer` (`5349`)
/// pointer type.
///
/// Fails closed to `false` on malformed or truncated SPIR-V.
#[must_use]
pub fn parse_spirv_unbounded_psb_bitcast(words: &[u32]) -> bool {
    parse_spirv_psb_flags(words, None).uses_unbounded_psb_bitcast
}
