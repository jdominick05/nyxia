#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RootTier {
    Buffer,
    Table,
}

const MAX_DNF_CLAUSES: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct ParamClause {
    /// Bit `i`: caller argument `i` must be `>= Buffer` (`Buffer` or `Table`).
    /// Invariant: `table_all` is always a subset of `buf_all`.
    buf_all: u32,
    /// Bit `i`: caller argument `i` must be `Table`.
    table_all: u32,
}

impl ParamClause {
    pub(in super::super) const TRUE: Self = Self {
        buf_all: 0,
        table_all: 0,
    };

    #[inline]
    pub(in super::super) const fn new(buf_all: u32, table_all: u32) -> Self {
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
    pub(in super::super) const fn subsumes(self, other: Self) -> bool {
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
/// rooted set) and latches `overflow = true` so the VA rewriter fails closed
/// instead of mistaking a dropped rooted disjunct for an unrooted guest VA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct ClauseSet {
    len: u8,
    overflow: bool,
    clauses: [ParamClause; MAX_DNF_CLAUSES],
}

impl ClauseSet {
    pub(in super::super) const EMPTY: Self = Self {
        len: 0,
        overflow: false,
        clauses: [ParamClause::TRUE; MAX_DNF_CLAUSES],
    };

    pub(in super::super) const TRUE: Self = Self {
        len: 1,
        overflow: false,
        clauses: [ParamClause::TRUE; MAX_DNF_CLAUSES],
    };

    #[inline]
    const fn single(clause: ParamClause) -> Self {
        Self {
            len: 1,
            overflow: false,
            clauses: [
                clause,
                ParamClause::TRUE,
                ParamClause::TRUE,
                ParamClause::TRUE,
            ],
        }
    }

    #[inline]
    pub(in super::super) const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(in super::super) const fn is_true(self) -> bool {
        self.len == 1 && self.clauses[0].is_true()
    }

    /// Whether any clause was truncated past [`MAX_DNF_CLAUSES`] without being
    /// subsequently subsumed by [`ParamClause::TRUE`].
    #[inline]
    pub(in super::super) const fn has_overflow(self) -> bool {
        self.overflow
    }

    #[inline]
    pub(in super::super) fn as_slice(&self) -> &[ParamClause] {
        &self.clauses[..self.len as usize]
    }

    pub(in super::super) fn insert(&mut self, clause: ParamClause) {
        if clause.is_true() {
            // `TRUE || anything == TRUE`: subsumes every retained and truncated clause.
            self.clauses = [ParamClause::TRUE; MAX_DNF_CLAUSES];
            self.len = 1;
            self.overflow = false;
            return;
        }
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
        // 4. Overflow past MAX_DNF_CLAUSES drops heaviest clause(s) (fail-closed)
        //    and latches `overflow = true`.
        if pos >= MAX_DNF_CLAUSES {
            self.overflow = true;
            let mut k = write;
            while k < MAX_DNF_CLAUSES {
                self.clauses[k] = ParamClause::TRUE;
                k += 1;
            }
            self.len = write as u8;
            return;
        }
        if write + 1 > MAX_DNF_CLAUSES {
            self.overflow = true;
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
        if !out.is_true() {
            out.overflow |= other.overflow;
        }
        out
    }

    fn intersect(self, other: Self) -> Self {
        if (self.is_empty() && !self.overflow) || (other.is_empty() && !other.overflow) {
            return Self::EMPTY;
        }
        let mut out = Self::EMPTY;
        for &a in self.as_slice() {
            for &b in other.as_slice() {
                out.insert(a.conjoin(b));
            }
        }
        if !out.is_true() {
            out.overflow |= self.overflow || other.overflow;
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
                if !next.top && next.cond.is_empty() && !next.cond.overflow {
                    break;
                }
            }
            let c_eval = c_eval.unwrap_or(CondEval::TRUE);
            out = out.union(c_eval);
            if out.top || out.cond.is_true() {
                return out;
            }
        }
        if !out.top && !out.cond.is_true() && self.overflow {
            out.cond.overflow = true;
        }
        out
    }

    pub(in super::super) fn instantiate(self, arg_origins: &[AddrOrigin]) -> Self {
        self.eval_with_origins(arg_origins).cond
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct AddrOrigin {
    /// Optimistic lattice top used during fixed-point iteration over loops/Phis.
    pub(super) top: bool,
    /// DNF condition under which this value is guaranteed `>= Table`.
    table_cond: ClauseSet,
    /// DNF condition under which this value is guaranteed `>= Buffer`.
    pub(super) buf_cond: ClauseSet,
}

impl AddrOrigin {
    pub(in super::super) const UNROOTED: Self = Self {
        top: false,
        table_cond: ClauseSet::EMPTY,
        buf_cond: ClauseSet::EMPTY,
    };
    pub(in super::super) const BUFFER_ROOTED: Self = Self {
        top: false,
        table_cond: ClauseSet::EMPTY,
        buf_cond: ClauseSet::TRUE,
    };
    pub(in super::super) const TABLE_ROOTED: Self = Self {
        top: false,
        table_cond: ClauseSet::TRUE,
        buf_cond: ClauseSet::TRUE,
    };
    pub(in super::super) const TOP: Self = Self {
        top: true,
        table_cond: ClauseSet::TRUE,
        buf_cond: ClauseSet::TRUE,
    };

    #[inline]
    pub(super) const fn from_tier(tier: RootTier) -> Self {
        match tier {
            RootTier::Buffer => Self::BUFFER_ROOTED,
            RootTier::Table => Self::TABLE_ROOTED,
        }
    }

    #[inline]
    pub(super) const fn is_concretely_rooted(self) -> bool {
        self.top || self.buf_cond.is_true() || self.table_cond.is_true()
    }

    #[inline]
    pub(in super::super) const fn param(idx: usize) -> Self {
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
    pub(in super::super) fn union(self, other: Self) -> Self {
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
    pub(in super::super) fn intersect(self, other: Self) -> Self {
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
    pub(in super::super) const fn demote_load(self) -> Self {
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
    pub(in super::super) fn instantiate(self, arg_origins: &[Self]) -> Self {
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
