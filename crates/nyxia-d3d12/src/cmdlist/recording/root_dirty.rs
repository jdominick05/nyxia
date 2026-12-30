//! Per-parameter dirty tracking for [`super::PhaseRootState`].
//!
//! Parameters `0..64` are tracked individually in a 64-bit bitmask. Any change to a parameter at
//! index `>= 64`, or any state transition that invalidates host bindings (root-signature change,
//! pipeline/layout/variant change, new host segment, or shadow-arena generation advance), sets
//! `all = true` so the next flush replays every live binding in the phase.

/// Set of dirty root parameters awaiting flush to the host command list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::cmdlist) struct RootDirtySet {
    mask: u64,
    all: bool,
}

impl RootDirtySet {
    /// Return a dirty set representing every live root parameter in the phase.
    #[inline]
    pub(in crate::cmdlist) const fn all() -> Self {
        Self { mask: 0, all: true }
    }

    /// Mark a single root parameter index as dirty (`>= 64` promotes to `all`).
    #[inline]
    pub(in crate::cmdlist) fn mark_param(&mut self, param: u32) {
        if param < 64 {
            self.mask |= 1u64 << param;
        } else {
            self.all = true;
        }
    }

    /// Mark every live root parameter in the phase as dirty.
    #[inline]
    pub(in crate::cmdlist) fn mark_all(&mut self) {
        self.all = true;
    }

    /// Clear all dirty state (called after a flush succeeds or when bindings are dropped).
    #[inline]
    pub(in crate::cmdlist) fn clear(&mut self) {
        self.mask = 0;
        self.all = false;
    }

    /// Whether any root parameter needs flushing.
    #[inline]
    pub(in crate::cmdlist) const fn is_dirty(self) -> bool {
        self.all || self.mask != 0
    }

    /// Whether a full replay of all live parameters is required.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(in crate::cmdlist) const fn is_all(self) -> bool {
        self.all
    }

    /// Whether `param` must be sent on the next flush.
    #[inline]
    pub(in crate::cmdlist) const fn contains(self, param: u32) -> bool {
        self.all || (param < 64 && (self.mask & (1u64 << param)) != 0)
    }
}
