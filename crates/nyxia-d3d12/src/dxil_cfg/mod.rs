//! Clean-room DXIL structured control-flow normalization for Issue #225.
//!
//! Lowers LLVM 3.7 `switch` terminators (`LlvmInst::Switch`) and normalizes
//! multi-exit and multi-level-break natural loops into strictly `Br` / `BrCond`
//! / `Ret` / `Unreachable` CFGs suitable for [`crate::dxil::DxilCfg::analyze`].

mod graph;
mod ir_helpers;
mod irreducible;
mod loops;
mod selection;
mod switch;
mod switch_fallthrough;

use std::collections::HashMap;

use crate::dxil::{LlvmFunction, LlvmType};
use crate::shader::ShaderBridgeError;

use irreducible::normalize_irreducible_cfgs;
use loops::normalize_multi_exit_loops;
use selection::normalize_overlapping_selections;
use switch::lower_switches;

/// Maximum number of explicit `case` entries accepted in a single DXIL `switch`.
pub(crate) const MAX_SWITCH_CASES: usize = 256;

/// Maximum number of distinct exit targets accepted for a single natural loop.
pub(crate) const MAX_LOOP_EXITS: usize = 64;

/// Maximum instruction count of a non-dominated terminating exit leaf block
/// eligible for bounded cloning during multi-exit loop normalization.
pub(crate) const MAX_CLONED_EXIT_INSTS: usize = 8;

/// Maximum fixed-point iterations allowed in overlapping acyclic selection normalization.
pub(crate) const MAX_SEL_NORM_ITERS: usize = 256;

/// Maximum basic block count allowed during overlapping acyclic selection normalization.
pub(crate) const MAX_SEL_NORM_BLOCKS: usize = 4096;

/// Maximum fixed-point iterations allowed in irreducible-CFG normalization.
pub(crate) const MAX_IRRED_ITERS: usize = 32;

/// Maximum distinct entry blocks allowed in a single irreducible SCC dispatch loop.
pub(crate) const MAX_IRRED_ENTRIES: usize = 16;

/// Maximum basic block count allowed during irreducible-CFG normalization.
pub(crate) const MAX_IRRED_BLOCKS: usize = 4096;

/// LLVM integer comparison predicate (`ICMP_EQ`).
const ICMP_EQ: u64 = 32;

/// Extra loop membership produced by [`normalize_cfg`] for exit trampolines
/// that do not reach their enclosing loop's latches on backwards traversal.
///
/// Key: loop header block index. Value: list of trampoline block indices that
/// belong to that loop's construct for exit/merge accounting and act as exiting
/// (non-staying) arms in `DxilCfg`.
#[derive(Clone, Debug, Default)]
pub(crate) struct NormalizedCfgMeta {
    pub(crate) extra_loop_body: HashMap<usize, Vec<usize>>,
}

/// Normalize `func` in place: lower all `LlvmInst::Switch` terminators,
/// rewrite irreducible multi-entry SCCs into controlled single-entry dispatch loops,
/// rewrite multi-exit / multi-level-break loops into single-level, single-exit
/// loops, and normalize overlapping acyclic selection diamonds into strictly
/// nested structured selections.
pub(crate) fn normalize_cfg(
    types: &mut Vec<LlvmType>,
    func: &mut LlvmFunction,
) -> Result<NormalizedCfgMeta, ShaderBridgeError> {
    if func.blocks.is_empty() {
        return Ok(NormalizedCfgMeta::default());
    }
    lower_switches(types, func)?;
    normalize_irreducible_cfgs(types, func)?;
    let mut meta = normalize_multi_exit_loops(types, func)?;
    normalize_overlapping_selections(types, func, &mut meta)?;
    Ok(meta)
}
