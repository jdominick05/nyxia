//! Memory ledger sampler (`#1155`). Opt-in with `NYXIA_MEM_LEDGER=1`; it only measures.

mod fields;
mod sampler;

#[cfg(test)]
mod tests;

pub(crate) use self::sampler::{MemLedger, snapshot_once};
