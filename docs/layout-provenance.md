# Provenance of undocumented layouts

Nyxia reads data containers that have no public description. [AGENTS.md](../AGENTS.md) allows their layout to be worked out from files the contributor owns. This page records where each one comes from. It covers layouts only (offsets, sizes, and the meaning of fields). No code comes from other projects, and nothing from the files is in this repository.

Each entry says what was observed, how it was checked, and what is inference. A field whose meaning is only inferred must be refused, not guessed, when a file does not fit it.

## Console shader container (`NOBC` / `XBCH` / `FSSM`)

- **Read by:** `crates/nyxia-d3d12/src/nobc_fssm/`.
- **Source:** the behavior of titles that the project owner ran, apart from the public parts below: the runtime logged header words of the shaders that a title handed over, and the fields were worked out from them. The first offsets came in with #256 without a note on their source; this entry was added later from the owner's account.
- **Public parts:** the outer `DXBC` container follows the public DirectX container description. Register fields such as `COMPUTE_PGM_RSRC2` follow the public Linux and LLVM sources named in [learnings/shaders.md](learnings/shaders.md).
- **Checked by:** made-up containers in the unit tests. An unknown container version is refused.
- **Still open:** this entry does not yet say field by field what was observed and what is inference. These fallbacks are older than the rule above and guess where they should refuse, and there may be more: a compute shader without a preamble, or with one that is all zero, gets a thread group of 1 in Y and Z; one that uses group shared memory while the header gives its size as 0 gets 32 KiB; a binding table that does not fit is read in an older form; and a binding without a usable parameter hint takes the only heap parameter that matches.
