# Provenance of undocumented layouts

Nyxia reads data containers that have no public description. [AGENTS.md](../AGENTS.md) allows their layout to be worked out from files the contributor owns. This page records where each one comes from. It covers layouts only (offsets, sizes, and the meaning of fields). No code comes from other projects, and nothing from the files is in this repository.

Each entry says what was observed, how it was checked, and what is inference. A field whose meaning is only inferred must be refused, not guessed, when a file does not fit it.

## Console shader container (`NOBC` / `XBCH` / `FSSM`)

- **Read by:** `crates/nyxia-d3d12/src/nobc_fssm/`.
- **Source:** the behavior of titles that the project owner ran, apart from the public parts below: the runtime logged header words of the shaders that a title handed over, and the fields were worked out from them. The first offsets came in with #256 without a note on their source; this entry was added later from the owner's account.
- **Public parts:** the outer `DXBC` container follows the public DirectX container description. Register fields such as `COMPUTE_PGM_RSRC2` follow the public Linux and LLVM sources named in [learnings/shaders.md](learnings/shaders.md).
- **Checked by:** made-up containers in the unit tests. An unknown container version is refused.
- **Still open:** this entry does not yet say field by field what was observed and what is inference. These fallbacks are older than the rule above and guess where they should refuse, and there may be more: a compute shader without a preamble, or with one that is all zero, gets a thread group of 1 in Y and Z; one that uses group shared memory while the header gives its size as 0 gets 32 KiB; a binding table that does not fit is read in an older form; and a binding without a usable parameter hint takes the only heap parameter that matches.

### Fragment MRT export patch table (`FSSM` v0x101)

- **Read by:** `crates/nyxia-d3d12/src/nobc_fssm/mrt_export_patch.rs`.
- **Observed layout:** fragment shaders with `code_off >= 0xEF8` and a `0x28`-byte `0xD580`-tagged code preamble starting with four zero dwords carry a patch length of `6` dwords (`24` bytes) at header offset `+0x25C` and up to 8 entries starting at `+0x260` (stride `0x194` = `4 + 10 * 40` bytes, terminated by `0xFFFF_FFFF`). Each entry begins with a `u32` dword offset measured from `code_off + 0x10` followed by 10 padded 40-byte export variants (`6` active dwords each). Variant 4 matches the baked compressed `FP16_ABGR` export sequence in the ISA body, and Variant 9 holds `s_nop 0` padding plus a single uncompressed `exp mrt0..7` (`compr == 0`) sequence (`32_ABGR`).
- **Inference & fail-safe:** matching variants `0..=3` and `5..=8` are not parsed or guessed. Every entry is checked atomically before mutating `unpacked.isa` (exact `0x28`-byte preamble verification, checked `(dw_off + 4) * 4 - 0x28` translation, bit-for-bit Variant 4 match, Variant 9 restricted to `s_nop 0` and one uncompressed `exp mrt0..7`, and no overlapping ranges); any file that does not match leaves `unpacked.isa` untouched.
- **Checked by:** synthetic `FSSM` v0x101 containers and negative/fail-safe unit tests in `mrt_export_patch.rs`.
