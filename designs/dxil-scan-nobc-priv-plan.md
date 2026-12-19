# Stripped `NOBC`+`PRIV` DXIL Classification Plan (Issue #227)

## Scope & Ownership

This document specifies the design for classifying stripped DXIL shader containers whose bitcode slice equals `*b"NOBC"` (`0x43424F4E`) in the offline DXIL compatibility scanner (`dxil_scan` + `dxil_scan_cli`), while recording whether the parent DXBC container carries a `PRIV` chunk (`has_priv`).

Stripped containers are reported as a distinct compile outcome (`SkippedStrippedNobc` / `stripped_nobc`) with a subset `stripped_nobc_with_priv` counter and a dedicated shader-model inventory — **not** as `malformed_bitcode`, **not** as `"invalid LLVM bitcode magic"` emit errors, and **not** distorting LLVM-DXIL compile coverage or `top_blockers`.

### Exclusive files (Author touches only these)

- `designs/dxil-scan-nobc-priv-plan.md` (this plan)
- `crates/nyxia-d3d12/src/dxbc.rs` (additive `pub has_priv: bool` on `DxbcContainer`)
- `crates/nyxia-d3d12/src/dxil_scan.rs` (`NOBC` detection, `SkippedStrippedNobc` outcome, `stripped_nobc*` counters, `stripped_nobc_shader_models`)
- `crates/nyxia-d3d12/tests/dxil_scan_tests.rs` (clean-room synthetic tests)
- `crates/nyxia-app/src/dxil_scan_cli.rs` (backward-compatible schema v1 JSON fields, updated text summary, CLI unit tests)

### Non-goals & untouched files

- Zero edits to `crates/nyxia-d3d12/src/dxil.rs`, `device.rs`, `types.rs`, or `nyxia-hle/*` (owned by parallel tracks).
- Zero edits to `Cargo.toml` (`nyxia-d3d12` remains `serde`-free).
- No changes to strict runtime fail-closed parsing (`parse_dxil_program_header`, `parse_dxil_bitcode`, `compile_dxil_to_spirv*`).
- No `PRIV` chunk payload inspection, retention, hashing (beyond the existing full-container BLAKE3 dedup digest), or byte-length reporting.
- Strict privacy wall: zero title names, host paths, raw bytecode sizes, raw addresses, or external repo references in code, tests, logs, or JSON reports.

---

## 1. Parent Container `PRIV` Presence Flag (`crates/nyxia-d3d12/src/dxbc.rs`)

Exposing a boolean flag on `DxbcContainer` avoids re-parsing the DXBC chunk table in `dxil_scan.rs`, mirrors the existing `has_dxil: bool` field, and never exposes `PRIV` payload bytes or sizes.

A workspace-wide scan confirmed `parse_dxbc_container` in `crates/nyxia-d3d12/src/dxbc.rs` is the sole `DxbcContainer { ... }` construction site in `crates/`.

Minimal additive changes in `crates/nyxia-d3d12/src/dxbc.rs`:

1. Add field to `DxbcContainer<'a>`:
   ```rust
   /// Whether a `PRIV` chunk (opaque private payload) is present.
   pub has_priv: bool,
   ```
2. Initialize `has_priv: false` inside `parse_dxbc_container`.
3. Add match arm in the chunk fourcc loop:
   ```rust
   b"PRIV" => container.has_priv = true,
   ```

The existing chunk loop already validates the 8-byte chunk header and payload bounds (`payload_end <= bytes.len()`), so no extra bounds logic is needed.

---

## 2. Scanner Classification & Accounting (`crates/nyxia-d3d12/src/dxil_scan.rs`)

### 2.1 Public Constant

```rust
/// Sentinel 4-byte bitcode payload (`b"NOBC"`, little-endian `0x43424F4E`)
/// present in stripped DXIL containers instead of LLVM `BC\xC0\xDE`.
pub const DXIL_NOBC_MAGIC: [u8; 4] = *b"NOBC";
```

Detection uses **exact 4-byte equality**: `bitcode == DXIL_NOBC_MAGIC`.

- `parse_dxil_program_header_raw(dxil_bytes)` slices `&dxil_bytes[bc_start..bc_end]` using `bitcode_size`, so any 4-byte alignment padding after the chunk payload is already excluded.
- Payloads that are longer (e.g., `b"NOBC\x00"`), shorter (e.g., `b"NO"`), or carry different magic (e.g., `b"NOPE"`) remain genuine `malformed_bitcode` errors.
- Truncated or invalid DXIL program headers (where `parse_dxil_program_header_raw` fails) remain `malformed_bitcode`.

### 2.2 Outcome & Summary Types

Add `SkippedStrippedNobc` to `CompileOutcomeKind`:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompileOutcomeKind {
    CompiledOk,
    CompiledFailed,
    MalformedBitcode,
    SkippedUnsupportedHeader,
    SkippedRootSigBlocked,
    SkippedStrippedNobc,
    SkippedNonDxil,
}
```

Add two fields to `CompileOutcomeCounts` (updating `bump_outcome` to map `SkippedStrippedNobc => counts.stripped_nobc += 1`):

```rust
/// Skipped compile because DXIL bitcode payload is stripped (`b"NOBC"`).
pub stripped_nobc: u64,
/// Subset of `stripped_nobc` whose parent DXBC container also contains a `PRIV` chunk.
pub stripped_nobc_with_priv: u64,
```

Invariants:
- Mutually exclusive outcome sum:
  `compiled_ok + compiled_failed + malformed_bitcode + skipped_unsupported_header + skipped_root_sig_blocked + stripped_nobc + skipped_non_dxil == containers_total` (and symmetrically for `compile_outcomes_unique` vs `containers_unique`).
- Subset invariant:
  `stripped_nobc_with_priv <= stripped_nobc`.
- `container_kinds.dxil` continues to count **all** unique containers that contain a `DXIL` chunk (including stripped `NOBC`), preserving `dxil + dxbc_sm45 + no_shader_chunk == containers_unique`.
- Non-stripped LLVM-DXIL candidate count is derived directly:
  `llvm_dxil = container_kinds.dxil.saturating_sub(compile_outcomes_unique.stripped_nobc)`.

Add a dedicated shader-model inventory field to `DxilScanSummary` (and corresponding `BTreeMap<(String, u8, u8), (bool, CountPair)>` on `DxilScanner`):

```rust
/// Sorted shader model inventory for stripped `NOBC` DXIL containers.
pub stripped_nobc_shader_models: Vec<ShaderModelCount>,
```

Rationale for separating `stripped_nobc_shader_models` from `shader_models`:
- `DxilScanner::finish` emits a `TopBlockerEntry` (`category: "shader_kind"`) for every unsupported entry in `self.shader_models`.
- Keeping stripped `NOBC` containers out of `self.shader_models` prevents unsupported shader kinds inside stripped containers (with no LLVM bitcode to translate) from inflating `shader_models` or `top_blockers`.
- Both maps are sorted deterministically by `(kind, major, minor)` via a shared helper or identical comparator.

### 2.3 `scan_container_with_validator` Flow

1. **Unique container path**, immediately after `parse_dxil_program_header_raw(dxil_bytes)` succeeds and computes `(kind_name, raw_hdr.major, raw_hdr.minor, kind_supported)`:
   ```rust
   if bitcode == DXIL_NOBC_MAGIC {
       let entry = self
           .stripped_nobc_shader_models
           .entry((kind_name, raw_hdr.major, raw_hdr.minor))
           .or_insert((kind_supported, CountPair::default()));
       entry.1.unique += 1;
       entry.1.total += 1;
       outcome = CompileOutcomeKind::SkippedStrippedNobc;
       self.finalize_unique_container(
           digest,
           shader_model,
           outcome,
           container.has_priv,
           blocker_set,
       );
       return;
   }
   ```
   - `blocker_set` is empty, so **zero** entries are added to `emit_errors`, `unsupported_llvm_records`, `unsupported_dxops`, or `top_blockers`.
   - `spirv_val` counters are untouched (no compilation attempted).
   - Non-stripped containers fall through to the existing `self.shader_models` update, `BlockerKey::ShaderKind` insertion, and `parse_dxil_bitcode_for_audit` path unchanged.

2. **`CachedScanResult` and `finalize_unique_container`**:
   - Add `has_priv: bool` to `CachedScanResult`.
   - Add `has_priv: bool` parameter to `finalize_unique_container` (passing `false` on the header-error and bitcode-error early returns, and `container.has_priv` on the `NOBC` and normal completion paths; incrementing `stripped_nobc_with_priv` only when `has_priv && outcome == CompileOutcomeKind::SkippedStrippedNobc`).
   - Update all 3 existing `finalize_unique_container` call sites plus the new `NOBC` return site.

3. **Duplicate container cache-hit path**:
   - After `bump_outcome(&mut self.compile_outcomes, cached.outcome);`:
     ```rust
     if cached.has_priv && cached.outcome == CompileOutcomeKind::SkippedStrippedNobc {
         self.compile_outcomes.stripped_nobc_with_priv += 1;
     }
     if let Some((kind, major, minor, supported)) = cached.shader_model {
         let target = if cached.outcome == CompileOutcomeKind::SkippedStrippedNobc {
             &mut self.stripped_nobc_shader_models
         } else {
             &mut self.shader_models
         };
         let entry = target
             .entry((kind, major, minor))
             .or_insert((supported, CountPair::default()));
         entry.1.total += 1;
     }
     ```
   - Ensures duplicate stripped `NOBC`(+`PRIV`) containers accurately increment `total` counters without double-counting `unique`.

---

## 3. Backward-Compatible JSON Schema v1 & Text Summary (`crates/nyxia-app/src/dxil_scan_cli.rs`)

### 3.1 JSON Schema v1 (Additive, `#[serde(default)]`)

Keep `DXIL_SCAN_SCHEMA_VERSION = 1`.

In `CompileOutcomesJson`:
```rust
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct CompileOutcomesJson {
    compiled_ok: u64,
    compiled_failed: u64,
    malformed_bitcode: u64,
    skipped_unsupported_header: u64,
    skipped_root_sig_blocked: u64,
    #[serde(default)]
    stripped_nobc: u64,
    #[serde(default)]
    stripped_nobc_with_priv: u64,
    skipped_non_dxil: u64,
}
```

In `DxilScanSummaryJson`:
```rust
#[serde(default)]
stripped_nobc_shader_models: Vec<ShaderModelJson>,
```

- Pre-existing schema v1 JSON reports without these fields deserialize cleanly with defaults `0`, `0`, and `vec![]`.
- Only integer counts and canonical shader kind/SM labels are serialized — strictly privacy-safe.

### 3.2 Concise Text Summary (`render_text_report`)

Update the `Kinds:` and `Compile (unique):` lines so LLVM-DXIL compile coverage (`ok / llvm_dxil`) and stripped `NOBC` (`with_priv`) counts are immediately visible:

```rust
let cu = &summary.compile_outcomes_unique;
let llvm_dxil = summary.container_kinds.dxil.saturating_sub(cu.stripped_nobc);
out.push_str(&format!(
    "Kinds: dxil={} (llvm_dxil={} stripped_nobc={} with_priv={}) dxbc_sm45={} no_shader_chunk={} (unique)\n",
    summary.container_kinds.dxil,
    llvm_dxil,
    cu.stripped_nobc,
    cu.stripped_nobc_with_priv,
    summary.container_kinds.dxbc_sm45,
    summary.container_kinds.no_shader_chunk
));
out.push_str(&format!(
    "Compile (unique): ok={}/{} failed={} malformed={} skipped_header={} skipped_rootsig={} stripped_nobc={} (with_priv={}) skipped_non_dxil={}\n",
    cu.compiled_ok,
    llvm_dxil,
    cu.compiled_failed,
    cu.malformed_bitcode,
    cu.skipped_unsupported_header,
    cu.skipped_root_sig_blocked,
    cu.stripped_nobc,
    cu.stripped_nobc_with_priv,
    cu.skipped_non_dxil
));
```

When `!summary.stripped_nobc_shader_models.is_empty()`, append one summary line directly beneath `Shader Models:`:

```text
Stripped NOBC Shader Models: CS 6.0 (1u/1t), GS 6.0* (1u/1t), PS 6.0 (1u/2t)
```

Factoring a small local helper `format_shader_models(&[ShaderModelCount]) -> String` keeps `Shader Models:` and `Stripped NOBC Shader Models:` formatting identical.

Existing CLI test assertions (`[nyxia-dxil-scan] schema=1` and `dx.op.derivCoarseX (83)`) remain unaffected.

---

## 4. Synthetic Test Plan

### 4.1 `crates/nyxia-d3d12/tests/dxil_scan_tests.rs`

Add test `stripped_nobc_with_and_without_priv_classified_separately_from_malformed` using purely synthetic containers:

1. **Container A**: PS 6.0 `DXIL` chunk with bitcode `b"NOBC"` + synthetic `PRIV` chunk (`b"synthetic-priv"`).
2. **Container B**: CS 6.0 `DXIL` chunk with bitcode `b"NOBC"` and **no** `PRIV` chunk.
3. **Container C**: duplicate of Container A (checks BLAKE3 dedup accounting for `stripped_nobc`, `stripped_nobc_with_priv`, and `stripped_nobc_shader_models`).
4. **Container D**: VS 6.0 `DXIL` chunk with bitcode `b"NOPE"` (genuine bad magic).
5. **Container E**: CS 6.0 `DXIL` chunk with bitcode `b"NOBC\x00"` (5 bytes — not exact 4-byte `NOBC`, must stay `malformed_bitcode`).
6. **Container F**: GS 6.0 `DXIL` chunk with bitcode `b"NOBC"` + synthetic `PRIV` chunk (unsupported kind inside stripped container must not enter `shader_models` or `top_blockers`).
7. **Container G**: valid CS 6.0 LLVM-DXIL container.

Assertions:
- Direct `parse_dxbc_container` check: `has_priv == true` on A, `has_priv == false` on B.
- `containers_total == 7`, `containers_unique == 6`, `duplicates_skipped == 1`.
- `container_kinds.dxil == 6`, `dxbc_sm45 == 0`, `no_shader_chunk == 0`.
- `compile_outcomes_unique`: `compiled_ok == 1`, `stripped_nobc == 3`, `stripped_nobc_with_priv == 2`, `malformed_bitcode == 2`, all other outcomes `0`.
- `compile_outcomes` (total): `compiled_ok == 1`, `stripped_nobc == 4`, `stripped_nobc_with_priv == 3`, `malformed_bitcode == 2`.
- `emit_errors`: single entry `"invalid LLVM bitcode magic"` with `unique == 2, total == 2`.
- `shader_models`: contains only `CS 6.0` (`2u/2t` — malformed Container E + valid Container G) and `VS 6.0` (`1u/1t`); excludes stripped `PS 6.0` and `GS 6.0`.
- `stripped_nobc_shader_models`: `CS 6.0` (`1u/1t`, supported), `GS 6.0` (`1u/1t`, unsupported), `PS 6.0` (`1u/2t`, supported).
- `top_blockers`: excludes `shader_kind: GS 6.0` and contains only `emit_error: invalid LLVM bitcode magic` (`2u/2t`).
- Also verify a `DXIL` chunk with a truncated program header (< 24 bytes) still classifies as `malformed_bitcode`.

### 4.2 `crates/nyxia-app/src/dxil_scan_cli.rs`

Add test `stripped_nobc_json_and_text_report_and_legacy_v1_compat`:

- Scan a temp file containing: 1 valid CS 6.0 LLVM-DXIL, 1 PS 6.0 `NOBC`+`PRIV` (with synthetic marker payload), 1 CS 6.0 `NOBC` without `PRIV`, and 1 CS 6.0 `b"NOPE"` malformed magic.
- Assert `container_kinds.dxil == 4`, `compiled_ok == 1`, `stripped_nobc == 2`, `stripped_nobc_with_priv == 1`, `malformed_bitcode == 1`.
- Assert serialized JSON has `schema_version == 1`, `stripped_nobc == 2`, `stripped_nobc_with_priv == 1`, `stripped_nobc_shader_models.len() == 2`, and contains neither the synthetic `PRIV` payload marker nor the temp path/filename.
- Assert `render_text_report` contains `llvm_dxil=2`, `ok=1/2`, `stripped_nobc=2`, `with_priv=1`, and `Stripped NOBC Shader Models:`.
- Assert backward compatibility: deserialize a minimal legacy schema v1 JSON literal **omitting** `stripped_nobc`, `stripped_nobc_with_priv`, and `stripped_nobc_shader_models` into `DxilScanSummaryJson` and verify they default to `0`, `0`, and `vec![]`.

---

## 5. Verification Commands (for Author)

Run in the repository root after implementation:

```powershell
cargo test -p nyxia-d3d12 --test dxil_scan_tests
cargo test -p nyxia-app dxil_scan_cli
```
