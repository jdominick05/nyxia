# DXIL Function Calls Plan (issue #187)

## 1. Context, provenance, and privacy-safe observed contract

Base: `feat/187-dxil-function-calls` at `c55e6e7` (`main` after #186). This 0-CPU Planner read the
repository's AGENTS guidance, issue #187, the post-merge #185 probe comment, existing design plans,
`crates/nyxia-d3d12/src/{dxil,dxbc,shader}.rs`, `crates/nyxia-d3d12/tests/dxil_tests.rs`, the
checked-in synthetic DXIL fixture inventory, and public LLVM 3.7 bitcode documentation/record
enumerations (`BitcodeFormat` and `LLVMBitCodes.h`). No builds, tests, `cargo`/`rustc` invocations,
GPU probes, locks, commits, pushes, or edits outside this plan file were performed.

Clean-room/privacy provenance: all design anchors come from public LLVM 3.7 bitcode/DXIL format
specification, public hardware/OS graphics contracts, and this repository's own code/tests/docs.
No code, structs, text, identifiers, shaders, captures, or layouts were copied from external
emulators, private runtimes, or the look-only reference. The guest shader contents were not
inspected or used: only the privacy-safe failure category recorded in issue #187 is context. All
fixtures/tests are synthetic hand-built bitcode. No title names/identifiers, raw logs, addresses/
RVAs, module names, machine paths, or session IDs appear in this plan, code, tests, docs, commits,
or PR text. This plan uses repo-relative paths only.

### 1.1 Privacy-safe failure context (issue #187 / #185)

After #186 merged (`main` `c55e6e7`), the clean live scratch `--boot-probe --stage entry` run reaches
Xbox-origin `ID3D12Device` slot 62 `CreateComputePipelineStateX` with the observed call shape
(`extension_count=0`, null extensions, valid root signature and compute descriptor, output present)
and returns `E_FAIL` before reading `riid`; no host pipeline is created. The guest then throws a C++
exception and hits the residual `BREAKPOINT`. No host/external VEH fault or guest
`ACCESS_VIOLATION` occurs.

Privacy-safe diagnosis from the issue: the existing DXIL translator rejects the guest compute
shader with `unsupported DXIL shader: non-dx.op function call in DXIL`. The current parser
(`parse_dxil_bitcode`) decodes all LLVM function records into `global_funcs`, then retains only one
`entry_func` in `DxilModule`; the emitter translates only that function body and explicitly rejects
calls whose callee name does not start with `dx.op.` at `crates/nyxia-d3d12/src/dxil.rs:3891-3905`.
The guest compute shader is a DXBC container with a DXIL chunk; its bytes contents are not used
here or in tests.

This is a reusable DXIL translation gap, not a slot-62, origin, or title-specific issue.

### 1.2 Verified source baseline at `c55e6e7`

- **DXBC container routing:** `crates/nyxia-d3d12/src/dxbc.rs:150-237` parses `DXBC` chunks,
  including `DXIL`; `dxbc.rs:807-837` routes a container with `dxil_bytes` to
  `dxil::compile_dxil_to_spirv_with_container`, passing `expected_stage` and `root_sig`.
- **Shader cache:** `crates/nyxia-d3d12/src/shader.rs:725-759` keys `ShaderCache` by BLAKE3 of
  `(bytes, root_sig.encode() if DXBC)` plus stage key; `compile_shader_blob_with_root`
  (`shader.rs:771-809`) dispatches SPIR-V, `NYXS`, and `DXBC` paths. No cache-key, container, or
  pipeline changes are needed.
- **DXIL parse/emit boundary:** `dxil::parse_dxil_program_header` (`dxil.rs:353-417`) returns
  `(DxilProgramHeader, bitcode_slice)`; `compile_dxil_to_spirv_with_container` (`dxil.rs:1625-1639`)
  checks stage, calls `parse_dxil_bitcode(header, bitcode)`, then `emit_dxil_spirv(container,
  &module, root_sig)`.
- **Parser module/function model:** `DxilModule` (`dxil.rs:796-809`) stores `types`,
  `global_consts`, `global_vars`, `global_var_metas`, `func_names`, and only
  `entry_func: Option<LlvmFunction>`. `parse_dxil_bitcode` (`dxil.rs:820-1610`) accumulates
  `global_funcs: Vec<LlvmFunction>` during `MODULE_CODE_FUNCTION` records
  (`dxil.rs:1031-1048`), removes one function from that vec on each `FUNCTION_BLOCK_ID` entry
  (`dxil.rs:897-923`), and at the end keeps only the entry matched from `dx.entryPoints`
  metadata or the first non-proto function (`dxil.rs:1557-1597`), dropping every helper body.
  If no matching non-proto function is found at `FUNCTION_BLOCK_ID` entry, the current parser
  fabricates a dummy function with `ty_id: 0, val_id: 0` (`dxil.rs:911-922`).
- **Value numbering:** Module-level value IDs are assigned in record order through
  `global_val_types` (globals, functions, module constants). Each function clones
  `global_val_types`, appends parameter types from its `LlvmType::Function` (`dxil.rs:903-909`),
  and assigns `func_next_val` IDs for function-local constants/instructions; those types are
  discarded when parsing ends besides being implicit in operand decoding. `LlvmType::Function`
  (`dxil.rs:1090-1094`) currently ignores the LLVM 3.7 `vararg` field (`ops[0]`).
- **Parser record coverage:** `LlvmType`, `LlvmConst`, `LlvmInst`, and `LlvmFunction`
  (`dxil.rs:636-765`) cover scalar binops/casts/cmp/select/extractvalue, 2-index global GEP,
  loads/stores, calls, phis, branches, switch-as-unsupported, unreachable, and void `Ret`
  (`LlvmInst::Ret` has no payload; `FUNC_CODE_INST_RET` at `dxil.rs:1450-1454` drops any return
  operand). `FUNC_CODE_INST_CALL` (`dxil.rs:1357-1402`) parses callee/args and ret type but
  silently drops a short record (`ops.len() <= callee_pos`). Many known LLVM 3.7 function records
  (e.g. alloca, insert/extract element, vector ops, insertvalue, atomics, invoke) fall through
  the `_ => {}` arm (`dxil.rs:1465`), and module `MODULE_CODE_ALIAS`/`MODULE_CODE_PURGEVALS`
  are unhandled; ignored result-producing records can misalign relative value numbering.
- **Function name table:** `VALUE_SYMTAB_BLOCK_ID` entries are inserted into `func_names`
  unconditionally (`dxil.rs:1145-1152`), without distinguishing module-scope from function-scope
  symtabs. The emitter classifies calls only by looking up `func_names[callee]` and testing
  `starts_with("dx.op.")` (`dxil.rs:2127-2175`, `dxil.rs:3897-3906`).
- **Emitter architecture:** `emit_dxil_spirv` (`dxil.rs:1989-5792`) is one large single-function
  emitter over `SpvBuilder` (`dxbc.rs:703-795`: separate `caps/exts/ext_imports/entry_points/
  exec_modes/decorations/types_consts/body` buffers, `alloc`, `emit`, `emit_str`, `finish`).
  `emit_dxil_spirv` gathers `uses_*` flags by scanning `func.all_insts()` (`dxil.rs:2108-2175`),
  creates interface/builtin/image/push-constant variables and root-signature mappings
  (`dxil.rs:2177-2682`), creates a single `main` SPIR-V function with `ty_fn_void` only
  (`dxil.rs:2683-2718`), computes one `DxilCfg` for `func.blocks` (`dxil.rs:2715`), and emits
  blocks into per-block `bb_phis`/`bb_insts`/`bb_term` buffers, resolves phis
  (`dxil.rs:5675-5734`), then assembles one `OP_FUNCTION` header + RPO blocks + `OP_FUNCTION_END`
  + one `OP_ENTRY_POINT` named `main` (`dxil.rs:5753-5788`).
- **Emitter per-function state:** `vals: HashMap<usize, DxilVal>` and constant caches
  (`dxil.rs:2747-2862`), `gep_targets`, `global_spv_arrays`, `workgroup_vars`, subgroup builtin
  variables, and helper closures (`resolve_val`, `load_buffer_base_va`, `load_handle_base_va`,
  `load_handle_desc_slot`, `coerce_scalar`, `add_u64_offset`) are single-function locals.
  `DxilVal` (`dxil.rs:1662-1679`) can be `Scalar(id, SpirvScalarTy)`,
  `Aggregate(Vec<(id, ty)>)`, `Handle{class,register,stride,kind}` (compile-time metadata, no
  SPIR-V ID), or `HeapHandle{index_id,is_sampler,class,stride,kind}`. Pointer values used by
  GEP/load/store live in `gep_targets` side data rather than a `DxilVal` pointer variant.
  `llvm_ty_to_scalar` (`dxil.rs:2800-2809`) maps float/half/double to `F32`, i1 to `Bool`,
  other integers to `I32`, and other LLVM types to `Void`.
- **Existing behavior to preserve:** translation of single-function DXIL (including all checked-in
  DXC-shaped synthetic fixtures `tri_vs_6_0`, `tri_ps_6_0`, `fill_cs_6_0`,
  `branch_loop_cs_6_0`, `branch_ps_6_0`, `tex_sample_ps_6_0`, `tex_rw_cs_6_0`,
  `sm66_heap_cs_6_6`, `wave_tgsm_atomic_cs_6_0` and in-test synthetic modules), dx.op intrinsic
  lowering, root signature/push-constant/descriptor-table/PSB64 mapping, shader stage checks,
  execution modes (`OriginUpperLeft`, `LocalSize`), shader cache key, and DXBC/DXIL/`NYXS`/SPIR-V
  blob dispatch. No Gantry, app, HLE, device, trace, DXBC container, or Cargo dependency changes.

### 1.3 Scope and non-goals

In scope:

1. Retain every LLVM 3.7 function record/definition in `DxilModule` with names, function
   types/parameters/vararg flag, body blocks/instructions, dense value types, function-local
   constants, module-level globals/aliases/value names, and deterministic entry selection.
2. Soundly translate direct calls to functions defined in the same module, including calls from
   entry and helpers, nested calls, void/non-void returns, scalar/pointer/aggregate/opaque-handle
   parameters/returns where the existing translator can represent them, constant arguments,
   helper control flow/phis, multiple calls/loops, and helper use of dx.op intrinsics/resource
   handles/GEP/load/store.
3. Explicit, tested refusals for undefined/external/import-only callees, declarations without
   bodies, aliases, indirect calls, recursion/cycles, varargs, unsupported signatures/types, and
   unsupported instructions/control flow, without panics, invalid dereferences, or infinite loops.
4. Hand-built synthetic LLVM 3.7 multi-function bitcode tests on all targets; no external
   compiler invocation and no new fixture binaries required.

Explicitly out of scope:

- Full DXIL/LLVM IR completeness beyond the supported compute/vertex/fragment subset: switch,
  indirect branches, alloca, vectors/cross-lane operations, insert/extract element/value,
  atomics/fences/cmpXchg, invoke/resume/landingpad, varargs, exception handling, `sret`/`byval`
  ABI attributes, general pointer arithmetic beyond existing GEP/load/store patterns, and
  SPIR-V shader libraries/linking.
- Console shader extensions, slot-62 ABI/validation changes, Windows-origin behavior, Gantry
  capabilities, new dependencies, title-specific workarounds, or external tool invocation.
- Changing shader cache keys/containers or altering existing single-function accepted behavior.

## 2. Decision: IR-level inlining before SPIR-V emission

### 2.1 Chosen strategy

Implement a dedicated, bounded **LLVM-IR-level inliner** inside
`crates/nyxia-d3d12/src/dxil.rs` that runs after `parse_dxil_bitcode` and before
`emit_dxil_spirv` builds any SPIR-V. It classifies calls, validates the reachable call graph and
signatures, rejects refusals, and replaces every direct call to an in-module non-`dx.op` helper
with the helper's cloned blocks/instructions in the entry `LlvmFunction` (arguments substituted
for parameters, returns converted into branches to a continuation block, call results bound by
single-return substitution or a continuation `LlvmInst::Phi` for multiple returns). The existing
single-function emitter then translates the fully inlined entry function exactly as it translates
today, with helper `dx.op` calls now appearing in the entry function's scan and blocks.

The emitter does **not** receive new handling for non-`dx.op` calls except a defensive final
assertion: after inlining, every remaining `LlvmInst::Call` must target a `dx.op.*` declaration;
anything else returns `UnsupportedDxil`/`Malformed` rather than panicking.

### 2.2 Why not real SPIR-V functions + `OpFunctionCall`

Emitting real SPIR-V functions was evaluated and rejected for this slice:

- **`DxilVal` is not a single typed SPIR-V value.** `Aggregate` is a vector of component IDs
  (e.g. cbufferLoadLegacy/sample/bufferLoad results consumed by `extractvalue`), `Handle` is
  compile-time metadata `{class, register, stride, kind}` with no SPIR-V ID, `HeapHandle` carries
  an index ID plus metadata, and pointers currently live in the emitter's `gep_targets` side map
  keyed by value ID rather than as a `DxilVal`. An `OpFunctionParameter`/`OpFunctionCall`/
  `OpReturnValue` ABI would require synthesizing new SPIR-V struct/vector/pointer parameter and
  return types, an agreed lowering for compile-time handle metadata (including handle values
  passed to helpers), and a migration of side tables (`gep_targets`, constant maps, `vals`) across
  call boundaries. Each of those choices adds new SPIR-V ABI rules and validation surface beyond
  the call-translation problem.
- **Resource/root mapping is compile-time and module-scoped.** The emitter's
  `load_buffer_base_va`, `load_handle_base_va`, `load_handle_desc_slot`, PSB64 carry helpers,
  root-signature member indices, and intrinsic operand lists are closures over entry-time
  bindings, constants, and `SpvBuilder` state. Inlining lets helper instructions reuse these
  closures without serializing bindings through SPIR-V call arguments.
- **Existing CFG/phi emission is single-function and heavily tested.** `DxilCfg::analyze`
  computes RPO/idom/loop latches/selection merges for one block list, and the emitter assembles
  one `OP_FUNCTION` header, block buffers, synthetic continue blocks, and phi resolution before
  appending one entry point. Supporting N SPIR-V functions requires refactoring label/phi/merge
  bookkeeping and `SpvBuilder.body` assembly for every function while preserving all existing
  tests. Inlining reuses this machinery on the final function CFG, so helper blocks/phis/loops
  are handled by the same tested analysis (or explicitly refused if unstructured).
- **Return/aggregate ergonomics.** With inlining, a single-return helper can substitute its
  returned value ID with the call result ID; aggregate/handle/pointer return values pass through
  without inventing a SPIR-V function ABI. A multi-return helper only needs a scalar `OpPhi`
  at the continuation (non-scalar multi-return is explicitly refused).

Tradeoffs accepted: code-size growth from multiple call sites, and a bounded expansion cap
(Section 5.7) to guarantee termination/memory safety. Helper IR that is structured and within the
existing supported instruction subset translates identically to hand-written single-function
DXIL. Inlining is sound because direct calls to closed, non-recursive, non-vararg in-module
functions have standard LLVM call-by-value SSA semantics; cloning with fresh value/block IDs and
parameter-to-argument substitution preserves SSA and control flow.

### 2.3 SPIR-V function ordering/declarations under this strategy

No helper SPIR-V functions or SPIR-V forward declarations are emitted. The final module still has
one `OP_FUNCTION` using `ty_fn_void` (`OP_TYPE_FUNCTION void`), one `OP_FUNCTION_END`, and one
`OP_ENTRY_POINT` referencing `main_fn`, with the same execution modes and interface variables.
"Ordering" is therefore: (1) parse whole module, (2) validate/classify reachable call graph,
(3) inline all helper calls with deterministic worklist order, (4) run the existing resource/
builtin usage scan over the inlined entry function so helper `dx.op` uses set `uses_tid/gid/gtid/
srv_tex/uav_tex/sampler` and capabilities, (5) create types/constants/interface/root bindings,
(6) analyze final CFG and emit blocks in RPO, (7) resolve phis/assemble `main`. No SPIR-V function
IDs are allocated for helpers.

## 3. Module and function model (parser extensions)

### 3.1 Data structures

Extend the internal types in `crates/nyxia-d3d12/src/dxil.rs` (public `DxilModule` fields
`header`, `thread_group`, `resources` stay unchanged; no public API break required):

```rust
enum LlvmType {
    // existing variants...
    Function { ret: usize, params: Vec<usize>, vararg: bool }, // from TYPE_CODE_FUNCTION ops[0..]
}

enum LlvmConst { /* existing variants unchanged */ }

enum LlvmInst {
    // existing variants; only Ret and call-related validation change syntax:
    Ret(Option<usize>), // Some(value_id) for non-void RET, None for void RET
    // BinOp/Cast/Cmp/Select/ExtractVal/Gep/Load/Store/Call/Phi/Br/BrCond/Unreachable/UnsupportedSwitch
    // remain, with all existing instruction shapes preserved.
}

struct LlvmFunction {
    name: Option<String>,          // module-scope VALUE_SYMTAB name looked up by val_id
    ty_id: usize,                  // function type in DxilModule::types
    is_proto: bool,                // MODULE_CODE_FUNCTION isproto bit (1 = declaration)
    val_id: usize,                 // module-level value ID
    blocks: Vec<Vec<LlvmInst>>,    // function body blocks (empty for declarations)
    cur_bb: usize,                 // parser-only block cursor (or parser-local)
    val_types: Vec<usize>,         // dense value-ID -> LLVM type ID, length = next value ID
    consts: HashMap<usize, LlvmConst>, // function-local constants by value ID
}

pub struct DxilModule {
    pub header: DxilProgramHeader,
    pub thread_group: [u32; 3],
    pub resources: Vec<DxilResourceBinding>,
    types: Vec<LlvmType>,
    global_consts: HashMap<usize, LlvmConst>,
    global_vars: HashMap<usize, usize>,          // global val id -> initializer const id
    global_var_metas: HashMap<usize, GlobalVarMeta>,
    aliases: HashMap<usize, usize>,              // alias val id -> aliasee val id
    value_names: HashMap<usize, String>,         // module-scope VALUE_SYMTAB names only
    global_value_count: usize,                   // number of module-level values
    functions: Vec<LlvmFunction>,                // module order, incl. declarations
    function_by_val: HashMap<usize, usize>,      // function val_id -> index in functions
    entry_val: Option<usize>,                    // resolved entry function val_id
}
```

`DxilFunction` naming is not required; keeping `LlvmFunction` with the added fields minimizes
diff. Provide private methods on `DxilModule`: `entry_function(&self) -> Option<&LlvmFunction>`,
`function_index(&self, val_id: usize) -> Option<usize>`, `function_by_val(&self, val_id) ->
Option<&LlvmFunction>`, `function_name(&self, val_id) -> Option<&str>`, and a safe type accessor.
Keep a module-level function name map for the emitter's `dx.op.` classification (only names from
module-scope `VALUE_SYMTAB` entries for function `val_id`s, not local names).

### 3.2 Value numbering and function-body association

LLVM 3.7 bitcode module-level value IDs are assigned in record order across `MODULE_CODE_GLOBALVAR`,
`MODULE_CODE_FUNCTION`, `MODULE_CODE_ALIAS` (3.7 code `9`), and module-level `CONSTANTS_BLOCK`
entries; each function body's local IDs start at the module-level value count (`NumModuleValues`)
and append parameters followed by function-local constants/instruction results. Preserve that
model exactly:

1. During `MODULE_BLOCK` record handling, keep pushing into `global_val_types` for every
   module-level value slot in record order: `MODULE_CODE_GLOBALVAR` (existing logic unchanged),
   `MODULE_CODE_FUNCTION` (record `[type, callingconv, isproto, ...]`; unpack `Function` type from
   type id if wrapped in pointer, push original record `type` slot, set `is_proto = ops[2] != 0`),
   and `MODULE_CODE_ALIAS` (LLVM 3.7 record `[alias type, aliasee val#, linkage, visibility,
   dllstorageclass]`; push `alias type` slot so numbering stays aligned; record
   `aliases[alias_val_id] = aliasee` if operands present, else `Malformed`). Store alias/target
   info for explicit refusal in Section 4.
2. `MODULE_CODE_PURGEVALS` (3.7 code `10`) resets module value numbering; it is not needed for
   DXIL translation. Return explicit `UnsupportedDxil("module value purge record is not supported
   in DXIL")` if encountered rather than silently misnumbering subsequent values. (No checked-in
   fixture is expected to contain it; verify existing tests.)
3. On `ENTER_SUBBLOCK FUNCTION_BLOCK_ID`, locate the next defined function in module order whose
   `is_proto == false` and whose body has not yet been parsed (maintain a cursor over
   `functions`); if none exists, return `Malformed("DXIL function block has no matching function
   declaration")` instead of fabricating a dummy `ty_id: 0, val_id: 0` function. Attach the
   parsed body back to that `functions` index on `END_BLOCK` (no `remove`/reordering). Validate
   the function type exists and is a `Function`; initialize local `func_val_types =
   global_val_types.clone()`, append function type params, set `func_next_val =
   func_val_types.len()`, and at close store `val_types = func_val_types` (after all
   function-local constants/instructions have pushed types) in `functions[idx]`.
4. At module finalization, any non-proto function without a parsed body block returns
   `Malformed("DXIL defined function missing body block")`. Prototypes (`is_proto == true`) remain
   in `functions` with empty `blocks`; they are legal only as `dx.op.*` intrinsic declarations.
5. If a function has no module-scope name (anonymous), `name = None`; never panic on missing name.
   For `dx.op.*` classification only exact `starts_with("dx.op.")` on a declaration is used.

### 3.3 Names, constants, globals, aliases, and entry selection

- **Module-scope value symtab:** While handling `VALUE_SYMTAB_BLOCK_ID`, determine whether its
  parent block is `MODULE_BLOCK_ID` (the block stack frame below VALUE_SYMTAB). Only entries in a
  module-scope symtab populate `value_names` (and function names). Ignore
  `VST_CODE_BBENTRY` (3.7 code `2`) and any function-scope symtab entries; never let a
  function-local name overwrite a global function name. After parsing, assign
  `functions[i].name = value_names.get(&functions[i].val_id).cloned()` for every function record.
- **Function-local constants:** Existing `CONSTANTS_BLOCK_ID` handling when `active_func` is
  `Some` already gives each constant a fresh `func_next_val` and stores it in the active
  function's `consts` map; keep this, including `CST_CODE_SETTYPE`, integer/float/null/undef/
  aggregate/data/CE_GEP decoding. Module-level constants stay in `global_consts`. Ensure
  instruction/constant type lookups use `func.val_types` and global IDs below
  `global_value_count`; malformed/incomplete constants remain explicit `Malformed`/
  `UnsupportedDxil` as today (existing `resolve_val` errors on unresolved SSA IDs).
- **Globals:** Keep existing `MODULE_CODE_GLOBALVAR` decoding into `global_vars`,
  `global_var_metas`, `global_val_types`, and helper support for `global_spv_arrays`/TGSM
  `workgroup_vars` reads/writes (existing emitters' load/store paths unchanged). Inlining keeps
  module-level value IDs `< global_value_count` unchanged, so helper references to globals and
  module constants remain valid without remapping.
- **Aliases:** Retain parsed alias slots/targets in `DxilModule::aliases`. Any call whose callee
  value is an alias returns explicit `UnsupportedDxil("aliased function call in DXIL")` (do not
  silently resolve through aliases in this slice); any non-call use of an alias that cannot be
  lowered remains an explicit unsupported/malformed error rather than misnumbering later values.
- **Entry-function selection:**
  - Parse `dx.entryPoints` metadata as today; if the first entry's function metadata value resolves
    to a `val_id` present in `function_by_val`, set `entry_val = Some(val_id)` and select that
    function.
  - If `dx.entryPoints` names a `val_id` that is not a function record, keep explicit
    `Malformed("DXIL module missing entry function")` when emission requests the entry.
  - If no entry metadata names a function, keep the existing fallback: first function in module
    order with `is_proto == false` (document deterministic behavior; if none exists, entry is
    `None` and emission returns `Malformed("DXIL module missing entry function")`).
  - After selection, validate the entry function has a body (non-empty `blocks`) and, for the
    entry point contract emitted today, returns `Void` with zero parameters and is non-vararg;
    violation returns `Malformed`/`UnsupportedDxil` rather than emitting an invalid entry point.
    (Existing fixtures use `void @main()`; author verifies all existing tests.)

### 3.4 Unsupported LLVM 3.7 instructions and record soundness

The parser must not silently drop result-producing or control-flow records that would shift value
numbering. In `FUNCTION_BLOCK_ID` record handling:

- Keep support for existing records: `DECLAREBLOCKS`, `BINOP`, `CAST`, `RET`, `BR`, `SWITCH`,
  `UNREACHABLE`, `PHI`, `LOAD`, `STORE_OLD`, `EXTRACTVAL`, `CMP2`, `VSELECT`, `CALL`, `GEP`,
  `STORE`, plus existing SWITCH -> `UnsupportedSwitch` placeholder rejected by CFG analysis.
- Fix `FUNC_CODE_INST_RET`: LLVM 3.7 record is `[opty, opval]`; if `ops.is_empty()` -> `Ret(None)`;
  else require at least 2 operands, decode `opval = decode_rel(ops[1], func_next_val)`, and
  produce `Ret(Some(opval))` (optionally validate `ops[0]` type matches the function return type;
  mismatch -> `Malformed`). Validate void/non-void consistency against the function type during
  validation: void function with `Some` or non-void function with `None` -> `Malformed`.
- Fix `FUNC_CODE_INST_CALL`: short records (`ops.len() <= callee_pos`) return `Malformed("truncated
  DXIL call record")` instead of dropping the instruction. Preserve existing `attr/ccinfo/
  optional fnty/callee/args` decoding and relative-arg decoding. Store no trailing operands as
  args incorrectly; 3.7 call record has args through end of record.
- Recognize LLVM 3.7 function record codes that are unsupported and return explicit
  `UnsupportedDxil` with a static category (never silently ignore): `GEP_OLD` (4/30),
  `SELECT` (5), `EXTRACTELT` (6), `INSERTELT` (7), `SHUFFLEVEC` (8), `CMP` (9), `INVOKE` (13),
  `ALLOCA` (19), `VAARG` (23), `INSERTVAL` (27), `INDIRECTBR` (31), `FENCE` (36),
  `CMPXCHG_OLD` (37), `ATOMICRMW` (38), `RESUME` (39), `LANDINGPAD_OLD` (40),
  `LOADATOMIC` (41), `STOREATOMIC_OLD` (42), `STOREATOMIC` (45), `CMPXCHG` (46),
  `LANDINGPAD` (47), and any unknown record code. Only harmless non-SSA records
  `DEBUG_LOC` (35) and `DEBUG_LOC_AGAIN` (33) may be ignored without allocating a value ID.
- For handled record arms with minimum-operand guards, convert a short record into `Malformed`
  rather than falling through to the default arm.
- Keep parser bounds/overflow checks: `BitReader` errors, block end checks, `DECLAREBLOCKS` bounded
  resize, and explicit `Malformed` on truncated/overrun blocks. No unchecked indexing of
  `ops[...]` beyond `ops.get`/length checks.

### 3.5 Parser unit tests (inside `dxil.rs` `#[cfg(test)]` if useful)

Small internal tests (no external fixtures) verify: module retains entry plus multiple defined
helpers and declarations in module order with names/params/`val_types`/`consts`; function-block
attachment to the correct record with a declaration interleaved; duplicate names in
function-scope symtab do not overwrite a global function name; alias record reserves a value slot
and a following function still resolves; `Ret(Some(v))` captured; vararg flag captured; missing
body block / extra function block / short call record / `PURGEVALS` return
`Malformed`/`UnsupportedDxil`; entry selection uses `dx.entryPoints` and fallback first defined
non-proto. All public integration tests still exercise `parse_dxil_bitcode` unchanged.

## 4. Refusals and call classification

Before any inlining, classify every `LlvmInst::Call` in a reachable function (reachable = entry
plus transitive non-`dx.op` callees; see Section 5.2). Classification uses module-level value
records and `FUNCTION_BLOCK` types, not name heuristics alone:

| Callee form | Classification | Result |
|---|---|---|
| Module function record with module-scope name starting `dx.op.` and `is_proto == true` (no body) | `dx.op` intrinsic declaration | Leave call for existing emitter `dx.op` dispatch; opcode/arguments handled by existing code (`dxil.rs:3907-5540`); unknown/unsupported dx.op opcode remains explicit `UnsupportedDxil` |
| Module function record with name starting `dx.op.` but `is_proto == false`/has body | Defined intrinsic name | `UnsupportedDxil("defined dx.op intrinsic in DXIL")` |
| Module function record with non-`dx.op.` name, `is_proto == false`, non-empty body | Direct internal helper | Eligible for inlining after signature/graph checks |
| Module function record with non-`dx.op.` name, `is_proto == true` or no body | Undefined/external/import-only declaration | `UnsupportedDxil("call to function without a body in DXIL")` |
| Module alias value (`aliases` contains callee) | Alias callee | `UnsupportedDxil("aliased function call in DXIL")` |
| Callee value ID is a local value (`>= global_value_count`) or any non-function global/constant/unknown record | Indirect/non-function callee | `UnsupportedDxil("indirect or non-function call in DXIL")` (or `Malformed("callee value is not a function")` if the value slot is absent entirely) |
| Missing callee function record in module | Dangling/malformed reference | `Malformed("unresolved DXIL callee")` |

Additional explicit checks for direct helper calls and reachable function types:

- **Varargs:** If the callee's function type has `vararg == true`, return `UnsupportedDxil("varargs
  function call in DXIL")`. If the call's optional explicit function type is vararg, refuse the
  same. Reachable definitions whose own function type is vararg also return
  `UnsupportedDxil("varargs function in DXIL")`.
- **Arity and type match:** Resolve the callee's `LlvmType::Function { ret, params, vararg }`.
  Require `args.len() == params.len()`; require the call's result/return type structurally matches
  `ret` (with `Void` return meaning no result ID); require every arg value ID has a type in the
  caller's `val_types` and structurally equals the corresponding param type. Support recursive
  structural type equality over `DxilModule::types` with a visited pair/depth bound to avoid
  infinite recursion on malformed cyclic struct types; mismatches return
  `UnsupportedDxil("mismatched function call signature in DXIL")` or `Malformed` for missing
  types.
- **Unsupported callable signature types:** Reject callable parameter/return types that the
  translator cannot represent at all with explicit `UnsupportedDxil`: `Vector` (no vector value
  translation in emitter), `Array` values, `Metadata`/`Label`, function-pointer/nested
  `Function` value types, and `Struct` containing unsupported elements. Allow `Void` return,
  integers (`i1` and existing scalar integer mapping), float/half/double per existing mapping,
  pointers (threaded through GEP/load/store substitution), opaque handle types (dx.op handle
  values), and struct aggregates composed of supported scalar fields (existing `DxilVal::Aggregate`
  path). This is documented as "as supported by the existing translator": any allowed type whose
  actual operation hits an unsupported instruction or value representation still returns explicit
  `UnsupportedDxil`/`Malformed` from the emitter.
- **Recursion/cycles:** Build call edges for non-`dx.op` calls among defined functions reachable
  from entry. Run DFS with white/gray/black states; encountering a gray target (self-recursion
  included) returns `UnsupportedDxil("recursive or cyclic function call graph in DXIL")` before
  any cloning. Cyclic/unreachable helpers not reachable from entry cannot affect emitted code;
  only reachable cycles need refusal. (Unsupported instruction records are already rejected at
  parse time for all function blocks.)
- **Non-void returns / entry contract:** Helpers may return any supported non-void type; entry
  itself must be `void` with zero params and non-vararg. `Ret(None)` is valid only in void
  functions; `Ret(Some(v))` only in non-void functions with `v`'s type matching the return type
  (`Malformed` otherwise). The emitter's final `Ret(Some(_))` in entry is defensively refused as
  `UnsupportedDxil("non-void entry return in DXIL")`.

Error policy: all new `ShaderBridgeError::UnsupportedDxil`/`Malformed` payloads are static
`&'static str` category strings; no function names, shader identifiers, offsets, paths, or bytes
are formatted into errors. Structural bitcode defects (truncation, missing body block, malformed
operand count/type index, dangling callee) map to `Malformed`; legal constructs outside the
supported subset map to `UnsupportedDxil`.

## 5. Inliner design and exact implementation guidance

### 5.1 Module/function helper API

Add private functions in `dxil.rs` (names illustrative; no public API changes required):

- `fn inline_entry_calls(module: &DxilModule) -> Result<LlvmFunction, ShaderBridgeError>`
  - Select `entry` via `module.entry_function()` (missing -> `Malformed("DXIL module missing entry
    function")`); validate entry has a body, return `Void`, zero params, non-vararg.
  - Run validation/classification/cycle/signature checks for reachable functions (Section 4).
  - Clone the entry function into a working `LlvmFunction` (retain module-global IDs unchanged;
    local IDs keep their original numbers). If the entry has no non-`dx.op` calls, return this
    clone unchanged (fast path preserves single-function emission bit-for-bit).
  - Otherwise run the call-site worklist (Section 5.3) until no non-`dx.op` calls remain, then
    assert/verify all remaining calls target `dx.op.*` declarations (otherwise return
    `UnsupportedDxil`/`Malformed`), and return the inlined working function.
- `fn classify_callee(module: &DxilModule, caller: &LlvmFunction, callee: usize) ->
  Result<CalleeClass, ShaderBridgeError>` implementing Section 4 without mutation.
- `fn validate_helper_call(...)` performing arity/type/vararg checks.
- `enum CalleeClass { Intrinsic, Helper(usize /*function index*/) }`.
- `fn types_compatible(module: &DxilModule, a: usize, b: usize) -> bool` with visited-pair set
  for structural equality over `LlvmType`.

### 5.2 Call-graph pre-pass

1. Traverse all blocks/instructions of reachable functions starting at entry. For every
   `LlvmInst::Call { callee, args, ty, .. }`:
   - Classify with `classify_callee`. `Intrinsic` -> validate only that callee is a declaration
     with `dx.op.` name (existing emitter will parse its opcode/args); no edge.
   - `Helper(idx)` -> run `validate_helper_call` (arity/types/vararg/return); add edge
     `caller -> idx`; record `idx` in DFS stack/reachability.
2. Cycle detection during DFS: state `0` unvisited, `1` active, `2` done; on active target return
   `UnsupportedDxil("recursive or cyclic function call graph in DXIL")`. Iterative DFS with an
   explicit stack avoids host stack overflow on deeply nested/malicious modules; bound depth by
   number of module functions.
3. Ensure every helper `idx` has non-empty body/valid function type; declarations caught in
   classification. Preserve deterministic function/block iteration order from module records.

### 5.3 Call-site inlining algorithm (worklist)

Maintain the working caller `LlvmFunction` (`blocks: Vec<Vec<LlvmInst>>`, `val_types`,
`consts`) and a deterministic worklist scanner:

1. Scan blocks in index order and instructions in order for the next `LlvmInst::Call` whose
   callee class is `Helper(idx)` (skip `dx.op` intrinsic calls). If none, finish.
2. Let call be at block `bb`, instruction index `i`, with result `res_id` (`usize::MAX` for void
   call), call return type `ty`, args `args`. Record the call instruction's `res_id`/`ty`.
3. **Split caller block:** create a fresh block index `cont_bb = caller.blocks.len()` appended to
   `blocks`. Move instructions `i+1..` of `bb` into a new block at `cont_bb`; remove the call
   instruction and leave `bb` truncated to instructions before the call. The original block `bb`
   keeps its phis/pre-call instructions and ends with a new `Br { dest: helper_entry_new_id }`.
4. **Remap existing predecessor references:** For every existing block currently in
   `caller.blocks` (including `bb` and `cont_bb`; newly cloned helper blocks are built in step 5
   with their own block-ID remapping), rewrite every `LlvmInst::Phi` incoming entry whose
   `pred_bb == bb` to `pred_bb = cont_bb`. The original terminator of `bb` now lives in
   `cont_bb`, so all outgoing edges of the original block now originate from `cont_bb`; this
   includes phis in successors of `bb` and phis in `bb` itself that referenced `bb` as a
   self-latch. Phis in `bb` stay in `bb` (they are before the call and are not moved); moved
   instructions after the call in `cont_bb` are non-phi in valid LLVM IR. No existing branch
   target IDs change because `bb` remains a valid target from its original predecessors.
5. **Clone helper blocks:** Append cloned helper blocks immediately via fresh block IDs (record
   old helper block index -> new caller block index map; helper block 0 maps to
   `helper_entry_new_id`). For each cloned instruction in helper block order, create a fresh
   value ID for every non-`usize::MAX` result ID (`res_id`), including nested `Call` results and
   phis; record `value_map[old_local_id] = new_id`, append the value's type to
   `caller.val_types` so dense `val_types[new_id] == type_id` invariant holds.
   - **Parameter mapping:** helper local parameter IDs start at `global_value_count` in order;
     validate count equals `args.len()`; map each helper param ID to the corresponding caller
     arg value ID (args may be constants, module globals, or caller local values).
   - **Constant mapping:** For every entry in `helper.consts`, allocate a fresh local value ID
     in `caller.val_types` and map `old_const_id -> new_const_id`; then clone the `LlvmConst`
     into `caller.consts` remapping any embedded value IDs in `Aggregate(Vec<usize>)` and
     `CeGep { ptr, indices }` through the full map (module IDs `< global_value_count` unchanged;
     mapped local IDs -> fresh; unknown local ID -> `Malformed("unresolved helper constant
     reference")`). `Null/Undef/Int/Float/Data` copy unchanged. Two-pass allocation ensures
     forward references between constants/instructions resolve.
   - **Operand remapping:** Walk every cloned instruction and remap every value operand
     (`lhs/rhs/val/ty?` note: `ty` is a type ID, not a value; `res_id` already allocated; `cond/
     t_val/f_val/agg/idx` where idx is value ID for GEP indices, `ptr`, `indices`, `incoming`
     values, `callee`, `args`, etc.). Resolution rule for an old helper value ID `v`:
     - if `v < global_value_count`: keep `v` (module global/function/global constant);
     - else if `value_map` contains `v`: use mapped ID (param -> caller arg, const/result ->
       fresh caller ID);
     - else return `Malformed("unresolved helper value in DXIL")` (never let a raw helper local
       ID alias a caller local ID).
   - **Block target remapping:** Remap helper `Br.dest`, `BrCond.true_bb/false_bb`, and `Phi`
     incoming `pred_bb` from old helper block indices to fresh caller block indices; if target
     out of range -> `Malformed`. `UnsupportedSwitch` clones unchanged (will be rejected by CFG
     analysis; parser/emitter explicit error).
   - **Returns:** Collect all cloned helper return blocks (blocks whose terminator was
     `Ret(Some(v))` or `Ret(None)`); map each to `(new_block_id, remapped_return_value_id)`.
     Replace each cloned `Ret` with `Br { dest: cont_bb }` (for `Ret(None)` in void helper also
     branch to `cont_bb`; non-void/void mismatch was validated). Remove the old terminator.
     Helper `Unreachable` stays as an `Unreachable` terminator (does not branch to `cont_bb`).
   - Helper's cloned `LLVM` `Ret` instructions never remain in caller; all external behavior of
     the helper is via its blocks, stores/dx.op calls, and return value.
6. **Bind call result:**
   - Void call (`res_id == usize::MAX`): no result binding; `cont_bb` has no call-result phi.
   - Non-void call with exactly one return block: no phi needed. Record substitution
     `res_id -> ret_value_id` and apply it to all value operands and phi incoming values in the
     caller function (all blocks, including cloned helper blocks and continuation), then remove
     the substitution entry. (The single return block dominates `cont_bb` because `cont_bb`'s
     only incoming edge is from that return block. If return value is a pointer/GEP/handle/
     aggregate ID, subsequent uses refer directly to the defining value ID; substituting in all
     instructions preserves SSA.) If `ret_value_id == res_id` cannot happen (fresh helper values
     differ from caller `res_id`; validate to avoid cycles).
   - Non-void call with two or more return blocks: validate the call return type is scalar-mapped
     (`llvm_ty_to_scalar(ty) != SpirvScalarTy::Void`; pointer/vector/struct/opaque handle
     multi-return -> `UnsupportedDxil("multi-return non-scalar helper call in DXIL")`). Insert
     `LlvmInst::Phi { res_id, ty, incoming: Vec<(ret_value_id, return_block_id)> }` at the
     start of `cont_bb` (deduplicate by predecessor if the same cloned return block appears once;
     each return block has one branch edge to `cont_bb`). Each returned value type must match
     `ty` (validated in step 4 pre-check).
   - Non-void call with zero return blocks (helper has no reachable `Ret`, e.g. ends in
     `Unreachable`): do not create a phi; `cont_bb` has no predecessor from helper. Any later use
     of `res_id` in `cont_bb` is unreachable; if `res_id` is referenced in a reachable block
     through invalid SSA, emitter `resolve_val` yields explicit `Malformed`/`UnsupportedDxil`
     ("unresolved DXIL SSA value"). Never silently invent a constant.
7. **Budget check and continuation:** Count total instructions/blocks added; enforce a static
   expansion budget (e.g., if `caller_instruction_count + cloned_instruction_count >
   MAX_INLINED_INSTRUCTIONS` where `MAX_INLINED_INSTRUCTIONS` is a documented constant such as
   `1_000_000`, or total blocks exceed a matching bounded cap) -> return
   `UnsupportedDxil("DXIL inlining expansion limit exceeded")`. Operation with cycle rejection
   already guarantees finite expansion; budget bounds exponential call-tree blowup on malicious
   modules. Then return to step 1 scanning from the earliest modified block to find nested calls
   cloned from the helper (nested calls remain ordinary `LlvmInst::Call` with remapped arguments
   and fresh result IDs; their callee module `val_id` is unchanged and will classify as a
   `Helper` on the next iteration).
8. **Entry function final state:** After the worklist ends, caller has no non-`dx.op` calls.
   Existing `dx.op` calls (including nested/cloned ones) remain with fresh result IDs and remapped
   arguments, their constants in `caller.consts`, and all blocks in a single `Vec` for
   `DxilCfg::analyze`. Its `val_types`/`consts` satisfy dense ID invariants; module-level global
   IDs/constants remain unchanged.

### 5.4 Control flow, phis, and structured CFG considerations

- Splitting a block and splicing a helper body is standard CFG-preserving inlining: original
  block `bb` branches to helper entry; each helper `ret` branches to continuation `cont_bb`;
  original successors of `bb` are now reached only from `cont_bb`. Consequently every phi
  incoming edge whose predecessor was `bb` (from any old terminator, including self-back-edges)
  must be rewritten to `cont_bb`; helper phis' predecessors are remapped to cloned block IDs;
  `cont_bb` receives a single call-result phi only for non-void multi-return calls. No other
  predecessor sets change.
- Helper selection/loop merges and caller loop/selection regions remain nested/structured because
  the spliced sub-CFG replaces one point inside a block; `DxilCfg::analyze` runs once on the final
  inlined function (not per helper), computes RPO/idom/loop latches/exits/selection merges over
  the complete graph, and uses the existing synthetic continue-block machinery (`dxil.rs:2725-
  2745`, `dxil.rs:5753-5779`). Helper blocks can contain arbitrary existing supported CFG
  (branches, phis, single/multi-latch loops, nested selections) and will be handled by the same
  code path as single-function DXIL.
- Unsupported structure (e.g., `switch`, or branch/loop shapes the existing structural merge
  analysis cannot resolve) returns the existing explicit `UnsupportedDxil` errors from
  `DxilCfg::analyze` (`dxil.rs:1748-1986`) or emitter; inlining does not bypass them. Tests cover
  helper if/else with phi, helper loop, helper multiple returns, and nested calls.
- Emitter `vals` is a function-wide HashMap; after inlining all cloned value IDs are unique and
  definitions dominate uses by construction (arguments passed into helper blocks dominate helper
  entry; helper return values dominate continuation/phi incoming edges). Existing `resolve_val`
  behavior for constants/global values is unchanged; unresolved IDs still produce explicit
  errors rather than panics.

### 5.5 Values, constants, pointers, aggregates, handles across calls

- **Scalars:** `Scalar(id, SpirvScalarTy)` arguments substitute as IDs; `BinOp`/`Cast`/`Cmp`/
  `Select`/phi/coerce existing lowering works unchanged. Constant arguments (i32/f32/i1) flow
  through their value IDs and are materialized by `resolve_val` (helper/global constant maps) as
  before. Call result scalar return substitutes directly or through phi.
- **Aggregates:** Existing `DxilVal::Aggregate` values (e.g., cbufferLoadLegacy/sample/bufferLoad
  results consumed by `ExtractVal`) produced in a helper can be substituted through single-return
  helper returns/params because inlining operates on value IDs; `ExtractVal` in caller/helper sees
  the original producer result ID in `vals`. Multi-return aggregate calls are explicitly refused
  (Section 5.3 step 6). Aggregate parameters/returns are allowed at signature level when struct
  fields are supported; unsupported field/operation paths return explicit errors.
- **Pointers/GEP/load/store:** Inlining leaves pointer values as value IDs passed via parameter
  substitution. A helper pointer parameter used by `Load`/`Store` resolves to the caller's GEP
  result ID or global variable ID; the helper's own cloned `Gep` instructions operate on their
  substituted base ID. Existing `gep_targets` (keyed by GEP result value ID), TGSM
  `workgroup_vars`, and private `global_spv_arrays` maps are function-scoped and keyed by these
  unique IDs, so cloned helper GEP/load/store instructions work unchanged without new pointer
  types. Only the existing supported GEP/load/store patterns (2-index global array GEP with zero
  first index, TGSM addrspace(3) stores, scalar f32 global array loads, etc.) are accepted; other
  pointer shapes fail with existing explicit `UnsupportedDxil("...GEP..."/"...load pointer...")`
  errors. Nested pointer GEPs/allocas remain unsupported and explicitly refused.
- **Handles/HeapHandles:** `DxilVal::Handle`/`HeapHandle` live in `vals` keyed by value ID;
  inlining preserves `dx.op.createHandle`/`createHandleFromBinding`/`createHandleFromHeap`/
  `annotateHandle`/`createHandleForLib` results and uses (including helper-local handles or
  handle parameters substituted with caller handles). Existing root-signature/PSB64 lookup
  closures and `load_buffer_base_va`/`load_handle_base_va`/`load_handle_desc_slot` operate
  unchanged on those values in helper blocks. Helper use of `dx.op` intrinsics is visible to the
  usage scan because the scan runs after inlining.
- **Constants and ordering:** Function-local constants cloned into `caller.consts` with fresh
  IDs; module globals (`global_consts`, `global_vars`, `global_var_metas`) referenced by helper
  IDs below `global_value_count` remain untouched. The usage scan's `get_const_u32` closure
  checks `func.consts` and `module.global_consts`, so cloned opcodes/metadata constants resolve.
- **No new capabilities/execution modes:** Inlined helper blocks carry no entry-point metadata;
  the single `main` entry point, stage-derived execution model (`OriginUpperLeft` for fragment,
  `LocalSize` from `dx.entryPoints` for compute), interface variables, root signature layout,
  and `use_psb64 = root_sig.is_some()` behavior are unchanged.

### 5.6 Emitter integration points

- In `compile_dxil_to_spirv_with_container` (`dxil.rs:1631-1639`): parse header/module, then
  `let inlined = inline_entry_calls(&module)?;` and call `emit_dxil_spirv(container, &module,
  &inlined, root_sig)`. Keep stage validation/cache entry points and signatures unchanged.
- In `emit_dxil_spirv` (`dxil.rs:1989-2000`): replace `module.entry_func.as_ref()` with the
  passed `func: &LlvmFunction`; use it for the usage scan (`func.all_insts()`), `func.consts`,
  `func.blocks`, `DxilCfg::analyze(&func.blocks)`, and the `get_const_u32`/`resolve_val` accesses.
  All other root/interface/type/intrinsic code stays structurally identical.
- Replace the `LlvmInst::Call` non-`dx.op` arm (`dxil.rs:3897-3906`) with a defensive error return
  (e.g. `Malformed("unresolved non-dx.op call after inlining")`) because the inliner should have
  removed all such calls; keep `dx.op.` intrinsic handling exactly as-is. Update `LlvmInst::Ret`
  matches (`dxil.rs:5663-5666` and any parser/inliner arms): final entry `Ret(None)` emits
  `OP_RETURN`; `Ret(Some(_))` returns explicit `UnsupportedDxil("non-void entry return in DXIL")`.
- No new `SpvBuilder` fields/opcodes needed; no edits to `dxbc.rs` or `shader.rs`.

## 6. Invariants and failure modes

### 6.1 Invariants

- **I1 – Multi-function module model:** `DxilModule` retains every module `MODULE_CODE_FUNCTION`
  record (entry, helpers, declarations) in module order with `name`, `ty_id`, `is_proto`,
  `val_id`, `blocks`, `val_types`, and `consts`; declarations have empty bodies; `aliases`,
  `value_names`, globals, constants, and `global_value_count` retain module value numbering;
  entry selection via `dx.entryPoints` then first non-proto fallback is deterministic.
- **I2 – Parser soundness:** Function blocks attach to the correct definition in module order
  (no dummy `val_id 0` fallback, no remove/reorder); module-scope symtab names are not overwritten
  by function-scope entries; short/malformed records return `Malformed`; result-producing
  unsupported instruction records and `PURGEVALS` return explicit `UnsupportedDxil`/`Malformed`
  rather than being dropped; vararg flag and `Ret` operand are preserved; no panic/index
  out-of-bounds/overflow on malformed input.
- **I3 – Call classification/refusal:** Only direct calls to non-`dx.op` functions defined in the
  same module (with bodies and matching non-vararg signatures) are inlined; `dx.op.*` calls must
  be prototype declarations and remain on the existing intrinsic path; external/undefined
  prototypes, defined `dx.op.*`, aliases, indirect/local/global non-function callees, varargs,
  signature mismatches, entry contract violations, unsupported signature types, recursion/cycles,
  non-scalar multi-return, and existing unsupported instructions return explicit
  `UnsupportedDxil`/`Malformed` errors and never panic/miscompile/loop.
- **I4 – Inlining semantic soundness:** Parameter IDs map to argument IDs; helper local constants/
  results map to fresh globally unique caller value IDs with types appended; module-global IDs
  below `global_value_count` remain unchanged; cloned block IDs map branch/phi targets
  consistently; caller block split moves original successors to continuation and rewrites all phi
  predecessors from `bb` to `cont_bb`; helper returns branch to continuation with return values
  bound by direct substitution (single return) or scalar phi (multiple returns); void calls bind
  no result; nested calls are processed to completion; deterministic worklist and expansion budget
  guarantee termination.
- **I5 – Emitter/resource preservation:** Translation runs existing single-function
  `DxilCfg`/block/phi/label/loop/selection/type/constant/resource/root/interface code on the
  inlined function; usage scan sees all helper dx.op uses; root-signature mapping, PSB64,
  push-constant layout, descriptor tables/heaps, execution modes, and `main` entry point unchanged;
  single-function DXIL fast path emits identical behavior; existing fixtures/tests stay green.
- **I6 – Boundary preservation:** `dxbc.rs` container/chunk routing, `shader.rs` cache key and
  SPIR-V/NYXS/DXBC dispatch, device slot-62 handler/ABI, Windows-origin behavior, Gantry crates,
  `nyxia-app`, `nyxia-hle`, `Cargo.toml`/`Cargo.lock` are untouched; no new dependencies; no
  title-specific workarounds.
- **I7 – Diagnostics/privacy:** No new trace/logging or shader-specific messages; new error
  strings are static category literals with no names/bytes/addresses/paths; trace output and
  slots unchanged; committed files/tests/PR use synthetic fixtures only and contain no title data,
  raw logs, addresses/RVAs, module names, machine paths, or session IDs.
- **I8 – Gate/evidence:** Full local gate/under-lock/privacy checks pass on the final head; live
  test counts appear only in PR body/release notes, never in tracked docs/plan/source comments;
  PR uses `Refs #187` (not auto-close) and post-merge probe is the only basis for closing #187/#185.

### 6.2 Failure-mode table

| Failure mode | Error/behavior |
|---|---|
| Direct call to defined helper, valid scalar/void/pointer/aggregate/handle signature, acyclic, within budget | Inlined; emitter produces valid SPIR-V 1.6 with unchanged entry/root semantics |
| `dx.op.*` declaration call (known opcode) | Existing intrinsic lowering (including inside helpers now inlined); usage scan/caps updated |
| Unknown/unsupported `dx.op` intrinsic opcode | Existing `UnsupportedDxil("unsupported dx.op intrinsic in DXIL")` |
| Call to function record named `dx.op.*` that has a body | `UnsupportedDxil("defined dx.op intrinsic in DXIL")` |
| Call to external/import-only declaration without body (non-`dx.op.`) | `UnsupportedDxil("call to function without a body in DXIL")` |
| Call through module alias | `UnsupportedDxil("aliased function call in DXIL")` |
| Indirect call via local value/loaded pointer/global non-function | `UnsupportedDxil("indirect or non-function call in DXIL")` (dangling ID -> `Malformed`) |
| Self-recursive or mutually recursive reachable call graph | `UnsupportedDxil("recursive or cyclic function call graph in DXIL")` before cloning |
| Varargs callee/call/type or reachable vararg definition | `UnsupportedDxil("varargs function call in DXIL")` / `"varargs function in DXIL"` |
| Arg count, arg type, return type, or explicit call type mismatch | `UnsupportedDxil("mismatched function call signature in DXIL")` / `Malformed` for missing type |
| Vector/array/metadata/label/function-pointer callable signature | `UnsupportedDxil` static unsupported-signature category |
| Multi-return helper returning pointer/aggregate/vector/handle | `UnsupportedDxil("multi-return non-scalar helper call in DXIL")` |
| Entry missing, prototype, no blocks, non-void, vararg, or has params | `Malformed("DXIL module missing entry function")` / entry contract `UnsupportedDxil`/`Malformed` |
| Unsupported instruction record in any function block (switch/alloca/vector/element/atomic/invoke/...) | `UnsupportedDxil` static category; `switch`/structurally unsupported CFG via `DxilCfg::analyze` |
| Truncated/overrun blocks, short call/ret record, missing/extra function block, `PURGEVALS` | `Malformed`/`UnsupportedDxil` explicit; no panic |
| Helper expansion exceeds static budget | `UnsupportedDxil("DXIL inlining expansion limit exceeded")` |
| Unresolved helper/local SSA value or malformed cyclic type | `Malformed("unresolved helper value in DXIL")` / type-compat recursion bounded; no infinite loop |
| Existing single-function DXIL fixtures/tests | Unchanged behavior; fast path when no non-`dx.op` calls |
| Shader cache hit/miss/root metadata | Unchanged; `shader.rs` untouched |
| DXBC container with DXIL chunk vs `NYXS`/SPIR-V/SM4/5 DXBC | Unchanged routing; `dxbc.rs` untouched |
| Slot 62 live probe before merge | Not claimed; expected current `E_FAIL` until post-merge verification |

### 6.3 Formal-soundness checklist (Author verifies after implementation)

- [ ] Parser retains all functions/declarations and correctly attaches bodies in module order; no
  dummy fallback; names/params/`val_types`/`consts`/aliases/globals/entry metadata verified by
  internal and integration tests.
- [ ] Value-numbering proof: function-local constants/results fresh IDs never collide with module
  IDs or caller IDs; constant payload remapping covers `Aggregate`/`CeGep`; module globals stay
  `< global_value_count`; short/malformed records error rather than shift numbering; existing
  fixtures still parse.
- [ ] Call classification proof: intrinsic vs direct helper vs external/undefined/alias/indirect/
  vararg/recursive/mismatch/unsupported-signature matrix each returns the documented explicit
  variant; `dx.op` calls inside helpers remain on the intrinsic path.
- [ ] Inlining semantic proof: argument/parameter substitution, constant/result/block/phi
  remapping, block split + predecessor rewrite, single/multi/zero return binding, nested call
  worklist, and budget termination; cycle detection prevents infinite expansion; no unresolved
  value IDs leak into emitter.
- [ ] CFG/SPIR-V validation proof: helper if/else+phi, helper loop, multiple returns, multiple call
  sites, call inside loop, and helper dx.op resource handle/buffer/pointer-GEP cases produce
  expected SPIR-V opcodes and pass `spirv-val` when available; existing CFG tests still pass;
  unstructured constructs fail explicitly.
- [ ] Preservation proof: single-function fast path/behavior, root-signature mapping, execution
  modes, interface vars, `use_psb64`, shader cache key, DXBC/DXIL/NYXS/SPIR-V routing, slot-62
  device/Windows behavior, Gantry/app/HLE untouched; existing fixture tests green on all targets.
- [ ] Safety/privacy proof: malformed/truncated/cyclic/oversized inputs error without panic or
  unbounded loops; error payloads static with no shader identifiers; no new trace/logs; synthetic
  fixtures only; privacy self-test/scan clean; live counts only in PR body.
- [ ] Gate/probe proof (Author local portion; post-merge deferred): full gate under atomic locks,
  release smoke `validation_errors=0`, privacy scan 0 hits; no slot-62 clearance claim before the
  post-merge clean probe.

## 7. Synthetic fixture/test strategy

### 7.1 Hand-built multi-function bitcode builder

Existing `crates/nyxia-d3d12/tests/dxil_tests.rs:13-183` already has a `BitWriter` (subblock
enter/end, UNABBREV records, `unabbrev_str`, VBR/align, sign-rotated encoding), `build_dxil_chunk`,
`build_sig_chunk`, and `build_dxbc_container`. Do not rely on external compilers or new binary
fixture files. Add self-contained test helpers in a new integration test file
`crates/nyxia-d3d12/tests/dxil_calls_tests.rs` (duplicating the minimal `BitWriter`/chunk helpers
is acceptable to avoid touching shared test files; alternatively extend `dxil_tests.rs` with
helpers/tests while keeping existing test bodies unchanged). Recommended builder extensions:

- A `ModuleBuilder`-style helper that lets tests declare LLVM 3.7 types (`TYPE_BLOCK_ID_NEW`), a
  list of module `MODULE_CODE_FUNCTION` records (defined vs `isproto=1` declaration, name, type
  id), module `GLOBALVAR`/`ALIAS` records if needed, module `CONSTANTS_BLOCK` constants, module
  `VALUE_SYMTAB_BLOCK` entries (module scope), optional `dx.resources`/`dx.entryPoints` metadata,
  and then append one `FUNCTION_BLOCK_ID` per defined function in module record order with a body
  builder. Use LLVM 3.7 conventions verified in existing tests:
  - `DECLAREBLOCKS n` as record 1; operands relative-encoded from current next value ID using
    `rel(target, nv)`; terminators increment block cursor; calls use record 34 with
    `[0 /*attr*/, 0 /*ccinfo no fnty*/, rel(callee, nv), rel(arg, nv)...]`; branch record 11
    `[dest]` or `[true_bb, false_bb, rel(cond, nv)]`; phi record 16 with
    `[ty, encode_sign_rotated((nv - val_id) as i64)..., pred_bb]`; void ret record 10 empty;
    non-void ret record 10 `[ret_ty, rel(val_id, nv)]` (LLVM 3.7 `[opty, opval]`); parameter IDs
    begin at `global_value_count` in function parameter order and are not explicitly emitted (only
    referenced as relative operands).
  - For negative relative operands/future phi operands, existing tests use
    `encode_sign_rotated`; helper functions can expose `emit_call`, `emit_ret`, `emit_br`,
    `emit_br_cond`, `emit_phi`, `emit_binop`, `emit_load_from_gep`, `emit_store`, `emit_dxop_call`
    with a tracked `next_val` cursor to avoid off-by-one mistakes.
  - Multi-function module constants: module-level constants share global IDs; each function may
    also include its own `CONSTANTS_BLOCK_ID` subblock with `SETTYPE` + constants, allocated after
    parameters and before results. Tests should exercise both module/global constant arguments and
    helper-local constants.
  - Synthetic `dx.op` declarations: keep declarations as prototypes named e.g.
    `dx.op.threadId.i32`, `dx.op.createHandle`, `dx.op.rawBufferStore.i32`,
    `dx.op.rawBufferLoad.i32`, `dx.op.storeOutput.f32` etc. matching existing fixture style. Do
    not add any non-synthetic name.
- For pointer/GEP/global-array tests, add a minimal synthetic global variable record matching the
  parser's accepted `MODULE_CODE_GLOBALVAR` encoding (pointer type id, flags with addrspace bits
  for TGSM if used, initializer id) plus a flat/aggregate initializer in module constants; verify
  with a load through a caller GEP passed to a helper pointer parameter. If a builder detail is
  complex, keep the pointer parameter test to a global constant array load rather than inventing
  unsupported local allocas.
- Tests compile through the public paths: `compile_dxil_to_spirv` (for rejection/compile tests),
  `compile_dxbc_to_spirv_with_root` or `ShaderCache::get_or_compile_with_root` where cache/path
  preservation is asserted; a local optional `validate_spirv_if_available` helper mirrors
  `dxil_tests.rs:1058-1080` using `spirv-val --target-env vulkan1.3` when installed, never
  requiring external tools. Tests are all-target (no Windows-only/GPU APIs, no OS paths beyond
  existing temp-file pattern if using spirv-val; prefer avoiding file writes by skipping optional
  val if no tool).

### 7.2 Test matrix (synthetic values only)

1. **Direct helper call, args/return, constants:**
   - Compute module: entry `void @main()` gets `tid = dx.op.threadId(93,0)`, calls
     `i32 @add_bias(i32 %tid, i32 7)` (helper adds constant 7 via `BINOP add`), then calls
     `dx.op.rawBufferStore.i32` with result into UAV buffer; compile CS 6.0 with one-UAV root
     signature -> SPIR-V 1.6 magic/version, scan opcodes for `OpIAdd`, `OpFunctionCall` absent,
     single `OpFunction`, valid `spirv-val` if available.
   - Float scalar and bool/i1 return/arg helper; constant args both module and helper-local;
     multiple call sites of same helper in one function producing distinct results (fresh IDs).
2. **Void call:** helper `void @do_store(i32 %value)` does `dx.op.rawBufferStore.i32`; entry calls
   it and returns; ensures void helper call result is `usize::MAX` path, no phi, valid SPIR-V.
3. **Nested calls:** entry -> `i32 @outer(i32)` -> `i32 @inner(i32)` -> another helper; also
   three-level chain and diamond calls; compile succeeds, opcodes/count of store present,
   `spirv-val` clean; proves worklist processes cloned nested calls and fresh IDs.
4. **Helper control flow/phi:** helper `i32 @select_parity(i32 %x)` with `if/else` and phi merging
   constants/args; entry calls it and stores result. Compile succeeds; scan opcodes contains
   `OpSelectionMerge` (247), `OpPhi` (245), `OpBranchConditional` (250), `OpBranch` (249);
   `spirv-val` clean. Add helper containing a bounded single-exit loop with phi; scan
   `OpLoopMerge` (246) and phi; validate. Add multi-return helper (`if cond ret a else ret b`)
   producing continuation scalar phi; validate.
5. **Helper using dx.op resource handle/intrinsics/root-bound resources:** helper itself calls
   `dx.op.createHandle` (UAV class/range), `dx.op.rawBufferStore.i32`/`rawBufferLoad.i32`
   (or buffer load/store) and `dx.op.threadId.i32`, using module `dx.resources` UAV metadata and
   root signature `RootParamMeta::Uav { shader_register: 0 }`; entry calls helper; compile
   succeeds with expected handle lowering/PSB64/root mapping; scan opcodes includes appropriate
   `OpAccessChain`/`OpLoad`/`OpStore`; validate. Add case where entry creates handle and passes
   opaque/pointer handle value to helper parameter that performs buffer load/store, proving
   `DxilVal::Handle`/`HeapHandle` propagation through parameter substitution (if opaque-handle
   signature path is accepted; otherwise assert explicit supported/refusal behavior matching plan).
6. **Pointer/GEP parameter:** synthetic module with a global initialized f32 array (or TGSM
   global if builder supports it); entry computes a 2-index GEP (first index zero) and passes
   resulting pointer to `f32 @load_elem(float* %p)` helper which `load`s f32; entry uses returned
   scalar in a store/dx.op output; compile succeeds and SPIR-V has expected `OpAccessChain`/load;
   helper doing its own GEP on a pointer parameter / store to TGSM if supported; negative case for
   nested pointer GEP/alloca if parser sees unsupported record -> explicit `UnsupportedDxil`/`Malformed`.
7. **Calls from entry/helpers, multiple calls and loop:** entry contains loop CFG (single or
   multi-latch like existing tests) with a helper call inside loop body and after loop; compile,
   scan `OpLoopMerge`/`OpPhi`/branches, `spirv-val` clean; proves helper call inside loop merge
   structure remains valid. Also call from helper to helper (covered nested) with helper called
   from both entry and another helper.
8. **Recursion rejection:** (a) `main -> self` (call to `main` itself) and helper self-call
   `helper -> helper`; (b) mutual recursion `main -> helper_a -> helper_b -> helper_a` and
   `main -> helper -> main`; each returns `Err(ShaderBridgeError::UnsupportedDxil(_))`, error
   string is the static cycle category (assert no panic/hang; compile returns promptly).
9. **Undefined/external/import-only/alias/indirect rejection:**
   - Module declares non-`dx.op` function `i32 @external(i32)` with `isproto=1`, entry calls it
     -> `UnsupportedDxil` static no-body category; also declaration with empty body/no function
     block -> `UnsupportedDxil`/`Malformed` per classification.
   - Defined `dx.op.custom` with function block called by entry -> `UnsupportedDxil` defined
     intrinsic category.
   - Alias record before a defined function, entry calls alias -> `UnsupportedDxil` alias
     category; a second module/test where alias slot precedes a valid helper call proves value
     numbering stays aligned (helper call still succeeds).
   - Indirect call: entry loads/uses a local/global non-function value ID as callee (or calls a
     function pointer constant/non-function global) -> `UnsupportedDxil` indirect/non-function
     category; short call record missing callee -> `Malformed`.
10. **Unsupported signatures/types/varargs/multi-return:**
    - Function type with `vararg=1` (call and/or reachable defined helper) -> `UnsupportedDxil`
      varargs category.
    - Call arg count mismatch, param/ret type mismatch, explicit fnty mismatch -> explicit
      `UnsupportedDxil`/`Malformed`; vector/array/metadata pointer signature -> `UnsupportedDxil`.
    - Multi-return helper returning aggregate/pointer/vector -> `UnsupportedDxil` non-scalar
      multi-return category; single-return aggregate/pointer/handle helper where downstream ops are
      supported -> succeeds (or fails explicitly at the actual unsupported op, never miscompiles).
    - Entry with parameters/non-void/vararg return -> explicit refusal.
11. **Malformed/truncated parser and instruction refusals:** module with function block but no
    matching defined record (extra block), defined record with missing function block, truncated
    function block/record, `MODULE_CODE_PURGEVALS`, unsupported instruction records (alloca/switch/
    vector element/atomic/invoke) -> `Malformed`/`UnsupportedDxil` (or existing switch error),
    never panic; `dxil_malformed_and_truncated_inputs_never_panic` behavior preserved.
12. **Existing fixtures/tests unchanged:** do not modify checked-in `tests/fixtures/` files or
    existing DXIL tests; run `cargo test -p nyxia-d3d12 --test dxil_tests` as part of workspace
    test; all existing synthetic/DXC-shaped fixtures (`tri_vs_6_0`, `tri_ps_6_0`, `fill_cs_6_0`,
    `branch_loop_cs_6_0`, `branch_ps_6_0`, `tex_sample_ps_6_0`, `tex_rw_cs_6_0`,
    `sm66_heap_cs_6_6`, `wave_tgsm_atomic_cs_6_0`) and existing tests remain green on all targets.
    Add one cache-path assertion using a multi-function DXBC through `ShaderCache` (miss then hit,
    same SPIR-V) to confirm cache key uses unchanged raw bytes/root signature; `shader.rs`
    untouched.
13. **Privacy/static diagnostics:** assert each new refusal error matches the intended enum
    variant and its `to_string()`/static message is a fixed category with no synthetic helper names
    or fixture bytes present (e.g., error text does not contain any function name from the
    synthetic module). No trace/env/child-process tests needed because no trace changes.

## 8. File-touch matrix and implementation order

| File | Planned change |
|---|---|
| `designs/dxil-function-calls-plan.md` | This plan only. Author may append a privacy-safe post-implementation addendum (gate categories, probe categories only; no raw logs, addresses, names, machine paths, session IDs, or pinned test counts). |
| `crates/nyxia-d3d12/src/dxil.rs` | Extend `LlvmType::Function` (ret/params/vararg), `LlvmInst::Ret(Option<usize>)`, `LlvmFunction` (`name`, `ty_id`, `is_proto`, `val_id`, `blocks`, `val_types`, `consts`), `DxilModule` (all functions/aliases/value names/`global_value_count`/entry selection methods); fix parser function-block association/name scoping/short-record errors/instruction refusal/`Ret` decode/alias+purgevals handling; add call classification/signature validation/cycle detection/bounded IR inliner and integrate into `compile_dxil_to_spirv_with_container`/`emit_dxil_spirv`; update defensive non-`dx.op` call and `Ret` emitter arms; optional internal `#[cfg(test)]` parser unit tests. No changes to root/resource lowering logic semantics. |
| `crates/nyxia-d3d12/tests/dxil_calls_tests.rs` (new) | Self-contained synthetic LLVM 3.7 bitcode builder (`BitWriter`/module/function/body helpers) and full all-target test matrix in Section 7.2: direct/void/nested/control-flow/phi/loop/multiple calls, helper dx.op resource handles/buffer ops, pointer/GEP params, constant args, recursion/undefined/alias/indirect/vararg/signature/multi-return/unsupported refusal cases, malformed parser cases, optional `spirv-val`, error privacy assertions. |

No-touch list (verified not needing edits): `crates/nyxia-d3d12/src/dxbc.rs`, `shader.rs`,
`root_sig.rs`, `device.rs`, `device_stubs.rs`, `xbox_device.rs`, `trace.rs`, `pipeline.rs`, `com.rs`,
`types.rs`, `resource.rs`, `lib.rs`, `exports.rs`, all existing tests/fixtures
(`tests/dxil_tests.rs` and `tests/fixtures/**` remain unchanged; existing tests stay green), all
other workspace crates (`nyxia-vfs`, `nyxia-pack`, `nyxia-os`, `nyxia-hle`, `nyxia-app` except
running release smoke), Gantry crates, `Cargo.toml`, `Cargo.lock`, `AGENTS.md`, `README.md`,
`THIRD_PARTY.md`, `tools/**`, prior design plans.

Implementation order:

1. Parser/module-model changes (Section 3): type/Ret/function structs, function-block matching,
   module-scope symtab, alias/purgevals, explicit instruction/record errors, entry selection
   methods; update existing emitter pattern matches (`Ret`, `module.entry_func`) minimally and run
   existing `dxil_tests` early to confirm single-function/fixture behavior preserved.
2. Call classification/refusals and cycle/signature validation (Sections 4, 5.2).
3. IR inliner worklist, block split/phi predecessor rewrite, clone/remap constants/instructions,
   return binding, budget (Sections 5.3-5.5); integrate at `compile_dxil_to_spirv_with_container`
   / `emit_dxil_spirv` boundary before usage scan.
4. Optional parser unit tests + new `tests/dxil_calls_tests.rs` multi-function builder and full
   matrix; add cache-path assertion; run all-target `cargo check`/tests.
5. Full local verification gate under locks (Section 9); privacy scans; update plan addendum if
   Author chooses (privacy-safe categories only).
6. Open PR with `Refs #187` (not auto-close) and privacy-safe evidence; coordinator merges and
   cleans worktree/branch; post-merge probe per Section 10 before closing #187/#185.

## 9. Verification gate, machine locks, and privacy plan

The 0-CPU Planner ran no builds/tests/GPU probes/locks and wrote only this plan. The Author runs
the full gate on the final implementation head from the dedicated worktree using the MSVC Rust
toolchain only and the shared workspace Cargo target cache configured through
`CARGO_TARGET_DIR` (shared target directory, not a new per-worktree multi-GiB `target/`). Acquire
`cpu-heavy.lock` atomically (exclusive `mkdir`/exclusive creation) before any local `cargo fmt
--check`, `cargo doc`, `cargo check`, `cargo test`, or `cargo build`; release in `finally`.
Acquire `heavy.lock` atomically before the GPU release smoke run or any live probe (one GPU
process at a time) and release in `finally`; hold both if a cargo command launches the GPU process.
PowerShell 5.1 has no `&&`/`||`: issue one command per line, check `$LASTEXITCODE`/`$?`, fail on
nonzero. Do not run `cargo fmt --all` to rewrite untouched files; `cargo fmt --all -- --check` is
the gate and only changed Rust files may be formatted if needed. Set
`VK_LOADER_LAYERS_DISABLE=~implicit~` for validation/smoke if implicit Vulkan layers interfere
with `VK_LAYER_KHRONOS_validation`.

Commands (cargo commands under `cpu-heavy.lock`; smoke under `heavy.lock`, plus `cpu-heavy.lock`
if cargo launches the GPU process):

```powershell
cargo fmt --all -- --check
$env:RUSTDOCFLAGS = '-D warnings'
cargo doc --workspace --no-deps --locked
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
# If documented pre-existing local parallel-test races/flakes appear, rerun in documented
# serial/serial-thread mode (e.g. RUST_TEST_THREADS=1 or 2) under the lock; do not edit test code
# to work around pre-existing flakes; report only flake categories in the PR body.
cargo build --release -p nyxia-app --locked
# Under heavy.lock (and cpu-heavy.lock if cargo launches the GPU process):
$env:VK_LOADER_LAYERS_DISABLE = '~implicit~'
cargo run --release -p nyxia-app --locked -- --smoke --device 0 --validation
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

Expected: every command exits 0; fmt/doc/check all-target tests green (including existing DXIL
fixtures and new multi-function tests, all-target Linux+Windows CI expectation); release smoke
with `--device 0 --validation` reports `validation_errors=0`; privacy self-test passes 23/23 and
repository scan reports `RESULT PASS` / `0 hit(s)`. Ensure the plan, source change, and new test
file are present for the final scan and leave no scratch logs/temp artifacts in the repository;
release both locks in `finally`. Never pin exact workspace test counts in tracked docs, plans,
AGENTS, or README; record live test counts only in the PR description/release notes. No title
names/identifiers, raw logs, addresses/RVAs, module names, machine paths, or session IDs in
tracked files, commits, issues, or PR text. Also verify the checked-in fixture set remains
unchanged by `git diff --stat` (only the expected files touched).

## 10. Post-merge privacy-safe live probe plan and issue/PR handling

PR handling: because #187/#185 must stay open until post-merge live verification, the PR body
references **`Refs #187`** (not `Closes #187`/auto-close) and includes the repository-required
privacy-safe evidence lines (`Demo:`, `Visual: N/A`, `Reuses:`, `Removes:`), local gate results
(including `validation_errors=0`, privacy self-test/scan), and live test counts only there. No
slot-62 success/clearance claim is made in the PR or plan addendum before the post-merge probe.

After the slice is squash-merged and its worktree/branch cleaned up:

1. Check out merged `main` cleanly and build a debug `nyxia-app` under `cpu-heavy.lock` with the
   MSVC toolchain and shared `CARGO_TARGET_DIR`; no scratch instrumentation or modified source in
   the committed tree.
2. Under `heavy.lock` (one GPU process at a time, `VK_LOADER_LAYERS_DISABLE=~implicit~` as
   needed), run the clean live local-user-supplied scratch `--boot-probe --stage entry` probe.
   Keep raw stdout/stderr only in fresh private OS temp files outside the repository; never paste
   raw logs, pointers/addresses, module names/RVAs, title/archive identifiers, machine paths,
   session IDs, or guest memory into repository files, issues, commits, or PR text.
3. Read and report only privacy-safe categories:
   - whether the slot-62 `CreateComputePipelineStateX` handler trace appears with
     `extensions={count=0, ptr=null}`, valid root signature/compute descriptor/output presence,
     and `hr=0x00000000 (S_OK)`, and whether a host compute pipeline was created;
   - whether the prior `E_FAIL` -> shader translation rejection (`non-dx.op function call in
     DXIL`) -> C++ throw -> guest `BREAKPOINT` chain clears when slot 62 succeeds;
   - validation errors summary and zero host/external VEH faults / zero guest `ACCESS_VIOLATION`
     expected (if any host fault/AV/timeout regression appears: stop and investigate/fix, do not
     claim advancement);
   - if slot 62 still fails or a new boundary appears, record only the public API/slot/HRESULT
     category or static failure category (never shader bytes/names/raw logs) and keep #187/#185
     open or file a focused follow-up as appropriate.
4. Close #187 and #185 only after that post-merge clean probe verifies slot-62 success (and the
   prior throw/BREAKPOINT chain clears). If slot 62 succeeds and the guest advances to a further
   unrelated public API/slot/breakpoint, record that next boundary category as a new follow-up
   slice without expanding this PR.

## 11. Risks, open notes, and deferred items

- **Guest shader language subset after calls:** The guest shader may use additional constructs
  beyond the supported subset (e.g., `alloca`, vector/element ops, switch, `sret`/`byval`
  parameters, multi-return aggregate/pointer helpers, complex pointer GEPs, or unstructured loops).
  Those will now produce explicit `UnsupportedDxil`/`Malformed` errors instead of the generic
  non-`dx.op` call error; if the post-merge probe still fails on such a category, treat it as a
  focused translator follow-up rather than weakening soundness or adding title-specific behavior.
  Do not guess guest shader instruction usage beyond the privacy-safe error category.
- **Inlining tradeoffs:** IR-level inlining avoids a new SPIR-V function ABI for `DxilVal`
  aggregates/handles/pointers and reuses proven single-function CFG/phi emission, but may grow code
  size (bounded by the static expansion budget) and refuses non-scalar multi-return helpers. A
  future slice could add real SPIR-V function emission only with a deliberately designed ABI and
  handle/resource parameter model.
- **Parser record coverage:** Tightening unknown result-producing instruction records to explicit
  errors is a soundness improvement; author should verify all existing checked-in DXC-shaped
  fixtures contain only handled or harmless debug records. Existing GLOBALVAR/LOAD/STORE record
  decoding quirks are intentionally preserved to avoid regressing fixtures; synthetic pointer/GEP
  tests must follow the parser's accepted layout and use the existing fixture tests as the
  regression oracle.
- **Entry-point metadata:** Entry selection preserves `dx.entryPoints` then first defined non-proto
  fallback; if a future DXIL module uses unusual entry metadata shapes, keep explicit
  `Malformed`/`UnsupportedDxil` rather than guessing.
- **Post-merge probe uncertainty:** Slot-62 success is not assumed; the first live boundary after
  DXIL translation may be a different public API/slot. No Gantry/app/HLE changes or extension
  parsing are in scope, and no advancement is claimed before the clean post-merge probe.
- This plan is the only Planner artifact; no code or existing files were modified.

## Addendum (Author, privacy-safe)

- Implemented the planned parser retention/refusal fixes and bounded LLVM-IR-level inlining of direct in-module helper calls before the existing single-function SPIR-V emitter, with explicit static `UnsupportedDxil`/`Malformed` refusals and unchanged single-function fast path.
- Added hand-built synthetic multi-function LLVM 3.7 bitcode integration tests and internal parser/inliner unit tests covering: direct/void/nested/diamond/multiple call sites; scalar, float, bool, aggregate, pointer, and handle parameters/returns; helper control flow, phis, loops, multiple return blocks, and zero-return/unreachable paths; helper `dx.op` intrinsics and resource handles; pointer/GEP parameters and nested-GEP refusal; recursion/undefined/defined-intrinsic/alias/indirect/varargs/signature/unsupported-type/multi-return refusals; malformed/truncated records and unsupported instruction records; module-scope value-name isolation; side-effect order/multiplicity; expansion-budget checks; bounded cyclic type checks; iterative deep-chain handling; and shader-cache miss/hit parity.
- Inlining remains semantics-preserving IR expansion only. Exposing additional constant-folding/DCE opportunities after inlining is a future optimization and was not added in this slice.
- Live verification of the slot-62 boundary remains deferred to the coordinator's post-merge clean-room probe; no clearance or advancement is claimed here.
