# Testing, CI, GUI & Release Learnings

Verified against `main` (`.github/workflows/`, `tools/`, `crates/nyxia-app/`, `crates/nyxia-os/`). Update this file when CI jobs, visual gates, global test locks, or release conventions change.

## CI Jobs & Known Coverage Gaps

- **No clippy job in CI.** CI runs `rustfmt`, `rustdoc` (`RUSTDOCFLAGS="-D warnings"`), `cargo check --all-targets`, `cargo test`, `linux-lavapipe`, and `privacy`. `cargo check`/`test` allow warnings; filter warnings to changed files before attributing pre-existing ones.
- **`windows-check` only aggregates.** The work runs in parallel in `windows-tests` and `windows-visual`. Branch protection requires the `windows-check` name, so keep that job and list any new Windows job in its `needs`. Only `main` writes build caches; PR runs restore the latest matching one.
- **No `spirv-tools` in CI.** See [shaders.md](shaders.md#spir-v-validation) — `spirv-val` runs only if installed locally.
- **`linux-lavapipe` ignored tests filter.** Only `--test vk_bridge_e2e -- --ignored` runs under Lavapipe in CI. Any new `#[ignore]` GPU test in another binary (e.g. `dxil_*_tests.rs`) will not execute in CI unless added explicitly to `.github/workflows/ci.yml`.
- **Windows-only dead-code warnings on Linux.** Helpers such as `CREATE_NO_WINDOW_FLAG` (`updater.rs`) and winmm helpers in `nyxia-os` audio warn as unused on Linux; verify them via `windows-check` rather than deleting or suppressing prematurely.
- **No macOS CI job.** Cross-check `nyxia-os` with `rustup target add aarch64-apple-darwin` + `cargo check -p nyxia-os --all-targets --locked --target aarch64-apple-darwin`. For `nyxia-hle`, darwin builds fail in `zstd-sys` C compilation on Linux (`cc` rejects `-arch`); check macOS-only asm/cfg arms with standalone `rustc --target x86_64-apple-darwin --emit obj`.
- **`rfd` Linux portal dependency.** With `default-features = false`, `rfd` panics at build time on Linux if `xdg-portal` is enabled without `async-std` or `tokio`, even when Windows builds pass. Keep `["xdg-portal", "async-std"]` in `Cargo.toml`.

## Test Invocation & Process-Global State

- **`cargo test` filter syntax.** Only one `TESTNAME` goes before `--`; pass multiple filters after `--` (e.g. `cargo test -p nyxia-d3d12 --lib -- <filters>...`). `nyxia-app` is bin-only — use `--bin nyxia-app`, not `--lib`.
- **Vulkan-less sandboxes.** Full `nyxia-app` tests fail `boot_cli` entry-timeout tests (`Vulkan unavailable`) unrelated to diffs; scope with name filters (e.g. `dxil_scan_cli`, `cli_`) when no GPU/ICD is available.
- **COM `Release` on Linux.** Capture `AddRef`/`Release` fn pointers before the final `Release`. Re-reading the vtable through the raw pointer after refcount reaches 0 aborts on Linux (freed memory overwritten) even if it passes on Windows.
- **Process-global test state (reproduce flakes solo first):**
  - `GPU_MILESTONE_TEST_LOCK` (`device.rs`) is held by milestone-asserting tests; races come from incrementing tests that omit the lock.
  - Recent-HLE-calls ring and GPU milestone counters are shared across parallel tests (boot-probe timeout tests can flake in a group yet pass solo).
  - GDK globals (`RUNTIME_INIT_REFS`, `TASK_QUEUES`, `PROCESS_TASK_QUEUE`, `ERROR_REPORTING`) are process-wide; restore state cleanly in tests that mutate them.
  - `OnceLock` env vars (`NYXIA_TRACE_D3D12`, `NYXIA_MAX_SPIRV_WORDS`, `NYXIA_UPLOAD_FORCE_FULL_FLUSH`) and `nobc_fssm.rs` diagnostic dedupers cannot be reset mid-process; test pure helpers or spawn a child process.
- **`session_host.rs` mock IDs.** `CountingMockHost` returns the same handle ID on every create; lifecycle-counting tests need sequenced IDs and a failure flag.

## Visual Regression Gate & `nyxia-app` GUI / Bench

- **`tools/visual_check.py` has no non-blank check.** It validates PNG decoding, dimensions, and per-channel/mean delta against the committed golden only. A solid-color frame passes whenever the golden is the same solid color; check non-blank/luma invariants separately.
- **Headless showcase determinism.** `NyxiaApp::new_showcase` must stay inert (background/network startup belongs in `new_live` only) and use fixed placeholders for volatile strings (SHA, OS/arch) so `ui_*` goldens do not churn.
- **Headless showcase theme assertions.** `headless_png.rs` parametrizes `bg_canvas` and dark/light mean-luma thresholds via `ThemeId` (both `EmeraldDark` and `EmeraldLight` are tested), and asserts `emerald_pixels` counts. Updating palette hues requires updating those assertions too.
- **Settings tab scroll fold.** The `1120x680` `ui_settings.png` golden ends inside the GPU card; cards appended below it sit below the fold and are absent from the golden capture.
- **`arboard` is already a direct dependency.** `Cargo.toml` declares `arboard` and enables `eframe`'s `clipboard` feature — do not add a second clipboard crate.
- **Upscaler routing caveat.** `FidelityFxUpscaler::upscale` routes to clean-room fallbacks regardless of SDK presence/probe status; never attribute behavior/timing to a loaded FidelityFX library without checking `upscale.rs`.
- **`temporal` bench algorithm depends on caller.** CLI bench hardcodes `BuiltInTemporal`, UI bench uses the selected backend, and `fsr4-fg` uses `Fsr4TemporalUpscaler` directly.
- **Bench shaders bypass `nyxia-d3d12` COM.** `create_page_pipeline` (`bench.rs`) calls `compile_dxil_to_spirv` directly and builds Gantry `RootParameter`s by hand — wire new binding kinds manually there. Most bench shaders are procedural (`build_bench_*`); the SM 6.6 page embeds `crates/nyxia-app/shaders/dxil_sm66_bench.dxil` via `include_bytes!` with no build/CI `.hlsl` recompilation.
- **Post-shutdown boot-probe snapshots.** `SessionHostShutdownGuard::shutdown_now` moves the host out of the guard; capture post-shutdown metrics via a retained `Arc` or out-param before/at shutdown.

## Memory Ledger (`#1155`)

- **Run with `NYXIA_MEM_LEDGER=1`.** `--launch` and `--boot-probe` sessions print one `[nyxia-mem]` stderr line every 2 s (flushed, so a killed run keeps its data) and add `memory_ledger` (final sample and the sample at peak private bytes) to `summary.json`. Unset, there is no thread and no walk. Zero values are omitted from the line but present in the summary.
- **Reading it.** `*_estimated_*` texture figures are format/extent estimates, not driver allocations. `unexplained_mb` subtracts only the commit-counted categories listed on `unexplained` in `crates/nyxia-app/src/mem_ledger/fields.rs`; imported guest memory, section views, `ShadowArena` chunks and the `inline_tex_*`/`res_tex_*` walks are breakdowns of memory already counted or not private, so never add them to it.
- **Object and overlap fields (`#1158`).** `host_image_view_count` is views still alive on the host (`destroy_texture` releases a texture's views with it); `xbox_inline_*_view_count`, `resource_child_view_count` and `desc_token_*` break down the shader views and their tokens (the rest are RTV/DSV and internal views). `pending_free_*`, `inline_tex_retired_*` and `staging_*` are subsets of the host buffer and texture totals; `shader_cache_raw_in_resolved_spirv_bytes` is a subset of `resolved_spirv_bytes`. Each overlapping inline entry counts once, in the order `inline_tex_same_va`, `_inside` (wholly within an earlier range), `_partial` (another range crosses an end), `_container` (only holds others). The `same_va_differs_*` counts are not exclusive. `inline_tex_unreadable_*` is a point-in-time page query; the guest bytes are never read.
- **Late-write queue fields (`#1157`, `NYXIA_RT_DIAG_VALIDATE=1` `loop3_diag` lines).** `inflight_*` is submitted but incomplete timeline tickets over all queues; `cpu_pending_*` is completion-worker items that still write guest or mapped memory; `min_inflight` is the lowest ticket count seen at record, at any later `ExecuteCommandLists`, and at the owner submit. The CPU filled the buffer if `src=cpu_shadow` and it stayed mapped (GPU writes do not reach the shadow; after `Unmap` the rescan reads the host buffer), or if `submits_after=1`, `inflight_at_record=0` and `cpu_pending_at_record=0` (no GPU work or worker copy was outstanding, and nothing was submitted in between). Inconclusive otherwise: work in flight at record, or submitted before the owner, may have written it, and `inflight_at_owner_submit=0` or `min_inflight=0` only says that work had finished, not who wrote. `unknown` means a value could not be read without waiting (or a queue failed); `na` means the list was never submitted. Samples are not atomic across queues, can miss a submission racing the record, and ignore non-queue submissions (staging uploads).
- **Testing counters.** Production totals are process-global or per device; balance tests use their own instances (`BlobLedger`, `BaselineCounters`, `ResourceTextureLedger`, a per-context `GuestMemoryLedger`, a static `SectionLedger`). Do not assert deltas on the process-wide ones.

## Releases & Portable Archives

- **Release tags do not bump `Cargo.toml`.** `.github/workflows/release.yml` injects the git tag via `NYXIA_RELEASE_TAG`. Tag releases directly without editing `[workspace.package] version` unless policy changes.
- **Asymmetric portable archives.** The Windows `.zip` ships flat files, while the Linux `.tar.gz` nests files under a top-level `nyxia-<tag>-linux-x86_64/` directory. `locate_package_root` (`updater.rs`) checks the extraction root and one nested directory level; preserve that handling for archive changes.
- **Gantry pin check before release.** Follow [gantry.md](gantry.md#inspecting--updating-the-pin) to confirm the pinned commit matches expectations (annotated tags dereference with `^{}`).
