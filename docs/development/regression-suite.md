# Nyxia Runtime Regression Suite

`tools/regression.py` is the unified, Python 3 stdlib-only entrypoint for Nyxia's
runtime regression infrastructure. It works under isolated mode (`python3 -I`)
with zero third-party dependencies and emits RFC 8259 JSON, Markdown, and
self-contained HTML reports.

## Command Tree

```bash
# Run the full offline stdlib self-test suite
python3 -I tools/regression.py --self-test

# Manage immutable baselines (stored outside any git working tree)
python3 -I tools/regression.py baseline register --id <ID> --capture <DIR> --manifest <PATH>
python3 -I tools/regression.py baseline list --manifest <PATH> [--json]
python3 -I tools/regression.py baseline show --id <ID> --manifest <PATH> [--json]
python3 -I tools/regression.py baseline verify [--id <ID>] --manifest <PATH> [--json]

# Compare a candidate capture against a registered baseline, directory, or standalone
python3 -I tools/regression.py compare --baseline <ID> --manifest <PATH> --candidate-dir <DIR> \
  [--domains visual,correctness,perf,memory] [--out-json <PATH>] [--out-md <PATH>] [--out-html <PATH>]
python3 -I tools/regression.py compare --baseline-dir <DIR> --candidate-dir <DIR> [--fail-on-warn] [--strict]
python3 -I tools/regression.py compare --standalone --candidate-dir <DIR>

# Execute regression modes
python3 -I tools/regression.py run --mode synthetic [--out-dir <DIR>]
python3 -I tools/regression.py run --mode cpu [--capture-dir <DIR>]
python3 -I tools/regression.py run --mode archive --capture-dir <DIR> [--baseline <ID> --manifest <PATH>]
python3 -I tools/regression.py run --mode supervised-local --config <JSON> --dry-run
python3 -I tools/regression.py run --mode supervised-local --config <JSON> --approve-local-run

# Automate local commit/dependency bisection
python3 -I tools/regression.py bisect --repo <PATH> --good <REV> --bad <REV> --dry-run

# Re-render Markdown/HTML/JSON reports from an existing ComparisonReport JSON
python3 -I tools/regression.py report --input <COMPARISON_JSON> \
  [--out-md <PATH>] [--out-html <PATH>] [--out-json <PATH>] [--privacy-mode sanitized|local]
```

## Verdict Precedence & Exit Codes

Multiple checks combine using strict highest-severity precedence:

| Verdict | Precedence | Meaning | CLI Exit Code |
| --- | ---: | --- | ---: |
| `BUILD_ERROR` | 6 | Missing binary/config, lock busy, approval denied, or setup failure | `2` |
| `FAIL` | 5 | Confirmed regression, fault, validation error, or corrupt artifact | `1` |
| `INCONCLUSIVE` | 4 | Incomplete/truncated capture, timeout, or incompatible regime | `3` (`1` with `--strict`) |
| `UNKNOWN` | 3 | Unavailable metric/baseline/artifact or dry-run plan | `3` (`1` with `--strict`, `0` on `--dry-run`) |
| `WARN` | 2 | Soft warning budget exceeded without hard failure | `0` (`1` with `--fail-on-warn`) |
| `PASS` | 1 | All evaluated checks satisfied their thresholds | `0` |

Missing, empty, or unreadable evidence **never** produces `PASS`.

## Module Architecture

- `tools/regression/contracts.py` — canonical schemas (`schema_version: 1`), verdict precedence, exit codes, atomic JSON writer, and path redaction.
- `tools/regression/bundle.py` — read-only capture loader (`summary.json`, `frame_inspect.json`, `bench_report.json`, `stderr.log`, PNG exports) and completeness checks.
- `tools/regression/baselines.py` — immutable baseline registry with SHA-256 verification and outside-git guards.
- `tools/regression/visual.py` — semantic target matching and calibrated RGB visual detectors (reusing `tools/visual_check.py`).
- `tools/regression/correctness.py` — GPU fault classification, RT BVH, ShadowArena, VA, skip-counter, and log-integrity checks.
- `tools/regression/perf.py` — regime separation, startup/frame-time percentiles, PSO lead-time, cache hit-rate, and memory checks.
- `tools/regression/bisect.py` — worktree- and cache-isolated binary-search regression bisector.
- `tools/regression/runner.py` — unified compare API, atomic GPU lock, isolated env setup, and streaming stop-on-fault monitor.
- `tools/regression/report.py` — sanitized Markdown and XSS-safe single-file HTML report renderer.
- `tools/regression/cli.py` — unified `argparse` entrypoint.

## Outside-Git Baseline Policy

- Baseline manifests and non-fixture captures must reside **outside** any git working tree.
- `baseline register` rejects paths inside git unless `--allow-synthetic-in-repo` is explicitly passed for public synthetic fixtures.
- Overwriting an existing baseline ID is refused unless **both** `--force` and `--approve-baseline` are supplied, preserving an append-only audit trail.
- Manifest lookup uses `--manifest` or `$NYXIA_REGRESSION_MANIFEST`.

## Supervised-Local Safety Rules

`run --mode supervised-local` enforces these invariants:

1. **Explicit approval required:** refuses with `BUILD_ERROR` (exit `2`) unless `--approve-local-run` is passed (or `--dry-run` is used to inspect the plan without spawning).
2. **Exclusive atomic lock:** acquires the lock file via `O_CREAT | O_EXCL | O_WRONLY` and always releases it in `finally`.
3. **Clean env isolation:** sets `VK_LOADER_LAYERS_DISABLE=~implicit~`, strips stale `NYXIA_TRACE_*`, `NYXIA_FRAME_INSPECT_*`, and `NYXIA_UPLOAD_FORCE_FULL_FLUSH`, and configures native milestone triggers with `NYXIA_FRAME_INSPECT_EXIT_AFTER_CAPTURE=1`.
4. **Stop-on-fault monitoring:** tails `stderr.log` continuously and terminates immediately (bounded graceful terminate, then kill) on `[vk-fault]`, `DeviceLost` before `frame_inspect action=done`, non-zero overshoot writes, or repeated non-watchdog `worker_fault_recovery` events.
5. **Zero auto-retry:** a failing, stopped, or timed-out run records its exact verdict (`FAIL` or `INCONCLUSIVE`) and exits immediately.
6. **External configuration only:** executable, ROM, save, and cache paths come solely from `--config <JSON>` or environment variables—never hardcoded in repository files.

## Permanent Development Workflow Rules

- **CPU-only checks on PRs:** run `python3 -I tools/regression.py --self-test` and `python3 -I tools/privacy_scan.py .` (`0 hit(s)` required). Never require GPU hardware in public CI.
- **Archived-artifact tests before diagnostic changes:** validate analyzer or threshold changes against existing archived captures using `compare` or `run --mode archive` before running live GPU captures.
- **Explicit baseline promotion approval:** promote or replace a baseline only with explicit approval (`--force --approve-baseline`) and documented audit notes.
- **Missing evidence is `UNKNOWN` / `INCONCLUSIVE`:** never coerce missing telemetry, truncated logs, or skipped captures into `PASS`.
- **Privacy by default:** reports default to `privacy_mode="sanitized"`, stripping host absolute paths and sensitive stderr excerpts. Use `--local-paths` only for private local inspection.
