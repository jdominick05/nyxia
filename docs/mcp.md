# `nyxia-mcp` — Local Run Inspector (MCP Server)

`nyxia-mcp` is a standalone, read-only development tool that serves diagnostics
from finished and running Nyxia runs over the Model Context Protocol (MCP,
specification revision `2025-11-25`, newline-delimited JSON-RPC 2.0 on `stdio`).

It is **not** shipped in Nyxia release archives and no other workspace crate
depends on it.

## Purpose

Debugging emulator sessions by searching multi-hundred-kilobyte `stderr.log`
files by hand is slow and error-prone. For example, a `DeviceLost` line emitted
after `"Guest faulted"` comes from a closed `SessionHostGpu` wrapper refusing
trailing calls, not from a GPU crash.

`nyxia-mcp` exposes focused, bounded inspection tools so a developer or an MCP
client can query run outcomes, slow frames, skipped work, guest faults, memory
courses, log slices, screenshots, run diffs, and shader container chunks without
pulling entire raw logs into context.

## Starting the Server

Build and run from the repository root, pointing `--runs` at a folder that holds
one subfolder per run (`stderr.log`, `summary.json`, `mem.csv`, `*.png`, and
optional shader containers):

```bash
cargo run --release -p nyxia-mcp -- --runs /path/to/runs
```

Or invoke the built binary directly:

```bash
./target/release/nyxia-mcp --runs /path/to/runs
```

Protocol messages are written exclusively to `stdout` (one JSON-RPC 2.0 object
per line). Diagnostic messages from `nyxia-mcp` itself go to `stderr`.

## Registering in an MCP Client

Most MCP clients register local `stdio` servers with a command and argument list
in their configuration file:

```json
{
  "mcpServers": {
    "nyxia-runs": {
      "command": "/path/to/nyxia-mcp",
      "args": ["--runs", "/path/to/runs"]
    }
  }
}
```

Replace `/path/to/nyxia-mcp` with the path to the compiled binary (or use
`cargo` with `["run", "--quiet", "--release", "-p", "nyxia-mcp", "--", "--runs", "/path/to/runs"]`)
and `/path/to/runs` with your local runs directory.

## Available Tools

| Tool | Summary |
|---|---|
| `runs` | List run subfolders with modified time, duration, state (`running` / `ended`), and last frame. |
| `overview` | One-page summary: frames, longest frames, verdict, warnings by kind, pipeline/shader store counters, memory/VRAM peaks, lowest available system RAM, faults, and skips (including recorded skips without a log row). |
| `verdict` | Ordered causal classification (`graphics_fault`, `guest_fault_main_thread`, `guest_fault_other_thread`, `guest_watchdog`, `asked_to_close`, `still_running`, `unknown`) with proving log lines and separate `remarks` (with time) for any guest hang watchdog from which the run recovered and continued. |
| `frames` | Filter `[nyxia-frame]` (and `[nyxia-frame-gpu]`) times by frame range or millisecond threshold, sorted by `frame` or `ms_desc` / `longest`, with full cost breakdown. |
| `skips` | Skipped draws and dispatches from `[nyxia-skip]` and `summary.json`, grouped by reason and shader hash, including how many recorded skips have no reason row in the log. |
| `faults` | Guest faults from `[nyxia-veh]` and `worker_fault_recovery` with registers, `ms_since_present`, memory inspection, and nearby `[nyxia-mem]` / `[nyxia-xmem]` notes. |
| `memory` | Process RAM/commit, available system RAM/commit, and VRAM time series from `mem.csv` (both `t,private,ws,avail_ram,commit_free` byte format and explicit unit-suffixed format), `[nyxia-mem]`, or `summary.json`, downsampled to a requested point count while preserving peaks. |
| `log` | Streaming search over `stderr.log` with plain text or `*`/`?` wildcards, tag filter, 1-based line range, and context lines. |
| `compare` | Side-by-side diff of two runs reporting only metrics and outcomes that clearly differ. |
| `picture` | List the newest run PNGs (default 12) reading header dimensions by default (or decoding mean brightness and black-frame flags when `brightness: true`), or return one PNG as MCP `image` content (scaled down on request). |
| `shader` | Report chunk names and byte sizes of a shader container (`DXBC`, `NYXS`, `XBCH`, `FSSM`, or `NYXCAP`) inside the runs folder without translating it. |

## What `nyxia-mcp` Never Does

- **No network access:** never opens sockets, listens on ports, or contacts external hosts.
- **No file writes:** strictly read-only; never creates, modifies, renames, or deletes files.
- **No run control:** never launches, pauses, signals, or terminates Nyxia or any other process.
- **No escape outside `--runs`:** every run name, relative path, and symbolic link is resolved and verified to stay inside the configured `--runs` directory.

## Privacy of Run Data

Logs (`stderr.log`), summaries, memory traces (`mem.csv`), captured screenshots
(`*.png`), and shader containers inside your `--runs` folder are your own local
data and may contain title artwork, shader payloads, addresses, or environment
details. **Do not commit or publish run logs, pictures, or shader files** to
public repositories, issue trackers, or pull requests.
