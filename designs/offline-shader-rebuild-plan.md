# Offline shader cache rebuild

Goal: after one launch with capture on, a later translator or Gantry change can be checked against
every captured shader, and the `.spvcache` rebuilt, on the CPU alone.

## Capture

`NYXIA_SHADER_CAPTURE_DIR=<private directory>` turns capture on. Unset or empty: off, and the only
cost is one `Option` test per translation request and pipeline creation. A directory inside a git
working tree is refused, because captured inputs are title data.

It hooks the single funnel every translation passes, `ShaderCache::get_or_compile_with_translator`,
before the cache lookup, so cache hits are captured like misses; and pipeline creation, so shaders
of pipelines that are never translated are kept too. None of it is in `TRANSLATOR_FILES`: capture
changes no fingerprint, cache key or cache format.

### What enters a cache key

| Input | Where it is kept |
| --- | --- |
| Raw shader bytes (DXBC, DXIL, NOBC, NYXS, SPIR-V) | blob record |
| Stage | input record |
| Root-signature parameters and static samplers | input record |
| `ShaderCompileOptions`, all eight fields (sampler table, inline sampler base, parameter widths, BVH software guest VA, BVH stub, BVH float mode, BVH telemetry, f32 denormal mode) | input record |
| `NYXIA_FORCE_BVH_STUB` of the process | input record |
| Word budget (decides compiled or over budget) | input record |
| Translator fingerprint and BVH epoch of the capturing build | segment header |

Host float features and the BVH float, denormal and telemetry environment variables reach the
translator only through `ShaderCompileOptions`. Rewrites applied per pipeline after the cache
lookup (VA tables and similar) are not part of a key.

### Format

One append-only segment per process, `capture-*.nyxcap`: a 52-byte header (magic `NYXCAP`, format
version, fingerprint, epochs) and records `NREC`, kind, length, BLAKE3 of kind, length and payload,
payload. Kinds: blob (zstd), input, pipeline (root signature and stage digests), writer statistics,
refusal (reason text, including the code offset, or the over-budget word count). Readers skip
unknown kinds and damaged records; a torn tail costs only the record being written.

### Threading and limits

A request for an already captured input costs one set lookup. A new input is copied once into a
queue bounded at 256 MiB and 65536 messages, and no guest or render thread waits for the disk. A
background thread compresses and writes. A request that does not fit is dropped, counted and
retried on the next request. Creating a pipeline that is new to the registry also hashes each of
its stages once. The directory is capped at 4 GiB. Refused inputs (no usable translation) take
their own lane: written first, never dropped by the queue or the disk limit, and retried by the
writer when a write fails. A pipeline record is written only once every shader of it is on disk.

Statistics records exceed the disk limit so that losses stay visible: at most one every five
seconds with the counters alone, and the list of missing keys only at a flush or close.

At exit the writer drains the queue, however long that takes while it makes progress (giving up
after 60 s without any), then re-reads the directory to check that every pipeline and refusal has
its bytes. The last line says so:

```text
[nyxia-shader-capture] final complete=yes requests=N unique_inputs=N refused_with_bytes=N
missing_bytes=0 dropped=N bytes_on_disk=N (...)
```

`unique_inputs`, `refused_with_bytes` and `bytes_on_disk` describe the whole directory; the other
counts this process. `dropped` counts every drop and failed write, including ones a later attempt
made up for; `missing_bytes` and `complete` are what decide whether the capture can be used. What
the queue holds when a process is killed is lost without being counted: its last progress line,
printed whenever the writer goes idle, is then the best record.

## Skipped-work attribution

Draws and dispatches under an unavailable pipeline are skipped and were only counted. `skip_ledger`
now says which: pipeline (the identity of its capture pipeline record), stage, shader digests with
the translator's full refusal reason, skip reason, recorded, direct, indirect and submitted counts,
and first and last `frame / ExecuteCommandLists number / render passes / replay-op position`.

Each row also lists its distinct calls: group, vertex or index counts, or for `ExecuteIndirect` the
argument buffer and, when the CPU can read it, its first command at recording time. For dispatches
it lists what the compute root signature had bound:

- `uav:` root UAVs, and the UAV slots of descriptor tables with buffer or texture identity, address
  and size. Tables are read when the list is submitted, after descriptor synchronisation, so that
  copies and token writes made after recording are seen. The walk follows the ranges the guest
  declared (the host ranges have lost their view kinds), including unbounded ranges the host cannot
  bind (marked `unsynced` on Xbox: nothing synchronises their slots and the log writes no host
  descriptors), and prints one line per range with its declared, scanned, written and listed counts;
- `root:` every root parameter, because a shader may write through an address held in a root
  constant or a root buffer;
- `origin:` the kind of guest memory behind each root view, classified at submission, outside the
  recording lock, with the classes frame inspect uses.

Calls, bindings and tables are taken from the first 64 skips of a row, and the latest bind of a root
parameter is the one shown. Lists and slot scans are capped per row, and a row says when one was
cut. Resources a shader reaches through a descriptor heap it indexes itself are not known on the
CPU. The lines are for the local log: they carry GPU addresses and root values, so they do not
belong in a public report.

It is always on and prints `[nyxia-skip]` lines: one block when a pipeline is first skipped and one
when it is first submitted, the table each time the submitted total doubles, and the table again on
a clean exit.

## Offline rebuild

```text
nyxia-app --rebuild-shader-cache <capture dir> [--shader-cache OUT [--overwrite]] [--jobs N]
          [--variants telemetry,bvh-float] [--spirv-val] [--json-report P] [--baseline-json P]
nyxia-app --rebuild-shader-cache <capture dir> --only HEX[,HEX] [--spirv-word-budget N]
```

Every captured input goes through the same `ShaderCache` call the launch uses, on worker threads
(one per core, at most 8), and the cache is saved by the same writer. No Vulkan device is created.
The report gives counts per translator bucket, failures with reason and code offset, size-limit hits
with word counts, the slowest and largest modules, what the capture itself lost, and the time. The
JSON form holds digests, numbers and translator reasons only.

It starts with what the folder holds, which answers for a launch that was killed before it could
print its final line: inputs, refusals and pipelines, the records whose bytes are missing, the
segments ending in a torn record, the segments without statistics (that process did not
exit), damaged segments with the bytes left unread, and the verdict. `Capture complete: NO` names
what is known to be missing: records without their bytes, unreadable or damaged segments and
records, and dropped inputs still absent. `cannot be checked` means drops were counted but the
folder does not list what was lost, or pipeline records were dropped. Otherwise it is `yes`, for
what was recorded: what a killed process still had queued, and the record it was writing, leave
nothing to judge.

`--baseline-json` compares with an earlier report by input identity and prints, by bucket, the status
changes and the number of outputs whose SPIR-V, size or stage interface changed. This is the check to
run before a change that resets the cache: save a report with the current build, then compare with
the new one. With `--shader-cache`, the cache is written only if nothing was lost.

The exit code is non-zero when an input that compiled in the baseline no longer does (or is no longer
in the run at all, or is newly rejected by `spirv-val` when both runs ran it), when a key recomputed by the capturing build's translator differs from the
captured one, when inputs were skipped because `NYXIA_FORCE_BVH_STUB` differs from the capture, or
when the cache exceeds its size limit or would be empty; in all these cases no cache is written. Failures alone
are reported, not gated, and neither is an incomplete capture. An existing output is replaced only
with `--overwrite`; the file is written beside it and renamed.

`--only` takes hex prefixes of a shader digest (as printed by `[nyxia-skip]`), input identity or
captured cache key. It prints the full refusal reason and the decoded operations around the code
offset. `--spirv-word-budget` measures oversized modules. Neither writes a cache.

### What a rebuilt cache covers

For each captured request it holds the entry this build's live path would produce under the same
key, so a launch that asks for the same shaders with the same options translates nothing. It does
not cover:

- shaders no capturing launch asked to translate, including those of pipelines that were never
  bound (the report counts them);
- requests the capture lost (`complete=no`);
- keys that depend on another stage's translation (sampler table use, inline sampler base, parameter
  widths): if a translator change alters that output, the launch asks for a different key and
  translates that stage live;
- a host or an environment that gives other `ShaderCompileOptions` than the capturing one;
- Vulkan pipeline compilation, which the driver still does during the launch.

## Prebuilding Vulkan pipelines later (not built)

A capture already names each pipeline's kind, root signature and shader digests. Compute pipelines
need little more: the host layout follows from the root signature, and the module from the rebuilt
cache. What is missing is which input record (options) each stage of a pipeline used, and, for
graphics and mesh pipelines, the fixed state handed to Gantry (blend, rasterizer, depth, vertex
input, attachment formats, sample count, topology). Both fit in a new record kind that older readers
skip.

The tool would then create each pipeline on a Vulkan device against the same `VkPipelineCache` file
the app loads and save it. That needs the launch's GPU and driver (the cache is only valid there),
so unlike the SPIR-V rebuild it is not a CPU-only step, and it must take the same one-GPU-process
care as a launch.
