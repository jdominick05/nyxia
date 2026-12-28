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
the translator's full refusal reason, skip reason, recorded and submitted counts, first and last
`frame / ExecuteCommandLists number / pass / replay-op position`, and for dispatches the UAVs bound
through the compute root signature (opaque resource numbers and sizes; resources reached through
descriptor heaps indexed by the shader are not known on the CPU).

It is always on and prints `[nyxia-skip]` lines: one block when a pipeline is first skipped, the
table each time the submitted total doubles, and the table again on a clean exit.
