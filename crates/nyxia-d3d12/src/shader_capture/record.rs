//! On-disk record format of a shader input capture and the reader for a capture directory.
//!
//! A capture directory holds one `*.nyxcap` segment per process. Segments are append-only and
//! never reopened for writing, so a torn tail only ever affects the process that was killed.
//!
//! Segment layout (little-endian):
//! - Header (52 bytes): `magic = "NYXCAP\0\0"`, `version: u32`,
//!   `translator_fingerprint: [u8; 32]`, `compiler_epoch: u32`, `bvh_epoch: u32`.
//! - Records: `magic = "NREC"`, `kind: u8`, `payload_len: u32`,
//!   `checksum: [u8; 32]` (BLAKE3 over `kind || payload_len || payload`), `payload`.
//!
//! Record kinds: `1` blob (raw shader bytes, zstd), `2` translation input, `3` pipeline, `4`
//! writer statistics (the last one in a segment wins), `5` refusal (why an input has no usable
//! translation). Readers skip unknown kinds.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use gantry_host_api::pipeline::ShaderStage;
use gfx10_spv::spirv::{BvhFloatMode, F32DenormMode};

use crate::root_sig::NyrsRootSignature;
use crate::shader::{ParamWidthsSpec, ShaderCompileOptions, stage_key};

/// Version of the capture segment format.
pub const SHADER_CAPTURE_FORMAT_VERSION: u32 = 1;

pub(super) const FILE_EXTENSION: &str = "nyxcap";
const FILE_MAGIC: [u8; 8] = *b"NYXCAP\0\0";
const FILE_HEADER_LEN: usize = 8 + 4 + 32 + 4 + 4;
const RECORD_MAGIC: [u8; 4] = *b"NREC";
const RECORD_HEADER_LEN: usize = 4 + 1 + 4 + 32;
/// Largest shader blob that is captured.
pub(super) const MAX_SHADER_BYTES: usize = 128 * 1024 * 1024;
const MAX_PAYLOAD_BYTES: usize = MAX_SHADER_BYTES + 1024 * 1024;
const BLOB_PREFIX_LEN: usize = 32 + 8;

pub(super) const KIND_BLOB: u8 = 1;
pub(super) const KIND_INPUT: u8 = 2;
pub(super) const KIND_PIPELINE: u8 = 3;
pub(super) const KIND_STATS: u8 = 4;
pub(super) const KIND_REFUSAL: u8 = 5;
/// Longest refusal reason kept.
const MAX_REASON_BYTES: usize = 4096;

/// Encoded length of [`ShaderCompileOptions`].
pub(super) const OPTIONS_LEN: usize = 1 + 5 + 37 + 5;

/// Encode every translation option. The exhaustive destructuring makes a new option a compile
/// error here, so an input can never silently miss part of its cache key.
pub(super) fn encode_options(options: &ShaderCompileOptions) -> [u8; OPTIONS_LEN] {
    let ShaderCompileOptions {
        force_sampler_table,
        inline_sampler_base_offset,
        param_widths,
        fssm_bvh_software_guest_va,
        force_bvh_stub,
        bvh_float_mode,
        bvh_telemetry,
        f32_denorm_mode,
    } = *options;
    let mut out = [0u8; OPTIONS_LEN];
    out[0] = u8::from(force_sampler_table);
    if let Some(base) = inline_sampler_base_offset {
        out[1] = 1;
        out[2..6].copy_from_slice(&base.to_le_bytes());
    }
    if let Some(ParamWidthsSpec { present_mask, rows }) = param_widths {
        out[6] = 1;
        out[7..11].copy_from_slice(&present_mask.to_le_bytes());
        out[11..43].copy_from_slice(&rows);
    }
    out[43] = u8::from(fssm_bvh_software_guest_va);
    out[44] = u8::from(force_bvh_stub);
    out[45] = match bvh_float_mode {
        BvhFloatMode::CheckedPortable => 0,
        BvhFloatMode::NativeFloatPreserve => 1,
    };
    out[46] = u8::from(bvh_telemetry);
    out[47] = match f32_denorm_mode {
        F32DenormMode::Software => 0,
        F32DenormMode::HardwareFtz32 => 1,
    };
    out
}

fn decode_options(raw: &[u8; OPTIONS_LEN]) -> Option<ShaderCompileOptions> {
    let flag = |byte: u8| match byte {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    };
    let inline_sampler_base_offset =
        flag(raw[1])?.then(|| u32::from_le_bytes([raw[2], raw[3], raw[4], raw[5]]));
    let param_widths = if flag(raw[6])? {
        let mut rows = [0u8; 32];
        rows.copy_from_slice(&raw[11..43]);
        Some(ParamWidthsSpec {
            present_mask: u32::from_le_bytes([raw[7], raw[8], raw[9], raw[10]]),
            rows,
        })
    } else {
        None
    };
    Some(ShaderCompileOptions {
        force_sampler_table: flag(raw[0])?,
        inline_sampler_base_offset,
        param_widths,
        fssm_bvh_software_guest_va: flag(raw[43])?,
        force_bvh_stub: flag(raw[44])?,
        bvh_float_mode: if flag(raw[45])? {
            BvhFloatMode::NativeFloatPreserve
        } else {
            BvhFloatMode::CheckedPortable
        },
        bvh_telemetry: flag(raw[46])?,
        f32_denorm_mode: if flag(raw[47])? {
            F32DenormMode::HardwareFtz32
        } else {
            F32DenormMode::Software
        },
    })
}

fn stage_from_key(key: u8) -> Option<ShaderStage> {
    [
        ShaderStage::Vertex,
        ShaderStage::Fragment,
        ShaderStage::Compute,
        ShaderStage::Task,
        ShaderStage::Mesh,
    ]
    .into_iter()
    .find(|&stage| stage_key(stage) == key)
}

/// Bounds-checked little-endian reader over one record payload.
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(len)?;
        self.0 = tail;
        Some(head)
    }

    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.try_into().ok()
    }

    fn u8(&mut self) -> Option<u8> {
        Some(self.array::<1>()?[0])
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.array()?))
    }
}

/// Everything besides the shader bytes that enters one translation and its cache key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct InputRecord {
    /// BLAKE3 of the raw shader bytes.
    pub(super) blob: [u8; 32],
    /// Cache key digest the capturing build computed.
    pub(super) cache_digest: [u8; 32],
    pub(super) stage: ShaderStage,
    /// State of the process-wide `NYXIA_FORCE_BVH_STUB` override, which translation reads
    /// besides `options`.
    pub(super) env_force_bvh_stub: bool,
    /// Host SPIR-V word budget (`0` = unlimited).
    pub(super) max_words: u64,
    /// Options exactly as the pipeline code requested them (before key normalization).
    pub(super) options: ShaderCompileOptions,
    /// `NYRS` encoding of the root signature.
    pub(super) root_sig: Option<Vec<u8>>,
}

impl InputRecord {
    /// Identity of this input across translator builds: it leaves out the cache key, which
    /// changes with compiler and BVH epochs.
    pub(super) fn id(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NYXCAP input\x01");
        hasher.update(&self.blob);
        hasher.update(&[stage_key(self.stage), u8::from(self.env_force_bvh_stub)]);
        hasher.update(&self.max_words.to_le_bytes());
        hasher.update(&encode_options(&self.options));
        match &self.root_sig {
            Some(rs) => {
                hasher.update(&[1]);
                hasher.update(rs);
            }
            None => {
                hasher.update(&[0]);
            }
        }
        *hasher.finalize().as_bytes()
    }

    pub(super) fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(128 + self.root_sig.as_ref().map_or(0, Vec::len));
        out.extend_from_slice(&self.blob);
        out.extend_from_slice(&self.cache_digest);
        out.push(stage_key(self.stage));
        out.push(u8::from(self.env_force_bvh_stub));
        out.extend_from_slice(&self.max_words.to_le_bytes());
        out.extend_from_slice(&encode_options(&self.options));
        match &self.root_sig {
            Some(rs) => {
                out.push(1);
                out.extend_from_slice(&(rs.len() as u32).to_le_bytes());
                out.extend_from_slice(rs);
            }
            None => out.push(0),
        }
        out
    }

    fn decode(payload: &[u8]) -> Option<Self> {
        let mut f = Fields(payload);
        let blob = f.array()?;
        let cache_digest = f.array()?;
        let stage = stage_from_key(f.u8()?)?;
        let env_force_bvh_stub = f.u8()? != 0;
        let max_words = f.u64()?;
        let options = decode_options(&f.array()?)?;
        let root_sig = match f.u8()? {
            0 => None,
            1 => {
                let len = f.u32()? as usize;
                Some(f.take(len)?.to_vec())
            }
            _ => return None,
        };
        Some(Self {
            blob,
            cache_digest,
            stage,
            env_force_bvh_stub,
            max_words,
            options,
            root_sig,
        })
    }
}

/// Which kind of pipeline a [`PipelineRecord`] describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum CapturePipelineKind {
    Compute = 0,
    Graphics = 1,
    Mesh = 2,
}

/// The shaders and base root signature one guest pipeline was translated from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PipelineRecord {
    pub(super) kind: CapturePipelineKind,
    pub(super) root_sig: Vec<u8>,
    /// `(stage, blob digest)` in translation order.
    pub(super) stages: Vec<(ShaderStage, [u8; 32])>,
}

/// The identity a pipeline record has in the capture.
pub(crate) fn pipeline_record_id(
    kind: CapturePipelineKind,
    root_sig: &NyrsRootSignature,
    stages: &[(ShaderStage, [u8; 32])],
) -> [u8; 32] {
    PipelineRecord {
        kind,
        root_sig: root_sig.encode(),
        stages: stages.to_vec(),
    }
    .id()
}

impl PipelineRecord {
    pub(super) fn id(&self) -> [u8; 32] {
        *blake3::hash(&self.encode()).as_bytes()
    }

    pub(super) fn encode(&self) -> Vec<u8> {
        let mut out = vec![self.kind as u8, self.stages.len() as u8];
        for (stage, blob) in &self.stages {
            out.push(stage_key(*stage));
            out.extend_from_slice(blob);
        }
        out.extend_from_slice(&(self.root_sig.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.root_sig);
        out
    }

    fn decode(payload: &[u8]) -> Option<Self> {
        let mut f = Fields(payload);
        let kind = match f.u8()? {
            0 => CapturePipelineKind::Compute,
            1 => CapturePipelineKind::Graphics,
            2 => CapturePipelineKind::Mesh,
            _ => return None,
        };
        let count = f.u8()?;
        let mut stages = Vec::with_capacity(usize::from(count));
        for _ in 0..count {
            stages.push((stage_from_key(f.u8()?)?, f.array()?));
        }
        let len = f.u32()? as usize;
        let root_sig = f.take(len)?.to_vec();
        Some(Self {
            kind,
            root_sig,
            stages,
        })
    }
}

/// Why a captured input has no usable translation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RefusalRecord {
    /// [`InputRecord::id`] of the refused input.
    pub(super) input: [u8; 32],
    /// `true`: the module exceeds the word budget. `false`: the translator rejected it.
    pub(super) over_budget: bool,
    /// SPIR-V words of an over-budget module (`0` otherwise).
    pub(super) words: u64,
    /// Translator reason, with the code offset when it reports one.
    pub(super) reason: String,
}

impl RefusalRecord {
    pub(super) fn encode(&self) -> Vec<u8> {
        let mut end = self.reason.len().min(MAX_REASON_BYTES);
        while !self.reason.is_char_boundary(end) {
            end -= 1;
        }
        let mut out = Vec::with_capacity(45 + end);
        out.extend_from_slice(&self.input);
        out.push(u8::from(self.over_budget));
        out.extend_from_slice(&self.words.to_le_bytes());
        out.extend_from_slice(&(end as u32).to_le_bytes());
        out.extend_from_slice(&self.reason.as_bytes()[..end]);
        out
    }

    fn decode(payload: &[u8]) -> Option<Self> {
        let mut f = Fields(payload);
        let input = f.array()?;
        let over_budget = f.u8()? != 0;
        let words = f.u64()?;
        let len = f.u32()? as usize;
        let reason = String::from_utf8(f.take(len)?.to_vec()).ok()?;
        Some(Self {
            input,
            over_budget,
            words,
            reason,
        })
    }
}

/// Counters of one writer, persisted so losses stay visible when the process is killed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct StatsRecord {
    pub(super) captured: u64,
    pub(super) duplicates: u64,
    pub(super) dropped_queue: u64,
    pub(super) dropped_disk: u64,
    pub(super) write_errors: u64,
    /// Pipeline records dropped at the queue limit.
    pub(super) dropped_pipelines: u64,
    /// `(cache digest, stage key)` of inputs that were dropped and not captured later.
    pub(super) dropped_keys: Vec<([u8; 32], u8)>,
}

impl StatsRecord {
    pub(super) fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(52 + self.dropped_keys.len() * 33);
        for value in [
            self.captured,
            self.duplicates,
            self.dropped_queue,
            self.dropped_disk,
            self.write_errors,
            self.dropped_pipelines,
        ] {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out.extend_from_slice(&(self.dropped_keys.len() as u32).to_le_bytes());
        for (digest, stage) in &self.dropped_keys {
            out.extend_from_slice(digest);
            out.push(*stage);
        }
        out
    }

    fn decode(payload: &[u8]) -> Option<Self> {
        let mut f = Fields(payload);
        let mut stats = Self {
            captured: f.u64()?,
            duplicates: f.u64()?,
            dropped_queue: f.u64()?,
            dropped_disk: f.u64()?,
            write_errors: f.u64()?,
            dropped_pipelines: f.u64()?,
            dropped_keys: Vec::new(),
        };
        for _ in 0..f.u32()? {
            stats.dropped_keys.push((f.array()?, f.u8()?));
        }
        Some(stats)
    }
}

pub(super) fn encode_file_header(
    fingerprint: &[u8; 32],
    compiler_epoch: u32,
    bvh_epoch: u32,
) -> [u8; FILE_HEADER_LEN] {
    let mut out = [0u8; FILE_HEADER_LEN];
    out[..8].copy_from_slice(&FILE_MAGIC);
    out[8..12].copy_from_slice(&SHADER_CAPTURE_FORMAT_VERSION.to_le_bytes());
    out[12..44].copy_from_slice(fingerprint);
    out[44..48].copy_from_slice(&compiler_epoch.to_le_bytes());
    out[48..52].copy_from_slice(&bvh_epoch.to_le_bytes());
    out
}

fn record_checksum(kind: u8, len: u32, payload: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[kind]);
    hasher.update(&len.to_le_bytes());
    hasher.update(payload);
    *hasher.finalize().as_bytes()
}

/// Frame one payload as a complete record, ready for a single `write_all`.
pub(super) fn frame_record(kind: u8, payload: &[u8]) -> Vec<u8> {
    let len = payload.len() as u32;
    let mut out = Vec::with_capacity(RECORD_HEADER_LEN + payload.len());
    out.extend_from_slice(&RECORD_MAGIC);
    out.push(kind);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&record_checksum(kind, len, payload));
    out.extend_from_slice(payload);
    out
}

/// Payload of a blob record.
pub(super) fn encode_blob(digest: &[u8; 32], bytes: &[u8]) -> io::Result<Vec<u8>> {
    let compressed = zstd::bulk::compress(bytes, 1)?;
    let mut out = Vec::with_capacity(BLOB_PREFIX_LEN + compressed.len());
    out.extend_from_slice(digest);
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&compressed);
    Ok(out)
}

fn decode_blob(payload: &[u8]) -> Option<([u8; 32], Vec<u8>)> {
    let mut f = Fields(payload);
    let digest: [u8; 32] = f.array()?;
    let raw_len = usize::try_from(f.u64()?).ok()?;
    if raw_len > MAX_SHADER_BYTES {
        return None;
    }
    let bytes = zstd::bulk::decompress(f.0, raw_len).ok()?;
    (bytes.len() == raw_len && *blake3::hash(&bytes).as_bytes() == digest)
        .then_some((digest, bytes))
}

/// Where a blob record's payload sits.
#[derive(Clone, Copy, Debug)]
pub(super) struct BlobLocation {
    file: usize,
    offset: u64,
    len: u32,
}

#[derive(Clone, Debug)]
pub(super) struct CaptureInput {
    pub(super) record: InputRecord,
    /// Translator fingerprint of the build that captured the input.
    #[allow(dead_code)]
    pub(super) fingerprint: [u8; 32],
    #[allow(dead_code)]
    pub(super) bvh_epoch: u32,
}

/// Index of a capture directory. Shader bytes stay on disk.
#[derive(Debug, Default)]
pub(super) struct Capture {
    files: Vec<PathBuf>,
    pub(super) blobs: HashMap<[u8; 32], BlobLocation>,
    pub(super) inputs: BTreeMap<[u8; 32], CaptureInput>,
    pub(super) pipelines: BTreeMap<[u8; 32], PipelineRecord>,
    /// Refusals by input identity.
    pub(super) refusals: BTreeMap<[u8; 32], RefusalRecord>,
    /// Last statistics record of each segment that has one.
    pub(super) stats: Vec<StatsRecord>,
    pub(super) segments: u64,
    pub(super) total_bytes: u64,
    pub(super) corrupt_records: u64,
    /// Segments ending in a record that was cut off while being written.
    pub(super) truncated_segments: u64,
    /// Segments with a record header that no interrupted write leaves behind.
    pub(super) damaged_segments: u64,
    /// Bytes after such headers, which are not read.
    pub(super) unread_bytes: u64,
    pub(super) unreadable_segments: u64,
}

impl Capture {
    /// Index every segment in `dir`. A damaged record or segment is counted, never fatal.
    pub(super) fn read(dir: &Path) -> io::Result<Self> {
        let mut paths = Vec::new();
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) == Some(FILE_EXTENSION) {
                paths.push(path);
            }
        }
        paths.sort();
        let mut capture = Self::default();
        for path in paths {
            let index = capture.files.len();
            capture.files.push(path.clone());
            capture.segments += 1;
            if capture.read_segment(index, &path).is_err() {
                capture.unreadable_segments += 1;
            }
        }
        Ok(capture)
    }

    fn read_segment(&mut self, index: usize, path: &Path) -> io::Result<()> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        self.total_bytes += file_len;
        let mut reader = BufReader::new(file);
        let mut header = [0u8; FILE_HEADER_LEN];
        if file_len < FILE_HEADER_LEN as u64 {
            self.truncated_segments += 1;
            return Ok(());
        }
        reader.read_exact(&mut header)?;
        let mut f = Fields(&header);
        let (Some(FILE_MAGIC), Some(SHADER_CAPTURE_FORMAT_VERSION)) = (f.array(), f.u32()) else {
            self.unreadable_segments += 1;
            return Ok(());
        };
        let fingerprint: [u8; 32] = f.array().unwrap_or_default();
        let _compiler_epoch = f.u32();
        let bvh_epoch = f.u32().unwrap_or_default();

        let mut offset = FILE_HEADER_LEN as u64;
        let mut stats = None;
        let mut payload = Vec::new();
        while offset < file_len {
            let mut head = [0u8; RECORD_HEADER_LEN];
            if file_len - offset < RECORD_HEADER_LEN as u64 {
                self.truncated_segments += 1;
                break;
            }
            reader.read_exact(&mut head)?;
            let mut f = Fields(&head);
            let (Some(RECORD_MAGIC), Some(kind), Some(len), Some(checksum)) =
                (f.array(), f.u8(), f.u32(), f.array::<32>())
            else {
                // A record is one append, so a cut one still starts with its magic.
                self.damaged_segments += 1;
                self.unread_bytes += file_len - offset;
                break;
            };
            let payload_offset = offset + RECORD_HEADER_LEN as u64;
            if len as usize > MAX_PAYLOAD_BYTES {
                self.damaged_segments += 1;
                self.unread_bytes += file_len - offset;
                break;
            }
            if u64::from(len) > file_len - payload_offset {
                self.truncated_segments += 1;
                break;
            }
            payload.resize(len as usize, 0);
            reader.read_exact(&mut payload)?;
            offset = payload_offset + u64::from(len);
            if record_checksum(kind, len, &payload) != checksum {
                self.corrupt_records += 1;
                continue;
            }
            let decoded = match kind {
                KIND_BLOB => Fields(&payload).array::<32>().map(|digest| {
                    self.blobs.entry(digest).or_insert(BlobLocation {
                        file: index,
                        offset: payload_offset,
                        len,
                    });
                }),
                KIND_INPUT => InputRecord::decode(&payload).map(|record| {
                    self.inputs.entry(record.id()).or_insert(CaptureInput {
                        record,
                        fingerprint,
                        bvh_epoch,
                    });
                }),
                KIND_PIPELINE => PipelineRecord::decode(&payload).map(|record| {
                    self.pipelines.entry(record.id()).or_insert(record);
                }),
                KIND_REFUSAL => RefusalRecord::decode(&payload).map(|record| {
                    self.refusals.entry(record.input).or_insert(record);
                }),
                KIND_STATS => StatsRecord::decode(&payload).map(|record| stats = Some(record)),
                _ => Some(()),
            };
            if decoded.is_none() {
                self.corrupt_records += 1;
            }
        }
        self.stats.extend(stats);
        Ok(())
    }

    /// Read and verify the shader bytes with `digest`.
    pub(super) fn load_blob(&self, digest: &[u8; 32]) -> Option<Vec<u8>> {
        let location = self.blobs.get(digest)?;
        let mut file = File::open(self.files.get(location.file)?).ok()?;
        file.seek(SeekFrom::Start(location.offset)).ok()?;
        let mut payload = vec![0u8; location.len as usize];
        file.read_exact(&mut payload).ok()?;
        decode_blob(&payload).and_then(|(found, bytes)| (found == *digest).then_some(bytes))
    }
}
