//! Shared build-time fingerprint helpers, compiled into both `build.rs` and the
//! `nyxia-d3d12` unit tests (via `#[path]`) so the pure logic is covered by
//! `cargo test`, which does not execute `#[cfg(test)]` code inside build scripts.

/// Domain tag that opens every legacy global shader-cache translator fingerprint.
#[allow(dead_code)]
pub const FINGERPRINT_DOMAIN: &[u8] = b"nyxia-shader-cache-fp-v2\0";
/// Domain tag for a single source-bucket digest before effective-bucket composition.
pub const SOURCE_BUCKET_DOMAIN: &[u8] = b"nyxia-shader-cache-src-bucket-v1\0";
/// Domain tag for each effective per-family bucket fingerprint in format v5.
pub const EFFECTIVE_BUCKET_DOMAIN: &[u8] = b"nyxia-shader-cache-bucket-fp-v5\0";
/// Domain tag for the combined summary fingerprint derived from all effective buckets.
pub const COMBINED_FINGERPRINT_DOMAIN: &[u8] = b"nyxia-shader-cache-combined-fp-v5\0";
/// Domain tag for the lockfile component when only the `gfx10-spv` stanza is hashed.
pub const LOCK_SCOPED_DOMAIN: &[u8] = b"nyxia-lock-gfx10-spv-v1\0";
/// Domain tag for the lockfile component when the `gfx10-spv` stanza cannot be
/// isolated unambiguously and the whole lockfile is hashed (fail-closed).
pub const LOCK_FALLBACK_DOMAIN: &[u8] = b"nyxia-lock-full-fallback-v1\0";

/// Number of effective translation-family buckets stored in `.spvcache` v5 headers.
pub const BUCKET_COUNT: usize = 5;
/// Effective bucket index for raw SPIR-V passthrough / unrecognized blobs.
#[allow(dead_code)]
pub const BUCKET_RAW: usize = 0;
/// Effective bucket index for clean-room `NYXS` packages.
#[allow(dead_code)]
pub const BUCKET_NYXS: usize = 1;
/// Effective bucket index for SM4/5 DXBC containers and malformed/unsupported DXBC blobs.
pub const BUCKET_DXBC: usize = 2;
/// Effective bucket index for DXIL (SM 6.x LLVM bitcode) inside DXBC containers.
pub const BUCKET_DXIL: usize = 3;
/// Effective bucket index for console `NOBC`/`FSSM` payloads inside DXBC `DXIL` chunks.
pub const BUCKET_NOBC_FSSM: usize = 4;

/// Stable lowercase names matching `BUCKET_*` indices.
pub const BUCKET_NAMES: [&str; BUCKET_COUNT] = ["raw", "nyxs", "dxbc", "dxil", "nobc_fssm"];

/// Disjoint source partition assigned to every entry in `TRANSLATOR_FILES`.
///
/// Each source file belongs to exactly one `SourceBucket`, and [`SourceBucket::affects`]
/// defines the transitive set of effective `TranslatorBucket` fingerprints it feeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SourceBucket {
    /// Shared translation types, container dispatch, and `gfx10-spv` lockfile identity.
    SharedCore,
    /// Root signature layout and sampler descriptor conversions (`DXBC`/`DXIL`/`NOBC-FSSM`).
    RootSigTypes,
    /// DXBC container parsing and family dispatch (`DXBC`/`DXIL`/`NOBC-FSSM`).
    DxbcShared,
    /// Shared SPIR-V builder module used by SM4/5 DXBC and DXIL emitters.
    DxbcSpvBuilder,
    /// SM4/5 DXBC bytecode decoder and emitter only.
    DxbcSm45,
    /// DXIL program header parser (`src/dxil/mod.rs`), shared by DXIL and NOBC/FSSM.
    DxilHeader,
    /// DXIL bitcode parser, IR, lowering, CFG, console ALU/mem, and scanner.
    Dxil,
    /// Console `NOBC`/`FSSM` unpacking, ISA patching, and VA rewrite passes.
    NobcFssm,
}

impl SourceBucket {
    /// Canonical ordered list of all source buckets.
    pub const ALL: [Self; 8] = [
        Self::SharedCore,
        Self::RootSigTypes,
        Self::DxbcShared,
        Self::DxbcSpvBuilder,
        Self::DxbcSm45,
        Self::DxilHeader,
        Self::Dxil,
        Self::NobcFssm,
    ];

    /// Dense array index matching [`Self::ALL`].
    pub const fn index(self) -> usize {
        match self {
            Self::SharedCore => 0,
            Self::RootSigTypes => 1,
            Self::DxbcShared => 2,
            Self::DxbcSpvBuilder => 3,
            Self::DxbcSm45 => 4,
            Self::DxilHeader => 5,
            Self::Dxil => 6,
            Self::NobcFssm => 7,
        }
    }

    /// Stable label hashed into bucket digests and used in diagnostics/tests.
    pub const fn label(self) -> &'static str {
        match self {
            Self::SharedCore => "shared_core",
            Self::RootSigTypes => "root_sig_types",
            Self::DxbcShared => "dxbc_shared",
            Self::DxbcSpvBuilder => "dxbc_spv_builder",
            Self::DxbcSm45 => "dxbc_sm45",
            Self::DxilHeader => "dxil_header",
            Self::Dxil => "dxil",
            Self::NobcFssm => "nobc_fssm",
        }
    }

    /// Returns `true` when changes in this source bucket can affect `effective_bucket`.
    ///
    /// Always defaults conservatively when a module is shared across families so
    /// stale SPIR-V can never be served from disk.
    pub const fn affects(self, effective_bucket: usize) -> bool {
        match self {
            Self::SharedCore => true,
            Self::RootSigTypes | Self::DxbcShared => {
                matches!(
                    effective_bucket,
                    BUCKET_DXBC | BUCKET_DXIL | BUCKET_NOBC_FSSM
                )
            }
            Self::DxbcSpvBuilder => matches!(effective_bucket, BUCKET_DXBC | BUCKET_DXIL),
            Self::DxbcSm45 => effective_bucket == BUCKET_DXBC,
            Self::DxilHeader => matches!(effective_bucket, BUCKET_DXIL | BUCKET_NOBC_FSSM),
            Self::Dxil => effective_bucket == BUCKET_DXIL,
            Self::NobcFssm => effective_bucket == BUCKET_NOBC_FSSM,
        }
    }
}

/// Compose the 5 effective v5 bucket fingerprints from the canonical per-source-bucket
/// digests and the scoped (or fail-closed full-file) lockfile digest.
pub fn compute_bucket_fingerprints(
    pkg_name: &str,
    source_digests: &[[u8; 32]; SourceBucket::ALL.len()],
    lock_digest: [u8; 32],
) -> [[u8; 32]; BUCKET_COUNT] {
    let mut out = [[0u8; 32]; BUCKET_COUNT];
    let mut bucket_idx = 0;
    while bucket_idx < BUCKET_COUNT {
        let mut h = Sha256::new();
        h.update(EFFECTIVE_BUCKET_DOMAIN);
        h.update(pkg_name.as_bytes());
        h.update(b"\0");
        h.update(BUCKET_NAMES[bucket_idx].as_bytes());
        h.update(b"\0");
        h.update(&[bucket_idx as u8]);
        for src in SourceBucket::ALL {
            if src.affects(bucket_idx) {
                h.update(src.label().as_bytes());
                h.update(b"\0");
                h.update(&source_digests[src.index()]);
            }
        }
        // `gfx10-spv` lockfile identity (or full-lockfile fallback) is part of SharedCore.
        h.update(b"lock\0");
        h.update(&lock_digest);
        out[bucket_idx] = h.finalize();
        bucket_idx += 1;
    }
    out
}

/// Derive a single combined 32-byte digest from all effective bucket fingerprints.
pub fn compute_combined_fingerprint(bucket_fps: &[[u8; 32]; BUCKET_COUNT]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(COMBINED_FINGERPRINT_DOMAIN);
    for (idx, fp) in bucket_fps.iter().enumerate() {
        h.update(&[idx as u8]);
        h.update(fp);
    }
    h.finalize()
}

const SCOPED_PACKAGE: &str = "gfx10-spv";

/// Canonical identity of the `gfx10-spv` lockfile package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopedPackage {
    pub name: String,
    pub version: String,
    pub source: Option<String>,
    pub checksum: Option<String>,
}

/// Parse a lockfile `key = "value"` line with no escapes; `None` if the line is
/// not exactly a plain quoted string assignment for `key`.
fn quoted_value<'a>(line: &'a str, key: &str) -> Option<Option<&'a str>> {
    let rest = line.strip_prefix(key)?;
    let rest = rest.strip_prefix(" = ")?;
    let inner = rest.strip_prefix('"').and_then(|r| r.strip_suffix('"'));
    match inner {
        Some(v) if !v.contains('"') && !v.contains('\\') => Some(Some(v)),
        _ => Some(None),
    }
}

/// Extract the single `gfx10-spv` `[[package]]` stanza's canonical fields from
/// `Cargo.lock` text. Returns `None` when the stanza is missing, duplicated,
/// or any of its identity lines is malformed.
pub fn parse_scoped_package(lock: &str) -> Option<ScopedPackage> {
    let mut stanzas: Vec<Vec<&str>> = Vec::new();
    for line in lock.lines() {
        if line == "[[package]]" {
            stanzas.push(Vec::new());
        } else if line.starts_with('[') {
            // Any other top-level table (e.g. `[metadata]`) ends the package list.
            break;
        } else if let Some(cur) = stanzas.last_mut() {
            cur.push(line);
        }
    }

    let mut found: Option<ScopedPackage> = None;
    for stanza in &stanzas {
        let mut name = None;
        let mut version = None;
        let mut source = None;
        let mut checksum = None;
        for &line in stanza {
            for (key, slot) in [
                ("name", &mut name),
                ("version", &mut version),
                ("source", &mut source),
                ("checksum", &mut checksum),
            ] {
                if let Some(parsed) = quoted_value(line, key) {
                    // Malformed or duplicated identity line: refuse to scope.
                    let value = parsed?;
                    if slot.replace(value).is_some() {
                        return None;
                    }
                }
            }
        }
        if name != Some(SCOPED_PACKAGE) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(ScopedPackage {
            name: SCOPED_PACKAGE.to_string(),
            version: version?.to_string(),
            source: source.map(str::to_string),
            checksum: checksum.map(str::to_string),
        });
    }
    found
}

fn hash_field(hasher: &mut Sha256, label: &str, value: Option<&str>) {
    hasher.update(label.as_bytes());
    hasher.update(b"\0");
    match value {
        Some(v) => {
            hasher.update(&[1]);
            hasher.update(&(v.len() as u64).to_le_bytes());
            hasher.update(v.as_bytes());
        }
        None => hasher.update(&[0]),
    }
}

/// Hash the lockfile's contribution to the translator fingerprint: only the
/// canonical `gfx10-spv` identity when it can be isolated, otherwise the full
/// lockfile bytes under a distinct fallback domain. `None` (unreadable lockfile)
/// also takes the fallback path.
pub fn hash_lockfile_scope(hasher: &mut Sha256, lock: Option<&[u8]>) {
    let scoped = lock
        .and_then(|bytes| std::str::from_utf8(bytes).ok())
        .and_then(parse_scoped_package);
    match scoped {
        Some(pkg) => {
            hasher.update(LOCK_SCOPED_DOMAIN);
            hash_field(hasher, "name", Some(&pkg.name));
            hash_field(hasher, "version", Some(&pkg.version));
            hash_field(hasher, "source", pkg.source.as_deref());
            hash_field(hasher, "checksum", pkg.checksum.as_deref());
        }
        None => {
            hasher.update(LOCK_FALLBACK_DOMAIN);
            match lock {
                Some(bytes) => {
                    hasher.update(&[1]);
                    hasher.update(&(bytes.len() as u64).to_le_bytes());
                    hasher.update(bytes);
                }
                None => hasher.update(&[0]),
            }
        }
    }
}
/// Minimal pure-std SHA-256 (FIPS 180-4) so `nyxia-d3d12` needs no extra build dependencies.
pub struct Sha256 {
    state: [u32; 8],
    bit_len: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    pub fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            bit_len: 0,
            buf: [0; 64],
            buf_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.bit_len = self
            .bit_len
            .wrapping_add((data.len() as u64).wrapping_mul(8));
        while !data.is_empty() {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.bit_len;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    #[allow(clippy::needless_range_loop)]
    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}
