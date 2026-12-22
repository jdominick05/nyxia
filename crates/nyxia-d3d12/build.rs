//! Build script computing a deterministic SHA-256 fingerprint over the shader
//! translation sources and lockfile so persistent `ShaderCache` disk files
//! automatically invalidate whenever translator logic or Gantry revisions change.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const TRANSLATOR_FILES: &[&str] = &[
    "src/shader.rs",
    "src/nobc_fssm",
    "src/dxbc.rs",
    "src/dxil",
    "src/dxil_cfg",
    "src/dxil_console_alu.rs",
    "src/dxil_console_mem.rs",
    "src/dxil_i64.rs",
    "src/dxil_ops.rs",
    "src/dxil_scan.rs",
    "src/root_sig.rs",
    "src/types/root_sig.rs",
    "src/types/sampler.rs",
    "../../Cargo.lock",
];

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_PKG_NAME");
    println!("cargo:rerun-if-env-changed=CARGO_PKG_VERSION");

    let mut hasher = Sha256::new();
    let pkg_name = env::var("CARGO_PKG_NAME").unwrap_or_default();
    let pkg_version = env::var("CARGO_PKG_VERSION").unwrap_or_default();
    hasher.update(b"nyxia-shader-cache-fp-v1\0");
    hasher.update(pkg_name.as_bytes());
    hasher.update(b"\0");
    hasher.update(pkg_version.as_bytes());
    hasher.update(b"\0");

    for &rel in TRANSLATOR_FILES {
        let path = Path::new(rel);
        match fs::metadata(path) {
            Ok(meta) if meta.is_dir() => {
                let mut dirs = Vec::new();
                let mut files = Vec::new();
                collect_rs_files(path, &mut dirs, &mut files)
                    .unwrap_or_else(|err| panic!("failed to walk translator dir {rel}: {err}"));
                let mut norm_dirs: Vec<String> =
                    dirs.into_iter().map(|d| normalize_rel_path(&d)).collect();
                norm_dirs.sort();
                for dir in norm_dirs {
                    println!("cargo:rerun-if-changed={dir}");
                }
                hasher.update(rel.as_bytes());
                hasher.update(b"\0<dir>\0");

                let mut norm_files: Vec<(String, PathBuf)> = files
                    .into_iter()
                    .map(|f| (normalize_rel_path(&f), f))
                    .collect();
                norm_files.sort_by(|a, b| a.0.cmp(&b.0));
                for (norm, file_path) in norm_files {
                    println!("cargo:rerun-if-changed={norm}");
                    hash_file(&mut hasher, &norm, &file_path);
                }
            }
            Ok(_) => {
                println!("cargo:rerun-if-changed={rel}");
                hash_file(&mut hasher, rel, path);
            }
            Err(_) => {
                println!("cargo:rerun-if-changed={rel}");
                hasher.update(rel.as_bytes());
                hasher.update(b"\0<missing>\0");
            }
        }
    }

    let digest = hasher.finalize();
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"));
    let out_path = out_dir.join("shader_cache_fingerprint.rs");
    let mut source = String::from(
        "/// Deterministic build-time fingerprint of the shader translation sources and lockfile.\n",
    );
    source.push_str("pub const SHADER_CACHE_TRANSLATOR_FINGERPRINT: [u8; 32] = [\n    ");
    for (i, byte) in digest.iter().enumerate() {
        if i > 0 && i % 8 == 0 {
            source.push_str("\n    ");
        }
        source.push_str(&format!("0x{byte:02x}, "));
    }
    source.push_str("\n];\n");
    fs::write(&out_path, source).expect("write shader_cache_fingerprint.rs");
}

fn collect_rs_files(
    dir: &Path,
    out_dirs: &mut Vec<PathBuf>,
    out_files: &mut Vec<PathBuf>,
) -> std::io::Result<()> {
    out_dirs.push(dir.to_path_buf());
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            collect_rs_files(&path, out_dirs, out_files)?;
        } else if file_type.is_file() && path.extension().and_then(|ext| ext.to_str()) == Some("rs")
        {
            out_files.push(path);
        }
    }
    Ok(())
}

fn normalize_rel_path(path: &Path) -> String {
    path.components()
        .map(|comp| comp.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn hash_file(hasher: &mut Sha256, label: &str, path: &Path) {
    hasher.update(label.as_bytes());
    hasher.update(b"\0");
    match fs::read(path) {
        Ok(bytes) => {
            hasher.update(&(bytes.len() as u64).to_le_bytes());
            hasher.update(&bytes);
        }
        Err(_) => {
            hasher.update(b"<missing>\0");
        }
    }
}

/// Minimal pure-std SHA-256 (FIPS 180-4) so `nyxia-d3d12` needs no extra build dependencies.
struct Sha256 {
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

    fn new() -> Self {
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

    fn update(&mut self, mut data: &[u8]) {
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

    fn finalize(mut self) -> [u8; 32] {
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
