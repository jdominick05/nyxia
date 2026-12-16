//! CLI for `.szvd` v1 seekable Zstd virtual disk containers.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use nyxia_vfs::{
    LayeredVfs, SzvdInfo, SzvdOptions, SzvdReader, SzvdWriter, TitleVfs, szvd_extract,
};

#[derive(Debug, Parser)]
#[command(
    name = "nyxia-pack",
    about = "Manage .szvd v1 seekable Zstd virtual disks"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Pack a directory into a base .szvd container.
    Pack {
        /// Source directory to pack.
        input_dir: PathBuf,
        /// Output .szvd container path.
        #[arg(short = 'o', long = "output")]
        output: PathBuf,
        /// Chunk size in KiB (64, 128, or 256).
        #[arg(long = "chunk-kib", default_value_t = 128, value_parser = parse_chunk_kib)]
        chunk_kib: u32,
        /// Zstd compression level (3..=19).
        #[arg(long = "level", default_value_t = 3, value_parser = parse_level)]
        level: i32,
        /// Align physical chunk offsets to 4096-byte boundaries.
        #[arg(long = "align-4k")]
        align_4k: bool,
    },
    /// Create a delta .szvd overlay against a base .szvd container.
    Delta {
        /// Base .szvd container path.
        #[arg(long = "base")]
        base: PathBuf,
        /// Updated directory tree to diff against base.
        updated_dir: PathBuf,
        /// Output delta .szvd path.
        #[arg(short = 'o', long = "output")]
        output: PathBuf,
        /// Zstd compression level (3..=19).
        #[arg(long = "level", default_value_t = 3, value_parser = parse_level)]
        level: i32,
    },
    /// Verify header/footer CRC-32C, BLAKE3 Merkle tree, and chunk payloads.
    Verify {
        /// .szvd container to verify.
        file: PathBuf,
        /// Optional base .szvd container when verifying a delta layer.
        #[arg(long = "base")]
        base: Option<PathBuf>,
    },
    /// Print container header, chunk stats, and root digest.
    Info {
        /// .szvd container to inspect.
        file: PathBuf,
    },
    /// Extract a base .szvd container with optional stacked delta overlays.
    Extract {
        /// Base .szvd container path.
        file: PathBuf,
        /// Delta overlay .szvd paths applied in order.
        #[arg(long = "overlay")]
        overlays: Vec<PathBuf>,
        /// Output directory path.
        #[arg(short = 'o', long = "output")]
        output: PathBuf,
    },
}

fn parse_chunk_kib(s: &str) -> Result<u32, String> {
    let val: u32 = s
        .parse()
        .map_err(|_| format!("invalid integer '{s}' for --chunk-kib"))?;
    match val {
        64 | 128 | 256 => Ok(val),
        _ => Err(format!(
            "unsupported --chunk-kib {val}: expected 64, 128, or 256"
        )),
    }
}

fn parse_level(s: &str) -> Result<i32, String> {
    let val: i32 = s
        .parse()
        .map_err(|_| format!("invalid integer '{s}' for --level"))?;
    if (3..=19).contains(&val) {
        Ok(val)
    } else {
        Err(format!("unsupported --level {val}: expected 3..=19"))
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Pack {
            input_dir,
            output,
            chunk_kib,
            level,
            align_4k,
        } => {
            let mut opts = SzvdOptions::default().with_chunk_kib(chunk_kib)?;
            opts.zstd_level = level;
            opts.align_4k = align_4k;
            let info = SzvdWriter::pack_dir(&input_dir, &output, opts)
                .with_context(|| format!("failed to pack {}", input_dir.display()))?;
            println!(
                "packed {} -> {} ({} files, {} chunks, {} -> {} bytes)",
                input_dir.display(),
                output.display(),
                info.file_count,
                info.chunk_count,
                info.uncompressed_bytes,
                info.container_bytes
            );
        }
        Command::Delta {
            base,
            updated_dir,
            output,
            level,
        } => {
            let base_reader = SzvdReader::open(&base)
                .with_context(|| format!("failed to open base {}", base.display()))?;
            let base_info = base_reader.info();
            let mut opts = SzvdOptions::default().with_chunk_kib(base_info.chunk_size / 1024)?;
            opts.zstd_level = level;
            let info = SzvdWriter::pack_delta(&base_reader, &updated_dir, &output, opts)
                .with_context(|| format!("failed to create delta {}", output.display()))?;
            println!(
                "delta {} (base {}) -> {} ({} files, {} whiteouts, {} parent_refs, {} bytes)",
                updated_dir.display(),
                base.display(),
                output.display(),
                info.file_count,
                info.whiteout_count,
                info.parent_ref_chunks,
                info.container_bytes
            );
        }
        Command::Verify { file, base } => {
            let reader = SzvdReader::open(&file)
                .with_context(|| format!("failed to open {}", file.display()))?;
            let report = match base {
                Some(base_path) => {
                    let base_reader = SzvdReader::open(&base_path)
                        .with_context(|| format!("failed to open base {}", base_path.display()))?;
                    reader.verify_with_base(&base_reader)?
                }
                None => reader.verify()?,
            };
            println!(
                "verified {}: {} files, {} chunks, {} bytes, merkle={}, root={}",
                file.display(),
                report.files_verified,
                report.chunks_verified,
                report.bytes_verified,
                report.merkle_verified,
                hex(&report.root_hash)
            );
        }
        Command::Info { file } => {
            let reader = SzvdReader::open(&file)
                .with_context(|| format!("failed to open {}", file.display()))?;
            print_info(&file, &reader.info());
        }
        Command::Extract {
            file,
            overlays,
            output,
        } => {
            let base = Arc::new(
                SzvdReader::open(&file)
                    .with_context(|| format!("failed to open base {}", file.display()))?,
            );
            let mut layers: Vec<Arc<dyn TitleVfs>> = vec![base];
            for ov in &overlays {
                let reader = Arc::new(
                    SzvdReader::open(ov)
                        .with_context(|| format!("failed to open overlay {}", ov.display()))?,
                );
                layers.push(reader);
            }
            let layered = LayeredVfs::new(layers)?;
            layered
                .verify()
                .context("integrity check failed before extract")?;
            let count = szvd_extract(&layered, &output)
                .with_context(|| format!("failed to extract to {}", output.display()))?;
            if count == 0 && layered.read_dir("")?.is_empty() {
                // Empty containers are valid; keep deterministic output.
            }
            println!(
                "extracted {} file(s) from {} (+ {} overlay(s)) -> {}",
                count,
                file.display(),
                overlays.len(),
                output.display()
            );
        }
    }
    if std::env::var_os("NYXIA_PACK_FAIL_CHECK").is_some() {
        bail!("unreachable");
    }
    Ok(())
}

fn print_info(path: &std::path::Path, info: &SzvdInfo) {
    println!("path: {}", path.display());
    println!("version: {}", info.version);
    println!("flags: {:#06x}", info.flags);
    println!("chunk_size: {} bytes", info.chunk_size);
    println!("files: {}", info.file_count);
    println!("dirs: {}", info.dir_count);
    println!("whiteouts: {}", info.whiteout_count);
    println!(
        "chunks: {} (zero={}, raw={}, zstd={}, parent_ref={})",
        info.chunk_count,
        info.zero_chunks,
        info.raw_chunks,
        info.zstd_chunks,
        info.parent_ref_chunks
    );
    println!("uncompressed_bytes: {}", info.uncompressed_bytes);
    println!(
        "compressed_payload_bytes: {}",
        info.compressed_payload_bytes
    );
    println!("container_bytes: {}", info.container_bytes);
    println!("root_hash: {}", hex(&info.root_hash));
    println!("parent_root_hash: {}", hex(&info.parent_root_hash));
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}
