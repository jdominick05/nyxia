//! CLI for `.szvd` v1 seekable Zstd virtual disk containers.

use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use nyxia_vfs::{
    LayeredVfs, MAX_THREADS, ProgressPhase, ProgressSnapshot, SzvdInfo, SzvdOptions, SzvdReader,
    SzvdWriter, TitleVfs, szvd_extract,
};

const PROGRESS_INTERVAL: Duration = Duration::from_millis(250);

#[derive(Debug, Parser)]
#[command(
    name = "nyxia-pack",
    about = "Manage .szvd v1 seekable Zstd virtual disks"
)]
struct Cli {
    /// Suppress live progress output on stderr.
    #[arg(short = 'q', long = "quiet", global = true)]
    quiet: bool,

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
        /// Zstd compression level (1..=19).
        #[arg(long = "level", default_value_t = 3, value_parser = parse_level)]
        level: i32,
        /// Align physical chunk offsets to 4096-byte boundaries.
        #[arg(long = "align-4k")]
        align_4k: bool,
        /// Worker thread count (defaults to available CPU parallelism).
        #[arg(long = "threads", value_parser = parse_threads)]
        threads: Option<usize>,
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
        /// Zstd compression level (1..=19).
        #[arg(long = "level", default_value_t = 3, value_parser = parse_level)]
        level: i32,
        /// Worker thread count (defaults to available CPU parallelism).
        #[arg(long = "threads", value_parser = parse_threads)]
        threads: Option<usize>,
    },
    /// Verify header/footer CRC-32C, BLAKE3 Merkle tree, and chunk payloads.
    Verify {
        /// .szvd container to verify.
        file: PathBuf,
        /// Optional base .szvd container when verifying a delta layer.
        #[arg(long = "base")]
        base: Option<PathBuf>,
        /// Worker thread count (defaults to available CPU parallelism).
        #[arg(long = "threads", value_parser = parse_threads)]
        threads: Option<usize>,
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
    if (1..=19).contains(&val) {
        Ok(val)
    } else {
        Err(format!("unsupported --level {val}: expected 1..=19"))
    }
}

fn parse_threads(s: &str) -> Result<usize, String> {
    let val: usize = s
        .parse()
        .map_err(|_| format!("invalid integer '{s}' for --threads"))?;
    if (1..=MAX_THREADS).contains(&val) {
        Ok(val)
    } else {
        Err(format!(
            "unsupported --threads {val}: expected 1..={MAX_THREADS}"
        ))
    }
}

struct ProgressPrinter {
    quiet: bool,
    is_pack: bool,
    transfer_start: Option<Instant>,
    last_print: Option<Instant>,
    last_phase: Option<ProgressPhase>,
    last_line_len: usize,
    last_snapshot: Option<ProgressSnapshot>,
}

impl ProgressPrinter {
    fn new(quiet: bool, is_pack: bool) -> Self {
        Self {
            quiet,
            is_pack,
            transfer_start: None,
            last_print: None,
            last_phase: None,
            last_line_len: 0,
            last_snapshot: None,
        }
    }

    fn update(&mut self, snap: &ProgressSnapshot) {
        if self.quiet {
            return;
        }
        if matches!(
            snap.phase,
            ProgressPhase::Packing | ProgressPhase::Verifying
        ) && self.transfer_start.is_none()
        {
            self.transfer_start = Some(Instant::now());
        }
        self.last_snapshot = Some(*snap);

        let phase_changed = self.last_phase != Some(snap.phase);
        let due = self
            .last_print
            .is_none_or(|t| t.elapsed() >= PROGRESS_INTERVAL);
        if !phase_changed && !due {
            return;
        }
        self.emit_line(snap, false);
        self.last_print = Some(Instant::now());
        self.last_phase = Some(snap.phase);
    }

    fn finish(&mut self) {
        if self.quiet {
            return;
        }
        if let Some(snap) = self.last_snapshot {
            self.emit_line(&snap, true);
        }
    }

    fn emit_line(&mut self, snap: &ProgressSnapshot, newline: bool) {
        let phase_label = match snap.phase {
            ProgressPhase::Scanning => "scan",
            ProgressPhase::Packing => "pack",
            ProgressPhase::Finalizing => "finalize",
            ProgressPhase::Verifying => "verify",
        };
        let pct = if snap.bytes_total > 0 {
            (snap.bytes_done as f64 / snap.bytes_total as f64) * 100.0
        } else if matches!(
            snap.phase,
            ProgressPhase::Finalizing | ProgressPhase::Verifying
        ) {
            100.0
        } else {
            0.0
        };

        let elapsed_secs = self
            .transfer_start
            .map_or(0.0, |t| t.elapsed().as_secs_f64());
        let mb_per_sec = if elapsed_secs > 0.001 && snap.bytes_done > 0 {
            (snap.bytes_done as f64) / (1_000_000.0 * elapsed_secs)
        } else {
            0.0
        };

        let eta = if snap.bytes_total > 0 && snap.bytes_done >= snap.bytes_total {
            "00:00".to_string()
        } else if snap.bytes_done > 0 && elapsed_secs > 0.05 && snap.bytes_total > snap.bytes_done {
            let rate = (snap.bytes_done as f64) / elapsed_secs;
            let rem = ((snap.bytes_total - snap.bytes_done) as f64) / rate;
            format_eta(rem)
        } else {
            "--:--".to_string()
        };

        let mut line = if self.is_pack {
            let ratio_pct = if snap.bytes_done > 0 {
                (snap.written_bytes as f64 / snap.bytes_done as f64) * 100.0
            } else {
                100.0
            };
            format!(
                "[{phase_label}] {pct:5.1}% | {} / {} | {mb_per_sec:6.1} MB/s | ratio {ratio_pct:5.1}% | ETA {eta}",
                format_iec_bytes(snap.bytes_done),
                format_iec_bytes(snap.bytes_total),
            )
        } else {
            format!(
                "[{phase_label}] {pct:5.1}% | {} / {} | {mb_per_sec:6.1} MB/s | ETA {eta}",
                format_iec_bytes(snap.bytes_done),
                format_iec_bytes(snap.bytes_total),
            )
        };

        let cur_len = line.len();
        if cur_len < self.last_line_len {
            line.push_str(&" ".repeat(self.last_line_len - cur_len));
        }
        self.last_line_len = cur_len;

        if newline {
            eprintln!("\r{line}");
        } else {
            eprint!("\r{line}");
            let _ = io::stderr().flush();
        }
    }
}

fn format_iec_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn format_eta(seconds: f64) -> String {
    let total = seconds.round().max(0.0) as u64;
    let hours = total / 3600;
    let mins = (total % 3600) / 60;
    let secs = total % 60;
    if hours > 0 {
        format!("{hours:02}:{mins:02}:{secs:02}")
    } else {
        format!("{mins:02}:{secs:02}")
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let quiet = cli.quiet;
    match cli.command {
        Command::Pack {
            input_dir,
            output,
            chunk_kib,
            level,
            align_4k,
            threads,
        } => {
            let mut opts = SzvdOptions::default()
                .with_chunk_kib(chunk_kib)?
                .with_threads(threads);
            opts.zstd_level = level;
            opts.align_4k = align_4k;
            let mut printer = ProgressPrinter::new(quiet, true);
            let info =
                SzvdWriter::pack_dir_with_progress(&input_dir, &output, opts, None, |snap| {
                    printer.update(snap);
                })
                .with_context(|| format!("failed to pack {}", input_dir.display()))?;
            printer.finish();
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
            threads,
        } => {
            let base_reader = SzvdReader::open(&base)
                .with_context(|| format!("failed to open base {}", base.display()))?;
            let base_info = base_reader.info();
            let mut opts = SzvdOptions::default()
                .with_chunk_kib(base_info.chunk_size / 1024)?
                .with_threads(threads);
            opts.zstd_level = level;
            let mut printer = ProgressPrinter::new(quiet, true);
            let info = SzvdWriter::pack_delta_with_progress(
                &base_reader,
                &updated_dir,
                &output,
                opts,
                None,
                |snap| {
                    printer.update(snap);
                },
            )
            .with_context(|| format!("failed to create delta {}", output.display()))?;
            printer.finish();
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
        Command::Verify {
            file,
            base,
            threads,
        } => {
            let reader = SzvdReader::open(&file)
                .with_context(|| format!("failed to open {}", file.display()))?;
            let mut printer = ProgressPrinter::new(quiet, false);
            let report = match base {
                Some(base_path) => {
                    let base_reader = SzvdReader::open(&base_path)
                        .with_context(|| format!("failed to open base {}", base_path.display()))?;
                    reader.verify_with_base_progress(&base_reader, threads, None, |snap| {
                        printer.update(snap);
                    })?
                }
                None => reader.verify_with_progress(threads, None, |snap| {
                    printer.update(snap);
                })?,
            };
            printer.finish();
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
