//! `nyxia-mcp`: read-only MCP `2025-11-25` stdio server for Nyxia run folders.
//!
//! Protocol messages go strictly to `stdout`; all server diagnostics go to `stderr`.

use std::io::{self, ErrorKind};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use nyxia_mcp::protocol::LATEST_PROTOCOL_VERSION;
use nyxia_mcp::sandbox::RunsRoot;
use nyxia_mcp::server::McpServer;

/// Read-only Model Context Protocol (MCP) server for inspecting Nyxia runs.
#[derive(Debug, Parser)]
#[command(
    name = "nyxia-mcp",
    version,
    about = "Read-only MCP stdio server for finished and running Nyxia run folders"
)]
struct Cli {
    /// Directory containing one subfolder per run (stderr.log, summary.json, mem.csv, *.png).
    #[arg(long = "runs", value_name = "FOLDER")]
    runs: PathBuf,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let root = match RunsRoot::open(&cli.runs) {
        Ok(root) => root,
        Err(err) => {
            eprintln!("[nyxia-mcp] error: {err}");
            return ExitCode::from(2);
        }
    };

    let clock = nyxia_os::default_clock();
    let started_ns = clock.now_nanos();
    eprintln!("[nyxia-mcp] ready protocol={LATEST_PROTOCOL_VERSION} mode=read-only");

    let mut server = McpServer::new(root);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let result = server.serve_io(stdin.lock(), stdout.lock());

    let elapsed_ms = clock.now_nanos().saturating_sub(started_ns) / 1_000_000;
    match result {
        Ok(()) => {
            eprintln!("[nyxia-mcp] shutdown ok elapsed_ms={elapsed_ms}");
            ExitCode::SUCCESS
        }
        Err(err) if err.kind() == ErrorKind::BrokenPipe => {
            eprintln!("[nyxia-mcp] shutdown peer_closed elapsed_ms={elapsed_ms}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("[nyxia-mcp] io error after {elapsed_ms}ms: {err}");
            ExitCode::FAILURE
        }
    }
}
