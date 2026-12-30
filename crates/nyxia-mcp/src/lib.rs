//! Read-only Model Context Protocol (MCP) development server for inspecting
//! finished and running Nyxia emulator runs.
//!
//! This crate is a standalone development tool: no other workspace crate depends
//! on it, and it is excluded from release builds. It implements the MCP
//! `2025-11-25` specification over newline-delimited JSON-RPC 2.0 on `stdio`.

pub mod base64;
pub mod formats;
pub mod log_stream;
pub mod pictures;
pub mod protocol;
pub mod sandbox;
pub mod server;
pub mod shader_chunks;
pub mod summary;
pub mod tools;
pub mod verdict;
