//! `shader` tool: report chunk names and sizes of a shader container file
//! inside the runs folder (no translation).

use std::fmt::Write as _;

use serde_json::{Map, Value, json};

use crate::protocol::{CallToolResult, ToolDefinition};
use crate::sandbox::RunsRoot;
use crate::shader_chunks::inspect_shader_file;

use super::{opt_str, read_only_annotations, req_str, sandbox_tool_error};

/// MCP tool definition for `shader`.
#[must_use]
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: "shader",
        title: "Inspect Shader Container Chunks",
        description: "Inspect a shader container file (DXBC, NYXS, XBCH, FSSM, or NYXCAP) inside the runs folder and report its chunk names and byte sizes only. Does not translate or disassemble shaders.",
        input_schema: json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the shader container file, relative to the runs folder (or relative to `run` when `run` is specified)."
                },
                "run": {
                    "type": "string",
                    "description": "Optional run folder name; when given, `path` is resolved inside that run."
                }
            },
            "required": ["path"],
            "additionalProperties": false
        }),
        output_schema: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "format": { "type": "string" },
                "file_bytes": { "type": "integer" },
                "total_chunks": { "type": "integer" },
                "truncated": { "type": "boolean" },
                "chunks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": { "type": "string" },
                            "size": { "type": "integer" },
                            "offset": { "type": "integer" },
                            "truncated": { "type": "boolean" }
                        },
                        "required": ["name", "size", "offset"]
                    }
                },
                "note": { "type": "string" }
            },
            "required": ["path", "format", "file_bytes", "total_chunks", "truncated", "chunks"]
        }),
        annotations: read_only_annotations("Inspect Shader Container Chunks"),
    }
}

/// Execute the `shader` tool.
#[must_use]
pub fn call(root: &RunsRoot, args: &Map<String, Value>) -> CallToolResult {
    let raw_path = match req_str(args, "path") {
        Ok(p) => p,
        Err(err) => return err,
    };
    let run = match opt_str(args, "run") {
        Ok(Some(r)) if !r.trim().is_empty() => Some(r),
        Ok(_) => None,
        Err(err) => return err,
    };

    let resolved = match run {
        Some(run_name) => {
            let run_dir = match root.resolve_run_dir(run_name) {
                Ok(d) => d,
                Err(err) => return sandbox_tool_error(err),
            };
            match root.resolve_file_in_run(&run_dir, raw_path) {
                Ok(p) => p,
                Err(err) => return sandbox_tool_error(err),
            }
        }
        None => match root.resolve_file_in_root(raw_path) {
            Ok(p) => p,
            Err(err) => return sandbox_tool_error(err),
        },
    };

    let display_path = RunsRoot::relative_display(root.root_path(), &resolved)
        .unwrap_or_else(|| raw_path.replace('\\', "/"));

    let report = match inspect_shader_file(&resolved) {
        Ok(r) => r,
        Err(err) => return CallToolResult::tool_error(err),
    };

    let mut text = format!(
        "Shader container {display_path}: format={} file_bytes={} chunks={}\n",
        report.format, report.file_bytes, report.total_chunks
    );
    for ch in &report.chunks {
        let trunc = if ch.truncated { " [TRUNCATED]" } else { "" };
        let _ = writeln!(
            text,
            "  {} size={} offset={}{trunc}",
            ch.name, ch.size, ch.offset
        );
    }
    if let Some(n) = &report.note {
        let _ = writeln!(text, "Note: {n}");
    }

    let mut structured = json!({
        "path": display_path,
        "format": report.format,
        "file_bytes": report.file_bytes,
        "total_chunks": report.total_chunks,
        "truncated": report.truncated,
        "chunks": report.chunks,
    });
    if let Some(n) = report.note
        && let Some(obj) = structured.as_object_mut()
    {
        obj.insert("note".to_owned(), Value::String(n));
    }

    CallToolResult::ok_structured(text, structured)
}
