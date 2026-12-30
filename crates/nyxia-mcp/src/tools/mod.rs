//! Tool handler registry, JSON schemas, and argument helpers.

pub mod compare;
pub mod faults;
pub mod frames;
pub mod log;
pub mod memory;
pub mod overview;
pub mod picture;
pub mod runs;
pub mod shader;
pub mod skips;
pub mod verdict;

use serde_json::{Map, Value};

use crate::protocol::{CallToolResult, ToolAnnotations, ToolDefinition};
use crate::sandbox::{RunsRoot, SandboxError};

/// Shared read-only annotations for every tool exposed by `nyxia-mcp`.
#[must_use]
pub const fn read_only_annotations(title: &'static str) -> ToolAnnotations {
    ToolAnnotations {
        title,
        read_only_hint: true,
        destructive_hint: false,
        idempotent_hint: true,
        open_world_hint: false,
    }
}

/// Return the complete tool catalog for `tools/list`.
#[must_use]
pub fn all_tool_definitions() -> Vec<ToolDefinition> {
    vec![
        runs::definition(),
        overview::definition(),
        verdict::definition(),
        frames::definition(),
        skips::definition(),
        faults::definition(),
        memory::definition(),
        log::definition(),
        compare::definition(),
        picture::definition(),
        shader::definition(),
    ]
}

/// Dispatch one `tools/call` invocation by tool `name`.
///
/// Returns `None` when `name` is not a registered tool (so the server can reply
/// with JSON-RPC protocol error `-32602 Unknown tool`).
#[must_use]
pub fn dispatch_tool(
    root: &RunsRoot,
    name: &str,
    args: &Map<String, Value>,
) -> Option<CallToolResult> {
    let result = match name {
        "runs" => runs::call(root, args),
        "overview" => overview::call(root, args),
        "verdict" => verdict::call(root, args),
        "frames" => frames::call(root, args),
        "skips" => skips::call(root, args),
        "faults" => faults::call(root, args),
        "memory" => memory::call(root, args),
        "log" => log::call(root, args),
        "compare" => compare::call(root, args),
        "picture" => picture::call(root, args),
        "shader" => shader::call(root, args),
        _ => return None,
    };
    Some(result)
}

/// Extract a required non-empty string argument.
pub fn req_str<'a>(args: &'a Map<String, Value>, key: &str) -> Result<&'a str, CallToolResult> {
    match args.get(key) {
        Some(Value::String(s)) if !s.trim().is_empty() => Ok(s.as_str()),
        Some(Value::String(_)) => Err(CallToolResult::tool_error(format!(
            "argument '{key}' must not be empty"
        ))),
        Some(_) => Err(CallToolResult::tool_error(format!(
            "argument '{key}' must be a string"
        ))),
        None => Err(CallToolResult::tool_error(format!(
            "missing required argument '{key}'"
        ))),
    }
}

/// Extract an optional string argument.
pub fn opt_str<'a>(
    args: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a str>, CallToolResult> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(CallToolResult::tool_error(format!(
            "argument '{key}' must be a string"
        ))),
    }
}

/// Extract an optional non-negative `u64` argument.
pub fn opt_u64(args: &Map<String, Value>, key: &str) -> Result<Option<u64>, CallToolResult> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n.as_u64().map(Some).ok_or_else(|| {
            CallToolResult::tool_error(format!("argument '{key}' must be a non-negative integer"))
        }),
        Some(_) => Err(CallToolResult::tool_error(format!(
            "argument '{key}' must be a non-negative integer"
        ))),
    }
}

/// Extract an optional `usize` bounded to `[min, max]`, defaulting to `default`.
pub fn opt_usize_clamped(
    args: &Map<String, Value>,
    key: &str,
    default: usize,
    min: usize,
    max: usize,
) -> Result<usize, CallToolResult> {
    match opt_u64(args, key)? {
        None => Ok(default),
        Some(v) => {
            let val = usize::try_from(v).unwrap_or(usize::MAX);
            if val < min || val > max {
                return Err(CallToolResult::tool_error(format!(
                    "argument '{key}' must be between {min} and {max}"
                )));
            }
            Ok(val)
        }
    }
}

/// Extract an optional positive `u32` argument.
pub fn opt_u32_positive(
    args: &Map<String, Value>,
    key: &str,
) -> Result<Option<u32>, CallToolResult> {
    match opt_u64(args, key)? {
        None => Ok(None),
        Some(0) => Err(CallToolResult::tool_error(format!(
            "argument '{key}' must be at least 1"
        ))),
        Some(v) => u32::try_from(v).map(Some).map_err(|_| {
            CallToolResult::tool_error(format!("argument '{key}' exceeds maximum 32-bit integer"))
        }),
    }
}

/// Extract an optional finite `f64` argument.
pub fn opt_f64(args: &Map<String, Value>, key: &str) -> Result<Option<f64>, CallToolResult> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_f64()
            .filter(|v| v.is_finite())
            .map(Some)
            .ok_or_else(|| {
                CallToolResult::tool_error(format!("argument '{key}' must be a finite number"))
            }),
        Some(_) => Err(CallToolResult::tool_error(format!(
            "argument '{key}' must be a number"
        ))),
    }
}

/// Extract an optional boolean argument.
pub fn opt_bool(
    args: &Map<String, Value>,
    key: &str,
    default: bool,
) -> Result<bool, CallToolResult> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(CallToolResult::tool_error(format!(
            "argument '{key}' must be a boolean"
        ))),
    }
}

/// Convert a [`SandboxError`] into a safe, path-redacted tool error.
#[must_use]
pub fn sandbox_tool_error(err: SandboxError) -> CallToolResult {
    CallToolResult::tool_error(err.to_string())
}

/// Round an `f64` to 2 decimal places for compact output.
#[must_use]
pub fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
