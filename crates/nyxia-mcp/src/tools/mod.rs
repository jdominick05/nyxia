//! Tool handler registry, JSON schemas, and argument helpers.

pub mod compare;
pub mod faults;
pub mod frame_inspect;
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
        frame_inspect::definition(),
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
    type DefFn = fn() -> ToolDefinition;
    type CallFn = fn(&RunsRoot, &Map<String, Value>) -> CallToolResult;

    let (def_fn, call_fn): (DefFn, CallFn) = match name {
        "runs" => (runs::definition, runs::call),
        "overview" => (overview::definition, overview::call),
        "verdict" => (verdict::definition, verdict::call),
        "frame_inspect" => (frame_inspect::definition, frame_inspect::call),
        "frames" => (frames::definition, frames::call),
        "skips" => (skips::definition, skips::call),
        "faults" => (faults::definition, faults::call),
        "memory" => (memory::definition, memory::call),
        "log" => (log::definition, log::call),
        "compare" => (compare::definition, compare::call),
        "picture" => (picture::definition, picture::call),
        "shader" => (shader::definition, shader::call),
        _ => return None,
    };
    if !args.is_empty()
        && let Err(err) = reject_unknown_args(name, &def_fn().input_schema, args)
    {
        return Some(err);
    }
    Some(call_fn(root, args))
}

fn reject_unknown_args(
    tool_name: &str,
    input_schema: &Value,
    args: &Map<String, Value>,
) -> Result<(), CallToolResult> {
    if input_schema
        .get("additionalProperties")
        .and_then(Value::as_bool)
        != Some(false)
    {
        return Ok(());
    }
    let allowed = input_schema.get("properties").and_then(Value::as_object);
    let mut unknown: Vec<&str> = args
        .keys()
        .filter(|k| allowed.is_none_or(|props| !props.contains_key(k.as_str())))
        .map(String::as_str)
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    let mut allowed_names: Vec<&str> = allowed
        .map(|props| props.keys().map(String::as_str).collect())
        .unwrap_or_default();
    allowed_names.sort_unstable();
    let joined_unknown = unknown.join(", ");
    let joined_allowed = allowed_names.join(", ");
    Err(CallToolResult::tool_error(format!(
        "unknown argument(s) for '{tool_name}': {joined_unknown} (allowed: {joined_allowed})"
    )))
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
