//! `picture` tool: list PNG pictures with mean brightness, or return one PNG
//! picture as MCP `image` content (optionally scaled down).

use std::fmt::Write as _;

use serde_json::{Map, Value, json};

use crate::pictures::{
    discover_png_paths_newest_first, inspect_png, inspect_png_header, load_picture_for_mcp,
};
use crate::protocol::{CallToolResult, ToolDefinition};
use crate::sandbox::RunsRoot;

use super::{
    opt_bool, opt_str, opt_u32_positive, opt_usize_clamped, read_only_annotations, req_str,
    sandbox_tool_error,
};

const DEFAULT_LIST_LIMIT: usize = 12;
const MAX_LIST_LIMIT: usize = 200;

/// MCP tool definition for `picture`.
#[must_use]
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: "picture",
        title: "Run Pictures",
        description: "List the newest PNG pictures in a run (default 12, max 200) reading dimensions from the PNG header unless brightness=true is requested (which decodes only the returned pictures for mean brightness and black-frame flags), or return one picture as MCP image content (scaled down on request via max_width / max_height) when `name` is supplied.",
        input_schema: json!({
            "type": "object",
            "properties": {
                "run": {
                    "type": "string",
                    "description": "Run folder name inside the runs directory."
                },
                "name": {
                    "type": "string",
                    "description": "Optional relative path of one PNG inside the run to return as MCP image content. Omit to list the newest PNGs."
                },
                "brightness": {
                    "type": "boolean",
                    "default": false,
                    "description": "When listing pictures (`name` omitted), decode the returned PNGs to compute mean_brightness, max_rgb, and is_black (default false: read dimensions from the PNG header only)."
                },
                "max_width": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional maximum width when returning one picture (aspect-preserving downscale, never upscales)."
                },
                "max_height": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional maximum height when returning one picture (aspect-preserving downscale, never upscales)."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIST_LIMIT,
                    "default": DEFAULT_LIST_LIMIT,
                    "description": "Maximum newest pictures to list when `name` is omitted (default 12, max 200)."
                }
            },
            "required": ["run"],
            "additionalProperties": false
        }),
        output_schema: json!({
            "type": "object",
            "properties": {
                "mode": { "type": "string", "enum": ["list", "image"] },
                "run": { "type": "string" },
                "brightness": { "type": "boolean" },
                "pictures": { "type": "array" },
                "total": { "type": "integer" },
                "returned": { "type": "integer" },
                "truncated": { "type": "boolean" },
                "name": { "type": "string" },
                "original_width": { "type": "integer" },
                "original_height": { "type": "integer" },
                "width": { "type": "integer" },
                "height": { "type": "integer" },
                "scaled": { "type": "boolean" },
                "mean_brightness": { "type": "number" },
                "max_rgb": { "type": "integer" },
                "is_black": { "type": "boolean" },
                "bytes": { "type": "integer" },
                "mime_type": { "type": "string" },
                "note": { "type": "string" }
            },
            "required": ["mode", "run"]
        }),
        annotations: read_only_annotations("Run Pictures"),
    }
}

/// Execute the `picture` tool.
#[must_use]
pub fn call(root: &RunsRoot, args: &Map<String, Value>) -> CallToolResult {
    let run = match req_str(args, "run") {
        Ok(r) => r,
        Err(err) => return err,
    };
    let name = match opt_str(args, "name") {
        Ok(Some(s)) if !s.trim().is_empty() => Some(s),
        Ok(_) => None,
        Err(err) => return err,
    };
    let include_brightness = match opt_bool(args, "brightness", false) {
        Ok(v) => v,
        Err(err) => return err,
    };
    let max_width = match opt_u32_positive(args, "max_width") {
        Ok(v) => v,
        Err(err) => return err,
    };
    let max_height = match opt_u32_positive(args, "max_height") {
        Ok(v) => v,
        Err(err) => return err,
    };
    let limit = match opt_usize_clamped(args, "limit", DEFAULT_LIST_LIMIT, 1, MAX_LIST_LIMIT) {
        Ok(v) => v,
        Err(err) => return err,
    };

    let run_dir = match root.resolve_run_dir(run) {
        Ok(d) => d,
        Err(err) => return sandbox_tool_error(err),
    };

    match name {
        None => list_pictures(root, run, &run_dir, limit, include_brightness),
        Some(pic_name) => fetch_picture(root, run, &run_dir, pic_name, max_width, max_height),
    }
}

fn list_pictures(
    root: &RunsRoot,
    run: &str,
    run_dir: &std::path::Path,
    limit: usize,
    include_brightness: bool,
) -> CallToolResult {
    let all = discover_png_paths_newest_first(root, run_dir);
    let total = all.len();
    let truncated = total > limit;
    let pictures: Vec<_> = all
        .into_iter()
        .take(limit)
        .map(|(rel, path)| {
            if include_brightness {
                inspect_png(rel, &path)
            } else {
                inspect_png_header(rel, &path)
            }
        })
        .collect();
    let returned = pictures.len();
    let note = truncated.then(|| {
        format!("picture list truncated: showing {returned} newest of {total} PNG file(s)")
    });

    let mut text = format!(
        "Pictures for {run}: {returned} newest of {total} (brightness={})\n",
        if include_brightness {
            "decoded"
        } else {
            "header_only"
        }
    );
    for pic in &pictures {
        if let Some(err) = &pic.error {
            let _ = writeln!(text, "  {} | {} bytes | error: {err}", pic.name, pic.bytes);
        } else if let Some(mb) = pic.mean_brightness {
            let black_tag = if pic.is_black == Some(true) {
                " [BLACK]"
            } else {
                ""
            };
            let _ = writeln!(
                text,
                "  {} | {}x{} | mean_brightness={mb:.2} max_rgb={}{black_tag}",
                pic.name,
                pic.width.unwrap_or(0),
                pic.height.unwrap_or(0),
                pic.max_rgb.unwrap_or(0),
            );
        } else {
            let _ = writeln!(
                text,
                "  {} | {}x{} | {} bytes",
                pic.name,
                pic.width.unwrap_or(0),
                pic.height.unwrap_or(0),
                pic.bytes,
            );
        }
    }
    if let Some(n) = &note {
        let _ = writeln!(text, "Note: {n}");
    }

    let mut structured = json!({
        "mode": "list",
        "run": run,
        "brightness": include_brightness,
        "pictures": pictures,
        "total": total,
        "returned": returned,
        "truncated": truncated,
    });
    if let Some(n) = note
        && let Some(obj) = structured.as_object_mut()
    {
        obj.insert("note".to_owned(), Value::String(n));
    }

    CallToolResult::ok_structured(text, structured)
}

fn fetch_picture(
    root: &RunsRoot,
    run: &str,
    run_dir: &std::path::Path,
    pic_name: &str,
    max_width: Option<u32>,
    max_height: Option<u32>,
) -> CallToolResult {
    let path = match root.resolve_file_in_run(run_dir, pic_name) {
        Ok(p) => p,
        Err(err) => return sandbox_tool_error(err),
    };
    let display_name =
        RunsRoot::relative_display(run_dir, &path).unwrap_or_else(|| pic_name.replace('\\', "/"));

    let encoded = match load_picture_for_mcp(display_name, &path, max_width, max_height) {
        Ok(pic) => pic,
        Err(err) => return CallToolResult::tool_error(err),
    };

    let scale_note = if encoded.scaled {
        format!(
            " (scaled from {}x{})",
            encoded.original_width, encoded.original_height
        )
    } else {
        String::new()
    };
    let black_tag = if encoded.is_black { " [BLACK]" } else { "" };
    let text = format!(
        "Picture {run}/{}: {}x{}{scale_note}, mean_brightness={:.2}, max_rgb={}{black_tag}, {} bytes",
        encoded.name,
        encoded.width,
        encoded.height,
        encoded.mean_brightness,
        encoded.max_rgb,
        encoded.bytes,
    );

    let structured = json!({
        "mode": "image",
        "run": run,
        "name": encoded.name,
        "original_width": encoded.original_width,
        "original_height": encoded.original_height,
        "width": encoded.width,
        "height": encoded.height,
        "scaled": encoded.scaled,
        "mean_brightness": encoded.mean_brightness,
        "max_rgb": encoded.max_rgb,
        "is_black": encoded.is_black,
        "bytes": encoded.bytes,
        "mime_type": "image/png",
    });

    CallToolResult::ok_image(text, encoded.base64_png, "image/png", structured)
}
