//! Model Context Protocol (MCP) 2025-11-25 JSON-RPC 2.0 wire types and framing.
//!
//! Follows the official MCP specification revision `2025-11-25`
//! (<https://modelcontextprotocol.io/specification/2025-11-25>):
//! - Base Protocol: JSON-RPC 2.0 requests, responses, notifications; request `id`
//!   must be a string or integer and must not be `null`; JSON-RPC batch arrays
//!   were removed in `2025-06-18` and are rejected with `-32600 Invalid Request`.
//! - Transport (`stdio`): newline-delimited single-line UTF-8 JSON messages on
//!   `stdin`/`stdout`, with no embedded newlines and all server logs on `stderr`.
//! - Lifecycle: `initialize` version negotiation and `notifications/initialized`.
//! - Utilities: `ping` (empty object `{}` result) and `notifications/cancelled`.
//! - Server Tools: `tools/list` (`inputSchema`, `outputSchema`, `annotations`)
//!   and `tools/call` (`content` text/image blocks, `structuredContent`, and
//!   `isError` for tool execution errors vs JSON-RPC errors for protocol errors).

use serde::Serialize;
use serde_json::{Map, Value, json};

/// Latest MCP protocol revision implemented by this server.
pub const LATEST_PROTOCOL_VERSION: &str = "2025-11-25";

/// All MCP protocol revisions accepted during `initialize` version negotiation.
/// Both `2025-11-25` and `2025-06-18` share the `initialize` /
/// `notifications/initialized` lifecycle, `structuredContent` tool outputs,
/// and the removal of JSON-RPC batching.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-11-25", "2025-06-18"];

/// Standard JSON-RPC 2.0 error codes used by MCP protocol errors.
pub const ERR_PARSE_ERROR: i64 = -32700;
/// JSON-RPC 2.0 Invalid Request error code.
pub const ERR_INVALID_REQUEST: i64 = -32600;
/// JSON-RPC 2.0 Method Not Found error code.
pub const ERR_METHOD_NOT_FOUND: i64 = -32601;
/// JSON-RPC 2.0 Invalid Params error code.
pub const ERR_INVALID_PARAMS: i64 = -32602;
/// JSON-RPC 2.0 Internal Error code.
pub const ERR_INTERNAL_ERROR: i64 = -32603;

/// Validated MCP request identifier (`string | integer`, never `null`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestId {
    /// String identifier.
    Str(String),
    /// Signed integer identifier.
    Int(i64),
    /// Unsigned integer identifier.
    Uint(u64),
}

impl RequestId {
    /// Convert back to a `serde_json::Value` for response serialization.
    #[must_use]
    pub fn to_value(&self) -> Value {
        match self {
            Self::Str(s) => Value::String(s.clone()),
            Self::Int(n) => json!(*n),
            Self::Uint(n) => json!(*n),
        }
    }

    fn parse(val: &Value) -> Option<Self> {
        match val {
            Value::String(s) => Some(Self::Str(s.clone())),
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Some(Self::Int(i))
                } else {
                    n.as_u64().map(Self::Uint)
                }
            }
            // Per MCP 2025-11-25 Base Protocol, request IDs MUST NOT be `null`
            // (and booleans, floats, arrays, or objects are not valid IDs).
            _ => None,
        }
    }
}

/// Incoming parsed JSON-RPC 2.0 message after wire validation.
#[derive(Debug, Clone)]
pub enum IncomingMessage {
    /// A JSON-RPC 2.0 request expecting exactly one response.
    Request {
        /// Request identifier to echo in the response.
        id: RequestId,
        /// Method name.
        method: String,
        /// Optional named parameter object.
        params: Option<Map<String, Value>>,
    },
    /// A JSON-RPC 2.0 notification (no `id` member); MUST NOT receive a response.
    Notification {
        /// Method name.
        method: String,
        /// Optional named parameter object.
        params: Option<Map<String, Value>>,
    },
}

/// A protocol-level JSON-RPC 2.0 error response.
#[derive(Debug, Clone, Serialize)]
pub struct JsonRpcErrorResponse {
    /// Always `"2.0"`.
    pub jsonrpc: &'static str,
    /// Echoed request ID, or `null` if the request ID could not be determined.
    pub id: Value,
    /// JSON-RPC error object.
    pub error: JsonRpcErrorObject,
}

/// JSON-RPC 2.0 `error` payload.
#[derive(Debug, Clone, Serialize)]
pub struct JsonRpcErrorObject {
    /// Numeric JSON-RPC error code.
    pub code: i64,
    /// Short human-readable description.
    pub message: String,
    /// Optional structured error details.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// A successful JSON-RPC 2.0 response.
#[derive(Debug, Clone, Serialize)]
pub struct JsonRpcResultResponse {
    /// Always `"2.0"`.
    pub jsonrpc: &'static str,
    /// Echoed request ID.
    pub id: Value,
    /// Method result object.
    pub result: Value,
}

/// Outgoing JSON-RPC 2.0 message written as one single-line JSON frame.
#[derive(Debug, Clone)]
pub enum OutgoingMessage {
    /// Success response.
    Result(JsonRpcResultResponse),
    /// Protocol error response.
    Error(JsonRpcErrorResponse),
}

impl OutgoingMessage {
    /// Build a success response for `id`.
    #[must_use]
    pub fn ok(id: &RequestId, result: Value) -> Self {
        Self::Result(JsonRpcResultResponse {
            jsonrpc: "2.0",
            id: id.to_value(),
            result,
        })
    }

    /// Build a protocol error response for `id` (or `null` when unknown).
    #[must_use]
    pub fn err(id: Option<&RequestId>, code: i64, message: impl Into<String>) -> Self {
        Self::Error(JsonRpcErrorResponse {
            jsonrpc: "2.0",
            id: id.map_or(Value::Null, RequestId::to_value),
            error: JsonRpcErrorObject {
                code,
                message: message.into(),
                data: None,
            },
        })
    }

    /// Serialize to a single-line JSON string with no embedded newlines, as
    /// required by the MCP `stdio` transport specification.
    #[must_use]
    pub fn to_json_line(&self) -> String {
        match self {
            Self::Result(r) => serde_json::to_string(r).unwrap_or_else(|_| {
                "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"serialization failed\"}}".to_owned()
            }),
            Self::Error(e) => serde_json::to_string(e).unwrap_or_else(|_| {
                "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"serialization failed\"}}".to_owned()
            }),
        }
    }
}

/// MCP `ToolAnnotations` hints advertised in `tools/list`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolAnnotations {
    /// Human-readable display title.
    pub title: &'static str,
    /// `true`: tool never modifies any state or file.
    pub read_only_hint: bool,
    /// `false`: tool never performs destructive updates.
    pub destructive_hint: bool,
    /// `true`: calling repeatedly with the same arguments has no extra side effect.
    pub idempotent_hint: bool,
    /// `false`: tool interacts only with the local runs folder, never external systems.
    pub open_world_hint: bool,
}

/// MCP `Tool` entry returned by `tools/list`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolDefinition {
    /// Unique tool name.
    pub name: &'static str,
    /// Human-readable title.
    pub title: &'static str,
    /// Concise description of what the tool returns and its limits.
    pub description: &'static str,
    /// JSON Schema for tool arguments.
    pub input_schema: Value,
    /// JSON Schema for `structuredContent` on successful calls.
    pub output_schema: Value,
    /// Behavioral annotations (all tools here are read-only and local).
    pub annotations: ToolAnnotations,
}

/// One content block in an MCP `CallToolResult`.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ContentBlock {
    /// Plain text content block.
    Text {
        /// Human-readable text.
        text: String,
    },
    /// Base64-encoded image content block.
    Image {
        /// Base64-encoded image bytes.
        data: String,
        /// MIME type such as `"image/png"`.
        #[serde(rename = "mimeType")]
        mime_type: &'static str,
    },
}

/// Result of executing a tool (`CallToolResult` in MCP `2025-11-25`).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CallToolResult {
    /// Human-readable and/or image content blocks.
    pub content: Vec<ContentBlock>,
    /// Machine-readable structured payload matching the tool's `outputSchema`.
    /// Omitted on tool execution errors (`is_error == true`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structured_content: Option<Value>,
    /// Set to `true` for tool execution errors (domain/input/file failures);
    /// omitted on success.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
}

impl CallToolResult {
    /// Construct a successful text + structured tool result.
    #[must_use]
    pub fn ok_structured(text: String, structured: Value) -> Self {
        Self {
            content: vec![ContentBlock::Text { text }],
            structured_content: Some(structured),
            is_error: None,
        }
    }

    /// Construct a successful result containing a text summary, an image block,
    /// and matching structured metadata.
    #[must_use]
    pub fn ok_image(
        text: String,
        base64_png: String,
        mime_type: &'static str,
        structured: Value,
    ) -> Self {
        Self {
            content: vec![
                ContentBlock::Text { text },
                ContentBlock::Image {
                    data: base64_png,
                    mime_type,
                },
            ],
            structured_content: Some(structured),
            is_error: None,
        }
    }

    /// Construct a tool execution error (`isError: true`).
    #[must_use]
    pub fn tool_error(message: impl Into<String>) -> Self {
        Self {
            content: vec![ContentBlock::Text {
                text: message.into(),
            }],
            structured_content: None,
            is_error: Some(true),
        }
    }
}

/// Negotiate the protocol version according to MCP `2025-11-25` Lifecycle:
/// - If the client's requested version is supported, echo it back.
/// - Otherwise respond with the latest version supported by this server.
#[must_use]
pub fn negotiate_protocol_version(requested: &str) -> &'static str {
    for &supported in SUPPORTED_PROTOCOL_VERSIONS {
        if supported == requested {
            return supported;
        }
    }
    LATEST_PROTOCOL_VERSION
}

/// Parse one raw line from `stdin` into either an [`IncomingMessage`] or an
/// immediate JSON-RPC protocol error response.
///
/// Enforces MCP `2025-11-25` wire rules:
/// - Invalid UTF-8 or malformed JSON -> `-32700 Parse error`.
/// - JSON array (JSON-RPC batch) -> `-32600 Invalid Request` (batching was
///   removed from MCP in `2025-06-18` and remains absent in `2025-11-25`).
/// - Non-object JSON or wrong `"jsonrpc"` version -> `-32600 Invalid Request`.
/// - `"id": null` or non-string/non-integer `"id"` -> `-32600 Invalid Request`.
/// - Absent `"id"` with valid `"method"` -> Notification (no response).
/// - Non-object `"params"` -> `-32602 Invalid params`.
pub fn parse_message_bytes(line: &[u8]) -> Result<IncomingMessage, OutgoingMessage> {
    let Ok(text) = std::str::from_utf8(line) else {
        return Err(OutgoingMessage::err(
            None,
            ERR_PARSE_ERROR,
            "Parse error: message is not valid UTF-8",
        ));
    };
    let value: Value = serde_json::from_str(text).map_err(|_| {
        OutgoingMessage::err(None, ERR_PARSE_ERROR, "Parse error: invalid JSON payload")
    })?;

    match value {
        Value::Array(_) => Err(OutgoingMessage::err(
            None,
            ERR_INVALID_REQUEST,
            "Invalid Request: JSON-RPC batching is not supported in MCP 2025-11-25",
        )),
        Value::Object(mut obj) => {
            let has_id_key = obj.contains_key("id");
            let parsed_id = if has_id_key {
                let id_val = obj.get("id").expect("checked contains_key");
                match RequestId::parse(id_val) {
                    Some(id) => Some(id),
                    None => {
                        return Err(OutgoingMessage::err(
                            None,
                            ERR_INVALID_REQUEST,
                            "Invalid Request: request id must be a string or integer and must not be null",
                        ));
                    }
                }
            } else {
                None
            };

            let valid_version = obj
                .get("jsonrpc")
                .and_then(Value::as_str)
                .is_some_and(|v| v == "2.0");
            if !valid_version {
                return Err(OutgoingMessage::err(
                    parsed_id.as_ref(),
                    ERR_INVALID_REQUEST,
                    "Invalid Request: jsonrpc must be \"2.0\"",
                ));
            }

            let Some(method) = obj.get("method").and_then(Value::as_str).map(str::to_owned) else {
                return Err(OutgoingMessage::err(
                    parsed_id.as_ref(),
                    ERR_INVALID_REQUEST,
                    "Invalid Request: method must be a string",
                ));
            };

            let params = match obj.remove("params") {
                None | Some(Value::Null) => None,
                Some(Value::Object(map)) => Some(map),
                Some(_) => {
                    // Notifications never receive an error response in JSON-RPC 2.0.
                    if parsed_id.is_none() {
                        return Ok(IncomingMessage::Notification {
                            method,
                            params: None,
                        });
                    }
                    return Err(OutgoingMessage::err(
                        parsed_id.as_ref(),
                        ERR_INVALID_PARAMS,
                        "Invalid params: params must be a JSON object",
                    ));
                }
            };

            match parsed_id {
                Some(id) => Ok(IncomingMessage::Request { id, method, params }),
                None => Ok(IncomingMessage::Notification { method, params }),
            }
        }
        _ => Err(OutgoingMessage::err(
            None,
            ERR_INVALID_REQUEST,
            "Invalid Request: JSON-RPC message must be an object",
        )),
    }
}
