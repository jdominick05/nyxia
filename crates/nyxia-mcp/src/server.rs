//! MCP `2025-11-25` server state machine and `stdio` JSON-RPC 2.0 loop.

use std::io::{BufRead, ErrorKind, Write};

use serde_json::{Map, Value, json};

use crate::protocol::{
    ERR_INVALID_PARAMS, ERR_INVALID_REQUEST, ERR_METHOD_NOT_FOUND, IncomingMessage,
    OutgoingMessage, negotiate_protocol_version, parse_message_bytes,
};
use crate::sandbox::RunsRoot;
use crate::tools::{all_tool_definitions, dispatch_tool};

/// Maximum bytes accepted for one incoming JSON-RPC line on `stdin` (16 MiB).
const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// MCP connection lifecycle state (`2025-11-25` Base Protocol > Lifecycle).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LifecycleState {
    /// Before `initialize` has been processed.
    Uninitialized,
    /// `initialize` succeeded; waiting for `notifications/initialized`.
    Initialized,
    /// `notifications/initialized` received; in normal operation.
    Ready,
}

/// Stateful, read-only MCP server operating over a confined [`RunsRoot`].
#[derive(Debug)]
pub struct McpServer {
    root: RunsRoot,
    state: LifecycleState,
    negotiated_version: Option<&'static str>,
}

impl McpServer {
    /// Create a new MCP server bound to `root`.
    #[must_use]
    pub fn new(root: RunsRoot) -> Self {
        Self {
            root,
            state: LifecycleState::Uninitialized,
            negotiated_version: None,
        }
    }

    /// Current lifecycle state.
    #[must_use]
    pub const fn state(&self) -> LifecycleState {
        self.state
    }

    /// Protocol version negotiated during `initialize`, if completed.
    #[must_use]
    pub const fn negotiated_version(&self) -> Option<&'static str> {
        self.negotiated_version
    }

    /// Process a single raw JSON-RPC message line (without trailing newline).
    ///
    /// Returns `None` for notifications (which MUST NOT receive a response),
    /// and `Some(OutgoingMessage)` for requests and protocol errors.
    #[must_use]
    pub fn handle_message_bytes(&mut self, line: &[u8]) -> Option<OutgoingMessage> {
        let parsed = match parse_message_bytes(line) {
            Ok(msg) => msg,
            Err(err_resp) => return Some(err_resp),
        };

        match parsed {
            IncomingMessage::Notification { method, params: _ } => {
                self.handle_notification(&method);
                None
            }
            IncomingMessage::Request { id, method, params } => {
                Some(self.handle_request(&id, &method, params))
            }
        }
    }

    /// Run the newline-delimited JSON-RPC 2.0 `stdio` loop until EOF on `reader`.
    ///
    /// Only valid single-line JSON-RPC responses are written to `writer`.
    pub fn serve_io<R: BufRead, W: Write>(
        &mut self,
        mut reader: R,
        mut writer: W,
    ) -> std::io::Result<()> {
        let mut buf = Vec::with_capacity(4096);
        loop {
            buf.clear();
            let (eof, oversize) = read_bounded_line(&mut reader, &mut buf, MAX_MESSAGE_BYTES)?;
            if eof && buf.is_empty() && !oversize {
                break;
            }
            if oversize {
                let err = OutgoingMessage::err(
                    None,
                    ERR_INVALID_REQUEST,
                    "Invalid Request: message exceeds 16 MiB transport limit",
                );
                write_frame(&mut writer, &err)?;
                if eof {
                    break;
                }
                continue;
            }
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            if buf.iter().all(|b| b.is_ascii_whitespace()) {
                if eof {
                    break;
                }
                continue;
            }
            if let Some(reply) = self.handle_message_bytes(&buf) {
                write_frame(&mut writer, &reply)?;
            }
            if eof {
                break;
            }
        }
        Ok(())
    }

    fn handle_notification(&mut self, method: &str) {
        match method {
            "notifications/initialized" => {
                if self.state == LifecycleState::Initialized {
                    self.state = LifecycleState::Ready;
                }
            }
            "notifications/cancelled" => {
                // Requests are synchronous and bounded; acknowledge silently per spec.
            }
            _ => {
                // Unknown notifications produce no response per JSON-RPC 2.0 / MCP.
            }
        }
    }

    fn handle_request(
        &mut self,
        id: &crate::protocol::RequestId,
        method: &str,
        params: Option<Map<String, Value>>,
    ) -> OutgoingMessage {
        match method {
            "ping" => OutgoingMessage::ok(id, json!({})),
            "initialize" => self.handle_initialize(id, params),
            "tools/list" => self.handle_tools_list(id, params),
            "tools/call" => self.handle_tools_call(id, params),
            _ => OutgoingMessage::err(
                Some(id),
                ERR_METHOD_NOT_FOUND,
                format!("Method not found: {method}"),
            ),
        }
    }

    fn handle_initialize(
        &mut self,
        id: &crate::protocol::RequestId,
        params: Option<Map<String, Value>>,
    ) -> OutgoingMessage {
        if self.state != LifecycleState::Uninitialized {
            return OutgoingMessage::err(
                Some(id),
                ERR_INVALID_REQUEST,
                "Invalid Request: server is already initialized",
            );
        }
        let Some(map) = params else {
            return OutgoingMessage::err(
                Some(id),
                ERR_INVALID_PARAMS,
                "Invalid params: initialize requires a params object",
            );
        };
        let Some(requested) = map
            .get("protocolVersion")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        else {
            return OutgoingMessage::err(
                Some(id),
                ERR_INVALID_PARAMS,
                "Invalid params: initialize requires a non-empty protocolVersion string",
            );
        };

        let negotiated = negotiate_protocol_version(requested);
        self.negotiated_version = Some(negotiated);
        self.state = LifecycleState::Initialized;

        OutgoingMessage::ok(
            id,
            json!({
                "protocolVersion": negotiated,
                "capabilities": {
                    "tools": {
                        "listChanged": false
                    }
                },
                "serverInfo": {
                    "name": "nyxia-mcp",
                    "title": "Nyxia Run Inspector",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "instructions": "Read-only inspector for local Nyxia run folders. Never modifies files, never uses the network, and never controls runs."
            }),
        )
    }

    fn handle_tools_list(
        &self,
        id: &crate::protocol::RequestId,
        params: Option<Map<String, Value>>,
    ) -> OutgoingMessage {
        if self.state == LifecycleState::Uninitialized {
            return OutgoingMessage::err(
                Some(id),
                ERR_INVALID_REQUEST,
                "Invalid Request: server must be initialized before calling tools/list",
            );
        }
        if let Some(map) = params
            && let Some(cursor) = map.get("cursor")
            && !cursor.is_null()
        {
            return OutgoingMessage::err(
                Some(id),
                ERR_INVALID_PARAMS,
                "Invalid params: unknown pagination cursor",
            );
        }
        let tools = all_tool_definitions();
        OutgoingMessage::ok(id, json!({ "tools": tools }))
    }

    fn handle_tools_call(
        &self,
        id: &crate::protocol::RequestId,
        params: Option<Map<String, Value>>,
    ) -> OutgoingMessage {
        if self.state == LifecycleState::Uninitialized {
            return OutgoingMessage::err(
                Some(id),
                ERR_INVALID_REQUEST,
                "Invalid Request: server must be initialized before calling tools/call",
            );
        }
        let Some(mut map) = params else {
            return OutgoingMessage::err(
                Some(id),
                ERR_INVALID_PARAMS,
                "Invalid params: tools/call requires a params object",
            );
        };
        let Some(tool_name) = map.get("name").and_then(Value::as_str).map(str::to_owned) else {
            return OutgoingMessage::err(
                Some(id),
                ERR_INVALID_PARAMS,
                "Invalid params: tools/call requires a string 'name'",
            );
        };
        let arguments = match map.remove("arguments") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(obj)) => obj,
            Some(_) => {
                return OutgoingMessage::err(
                    Some(id),
                    ERR_INVALID_PARAMS,
                    "Invalid params: tools/call 'arguments' must be an object",
                );
            }
        };

        // Per MCP 2025-11-25 Server Tools -> Error Handling: unknown tool names
        // are protocol errors (`-32602 Invalid params`), while failures inside a
        // valid tool return `CallToolResult` with `isError: true`.
        match dispatch_tool(&self.root, &tool_name, &arguments) {
            Some(result) => {
                let val = serde_json::to_value(&result).unwrap_or_else(|_| {
                    json!({
                        "content": [{ "type": "text", "text": "internal serialization failure" }],
                        "isError": true
                    })
                });
                OutgoingMessage::ok(id, val)
            }
            None => OutgoingMessage::err(
                Some(id),
                ERR_INVALID_PARAMS,
                format!("Unknown tool: {tool_name}"),
            ),
        }
    }
}

fn write_frame<W: Write>(writer: &mut W, msg: &OutgoingMessage) -> std::io::Result<()> {
    let line = msg.to_json_line();
    writer.write_all(line.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()
}

/// Read one `\n`-terminated line into `out` while bounding memory to `max_bytes`.
/// Returns `(reached_eof, exceeded_max_bytes)`.
fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> std::io::Result<(bool, bool)> {
    let mut oversize = false;
    loop {
        let chunk = match reader.fill_buf() {
            Ok(b) => b,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        if chunk.is_empty() {
            return Ok((true, oversize));
        }
        if let Some(pos) = chunk.iter().position(|&b| b == b'\n') {
            if !oversize {
                if out.len().saturating_add(pos) > max_bytes {
                    oversize = true;
                    out.clear();
                } else {
                    out.extend_from_slice(&chunk[..pos]);
                }
            }
            reader.consume(pos + 1);
            return Ok((false, oversize));
        }
        let len = chunk.len();
        if !oversize {
            if out.len().saturating_add(len) > max_bytes {
                oversize = true;
                out.clear();
            } else {
                out.extend_from_slice(chunk);
            }
        }
        reader.consume(len);
    }
}
