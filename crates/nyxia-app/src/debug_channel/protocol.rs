//! Wire framing, protocol versioning, and request/response envelopes for the local debug channel.

use std::time::Duration;

use nyxia_os::{LocalIpcStream, OsResult, read_exact_timeout, write_all_timeout};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Current wire protocol version reported in every response envelope.
pub(crate) const PROTOCOL_VERSION: u32 = 1;

/// Hard maximum size of one incoming request payload (64 KiB), enforced before allocation.
pub(crate) const MAX_REQUEST_BYTES: usize = 64 * 1024;

/// Hard maximum size of one outgoing response payload (4 MiB).
pub(crate) const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Request methods implemented in protocol version 1.
pub(crate) const SUPPORTED_METHODS: &[&str] = &["ping", "run_state", "counters"];

/// Validated incoming JSON request envelope.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ParsedRequest {
    pub(crate) id: Value,
    pub(crate) method: String,
    pub(crate) params: Value,
}

/// Failure while parsing a request payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RequestParseError {
    /// Syntactically invalid JSON or non-object top-level JSON value (closes connection).
    InvalidJson(&'static str),
    /// Syntactically valid JSON object missing a valid `method` or scalar `id` (connection stays open).
    InvalidRequest { id: Value, detail: &'static str },
}

/// Outgoing JSON response envelope.
///
/// Every response (success or error) carries `protocol_version` so both older and newer clients
/// can detect version support on the very first answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ResponseEnvelope {
    pub(crate) protocol_version: u32,
    pub(crate) id: Value,
    pub(crate) ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) detail: Option<String>,
}

impl ResponseEnvelope {
    pub(crate) fn ok(id: Value, result: Value) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            id,
            ok: true,
            result: Some(result),
            error: None,
            detail: None,
        }
    }

    pub(crate) fn err(id: Value, error: &str, detail: &'static str) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            id,
            ok: false,
            result: None,
            error: Some(error.to_string()),
            detail: Some(detail.to_string()),
        }
    }
}

fn is_valid_request_id(value: &Value) -> bool {
    matches!(value, Value::Null | Value::Number(_) | Value::String(_))
}

/// Parse one raw UTF-8 JSON request payload into a [`ParsedRequest`].
pub(crate) fn parse_request_bytes(payload: &[u8]) -> Result<ParsedRequest, RequestParseError> {
    let value: Value = serde_json::from_slice(payload)
        .map_err(|_| RequestParseError::InvalidJson("request payload is not valid UTF-8 JSON"))?;
    let Value::Object(mut map) = value else {
        return Err(RequestParseError::InvalidJson(
            "request payload must be a JSON object",
        ));
    };

    let id = map.remove("id").unwrap_or(Value::Null);
    if !is_valid_request_id(&id) {
        return Err(RequestParseError::InvalidRequest {
            id: Value::Null,
            detail: "request 'id' must be null, a number, or a string",
        });
    }

    let Some(method_val) = map.remove("method") else {
        return Err(RequestParseError::InvalidRequest {
            id,
            detail: "request is missing required 'method' string",
        });
    };
    let Value::String(method) = method_val else {
        return Err(RequestParseError::InvalidRequest {
            id,
            detail: "request 'method' must be a string",
        });
    };
    if method.is_empty() {
        return Err(RequestParseError::InvalidRequest {
            id,
            detail: "request 'method' must not be empty",
        });
    }

    let params = map.remove("params").unwrap_or(Value::Null);
    Ok(ParsedRequest { id, method, params })
}

/// Encode and write one length-prefixed JSON frame (`[len: u32 LE][payload]`).
///
/// If the serialized payload exceeds `max_bytes`, replaces it with a compact
/// `response_too_large` error envelope preserving `protocol_version` and `id`.
pub(crate) fn write_response_frame_with_limit(
    stream: &dyn LocalIpcStream,
    response: &ResponseEnvelope,
    max_bytes: usize,
    timeout: Duration,
) -> OsResult<()> {
    let mut payload = serde_json::to_vec(response).unwrap_or_else(|_| {
        serde_json::to_vec(&ResponseEnvelope::err(
            response.id.clone(),
            "internal_error",
            "failed to serialize response",
        ))
        .unwrap_or_default()
    });
    if payload.len() > max_bytes {
        let fallback = ResponseEnvelope::err(
            response.id.clone(),
            "response_too_large",
            "serialized response exceeds maximum frame size",
        );
        payload = serde_json::to_vec(&fallback).unwrap_or_default();
    }
    write_raw_frame(stream, &payload, timeout)
}

/// Write one length-prefixed raw frame (`[len: u32 LE][payload]`).
pub(crate) fn write_raw_frame(
    stream: &dyn LocalIpcStream,
    payload: &[u8],
    timeout: Duration,
) -> OsResult<()> {
    let len_u32 = u32::try_from(payload.len()).unwrap_or(u32::MAX);
    let mut framed = Vec::with_capacity(4 + payload.len());
    framed.extend_from_slice(&len_u32.to_le_bytes());
    framed.extend_from_slice(payload);
    write_all_timeout(stream, &framed, timeout)
}

/// Read one length-prefixed response frame up to `max_bytes` (used by tests/clients).
#[cfg(test)]
pub(crate) fn read_framed_payload(
    stream: &dyn LocalIpcStream,
    max_bytes: usize,
    timeout: Duration,
) -> OsResult<Vec<u8>> {
    let deadline = std::time::Instant::now() + timeout;
    let mut header = [0u8; 4];
    read_exact_timeout(stream, &mut header, timeout)?;
    let len = u32::from_le_bytes(header) as usize;
    if len == 0 || len > max_bytes {
        return Err(nyxia_os::OsError::InvalidArgument(
            "response frame length out of bounds",
        ));
    }
    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
    let mut payload = vec![0u8; len];
    read_exact_timeout(stream, &mut payload, remaining)?;
    Ok(payload)
}

/// Read the remaining bytes of a partially-read 4-byte length header and validate the frame length.
pub(crate) fn finish_request_header(
    stream: &dyn LocalIpcStream,
    header: &mut [u8; 4],
    have: usize,
    timeout: Duration,
) -> OsResult<usize> {
    if have < 4 {
        read_exact_timeout(stream, &mut header[have..], timeout)?;
    }
    Ok(u32::from_le_bytes(*header) as usize)
}
