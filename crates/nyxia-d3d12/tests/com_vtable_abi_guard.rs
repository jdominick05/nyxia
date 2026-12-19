//! Permanent Win64 COM vtable `sret` ABI regression guard.
//!
//! Under the Win64 MSVC C++ ABI used by COM vtables, methods that return structs
//! larger than 8 bytes by value receive `this` in `rcx` and a hidden caller-allocated
//! output pointer (`sret`) in `rdx`, shifting all remaining parameters right by one
//! register and returning the `sret` pointer in `rax`. Declaring a COM vtable slot in
//! Rust as returning a >8-byte struct directly by value silently corrupts the register
//! mapping unless the method uses a dual-convention `sret` signature returning `*mut T`
//! (or `*const T`).
//!
//! This zero-dependency integration test scans every `.rs` source file under
//! `crates/nyxia-d3d12/src` and `crates/nyxia-hle/src`, strips comments and string
//! literals (preserving only ABI strings immediately following `extern`), locates every
//! `struct <Name>` containing `Vtbl` and every `union <Name>` containing `Slot`, and
//! validates the return type of every `extern "win64" fn` slot — including inline
//! signatures, `Option<...>` wrappers, array-of-alias fields (`[Alias; N]`), qualified-path
//! aliases (`crate::...::Alias`), and aliases resolved across all scanned files.

use std::collections::HashMap;
use std::ffi::{c_int, c_uint, c_void};
use std::fs;
use std::mem::size_of;
use std::path::{Path, PathBuf};

use nyxia_d3d12::com::HRESULT;
use nyxia_d3d12::dxgi::LUID;
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE,
    D3D12_GPU_VIRTUAL_ADDRESS,
};

/// Minimum discovered vtable struct / slot union count to prevent silent 0-hit passes.
const MIN_EXPECTED_CONTAINERS: usize = 30;
/// Minimum discovered `extern "win64" fn` slot count to prevent silent 0-hit passes.
const MIN_EXPECTED_SLOTS: usize = 200;

/// Strict allowlist of non-pointer scalar / `<= 8`-byte `#[repr(C)]` return types
/// permitted in Win64 COM vtable slots. Every entry is backed by an explicit
/// `assert!(size_of::<T>() <= 8)` check in [`allowlisted_types_are_at_most_eight_bytes`].
const ALLOWED_SCALAR_AND_SMALL_STRUCT_RETURNS: &[&str] = &[
    "()",
    // Rust primitives (<= 8 bytes).
    "bool",
    "u8",
    "u16",
    "u32",
    "u64",
    "usize",
    "i8",
    "i16",
    "i32",
    "i64",
    "isize",
    "f32",
    "f64",
    // Standard C / nyxia-d3d12 FFI scalars (<= 8 bytes).
    "HRESULT",
    "c_int",
    "c_uint",
    "c_void",
    // Verified <= 8-byte nyxia-d3d12 scalar aliases and #[repr(C)] handles.
    "D3D12_COMMAND_LIST_TYPE",
    "D3D12_GPU_VIRTUAL_ADDRESS",
    "D3D12_CPU_DESCRIPTOR_HANDLE",
    "D3D12_GPU_DESCRIPTOR_HANDLE",
    "LUID",
];

#[derive(Debug, Clone, PartialEq, Eq)]
struct VtableSlot {
    file: String,
    container: String,
    field: String,
    return_type: String,
    via_alias: Option<String>,
}

#[derive(Debug, Default)]
struct ScanReport {
    containers_found: usize,
    slots: Vec<VtableSlot>,
    violations: Vec<VtableSlot>,
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn ends_with_keyword(out: &str, keyword: &str) -> bool {
    let trimmed = out.trim_end();
    if !trimmed.ends_with(keyword) {
        return false;
    }
    let prefix_len = trimmed.len() - keyword.len();
    prefix_len == 0 || !is_ident_continue(trimmed.as_bytes()[prefix_len - 1])
}

/// Strip `//` line comments, nested `/* ... */` block comments, char literals (without
/// breaking lifetimes), normal string literals, raw string literals, and byte string
/// literals. String literals immediately following the `extern` keyword are preserved
/// so `extern "win64" fn` can be distinguished from other ABIs.
fn strip_comments_and_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;

    while i < n {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied().unwrap_or(0);

        // Line comment: // ...
        if b == b'/' && next == b'/' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        // Nested block comment: /* ... */
        if b == b'/' && next == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < n && depth > 0 {
                let c = bytes[i];
                let nc = bytes.get(i + 1).copied().unwrap_or(0);
                if c == b'/' && nc == b'*' {
                    depth += 1;
                    i += 2;
                } else if c == b'*' && nc == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if c == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            out.push(' ');
            continue;
        }

        // Raw string literal r"..." / r#"..."# and byte raw string br"..." / br#"..."#.
        let at_word_start = out
            .as_bytes()
            .last()
            .is_none_or(|prev| !is_ident_continue(*prev));
        if at_word_start && (b == b'r' || (b == b'b' && next == b'r')) {
            let mut j = if b == b'b' { i + 2 } else { i + 1 };
            let mut hashes = 0usize;
            while j < n && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < n && bytes[j] == b'"' {
                j += 1;
                let mut found = false;
                while j < n {
                    if bytes[j] == b'"' {
                        let mut matched = 0usize;
                        while matched < hashes && bytes.get(j + 1 + matched) == Some(&b'#') {
                            matched += 1;
                        }
                        if matched == hashes {
                            j += 1 + hashes;
                            found = true;
                            break;
                        }
                    }
                    if bytes[j] == b'\n' {
                        out.push('\n');
                    }
                    j += 1;
                }
                out.push_str("\"\"");
                i = if found { j } else { n };
                continue;
            }
        }

        // Byte string literal b"..."
        if at_word_start && b == b'b' && next == b'"' {
            i += 2;
            while i < n && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < n {
                    if bytes[i + 1] == b'\n' {
                        out.push('\n');
                    }
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            if i < n {
                i += 1;
            }
            out.push_str("\"\"");
            continue;
        }

        // Normal string literal "..." (keep content only if directly after `extern`).
        if b == b'"' {
            let keep_abi = ends_with_keyword(&out, "extern");
            let start = i + 1;
            i = start;
            let mut had_escape = false;
            while i < n && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < n {
                    had_escape = true;
                    if bytes[i + 1] == b'\n' {
                        out.push('\n');
                    }
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            let end = i;
            if i < n {
                i += 1;
            }
            if keep_abi && !had_escape {
                out.push('"');
                out.push_str(&src[start..end]);
                out.push('"');
            } else {
                out.push_str("\"\"");
            }
            continue;
        }

        // Char / byte literal '...' (do not eat lifetimes such as `'a` or `'static`).
        if b == b'\''
            && let Some(consumed) = match_char_literal(&src[i..])
        {
            out.push(' ');
            i += consumed;
            continue;
        }

        let ch = src[i..].chars().next().expect("valid UTF-8 index");
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// If `s` starts with a Rust char literal, return its byte length; otherwise `None`.
fn match_char_literal(s: &str) -> Option<usize> {
    let mut chars = s.char_indices();
    let (_, first) = chars.next()?;
    if first != '\'' {
        return None;
    }
    let (esc_idx, c) = chars.next()?;
    if c == '\\' {
        let (_, esc) = chars.next()?;
        if esc == 'u' {
            let (_, open) = chars.next()?;
            if open != '{' {
                return None;
            }
            loop {
                let (_, h) = chars.next()?;
                if h == '}' {
                    break;
                }
                if !h.is_ascii_hexdigit() && h != '_' {
                    return None;
                }
            }
        } else if esc == 'x' {
            let (_, h1) = chars.next()?;
            let (_, h2) = chars.next()?;
            if !h1.is_ascii_hexdigit() || !h2.is_ascii_hexdigit() {
                return None;
            }
        } else {
            let _ = esc_idx;
        }
        let (end_idx, close) = chars.next()?;
        if close == '\'' {
            Some(end_idx + 1)
        } else {
            None
        }
    } else if c != '\'' && c != '\n' && c != '\r' {
        let (end_idx, close) = chars.next()?;
        if close == '\'' {
            Some(end_idx + 1)
        } else {
            None
        }
    } else {
        None
    }
}

fn skip_ws(s: &str, mut pos: usize) -> usize {
    let bytes = s.as_bytes();
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    pos
}

fn read_ident(s: &str, pos: usize) -> Option<(&str, usize)> {
    let bytes = s.as_bytes();
    if pos >= bytes.len() || !is_ident_start(bytes[pos]) {
        return None;
    }
    let mut end = pos + 1;
    while end < bytes.len() && is_ident_continue(bytes[end]) {
        end += 1;
    }
    Some((&s[pos..end], end))
}

/// Find the byte index immediately after the matching closing delimiter for `s[open_idx]`.
fn find_matching_delim(s: &str, open_idx: usize, open: u8, close: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.get(open_idx).copied() != Some(open) {
        return None;
    }
    let mut depth = 0usize;
    let mut i = open_idx;
    while i < bytes.len() {
        let b = bytes[i];
        if b == open {
            depth += 1;
        } else if b == close {
            depth -= 1;
            if depth == 0 {
                return Some(i + 1);
            }
        }
        i += 1;
    }
    None
}

/// Normalize whitespace and trivial formatting in an extracted Rust type string.
fn normalize_type(raw: &str) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut s = collapsed
        .replace("* const ", "*const ")
        .replace("* mut ", "*mut ")
        .replace(" :: ", "::")
        .replace(":: ", "::")
        .replace(" ::", "::")
        .replace("( ", "(")
        .replace(" )", ")")
        .replace(" ,", ",");
    if s == "( )" {
        s = "()".to_owned();
    }
    s.trim().to_owned()
}

/// Starting at the end of a `extern "win64" fn(...)` parameter list's closing `)`,
/// extract the return type (defaulting to `"()"` if no `->` precedes a delimiter).
fn extract_return_type_after_params(s: &str, after_paren: usize) -> String {
    let rest_idx = skip_ws(s, after_paren);
    if !s[rest_idx..].starts_with("->") {
        return "()".to_owned();
    }
    let start = skip_ws(s, rest_idx + 2);
    let bytes = s.as_bytes();
    let mut i = start;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    let mut angle = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let prev = if i > 0 { bytes[i - 1] } else { 0 };
        match b {
            b'(' => paren += 1,
            b')' => {
                if paren == 0 {
                    break;
                }
                paren -= 1;
            }
            b'[' => bracket += 1,
            b']' => {
                if bracket == 0 {
                    break;
                }
                bracket -= 1;
            }
            b'{' => brace += 1,
            b'}' => {
                if brace == 0 {
                    break;
                }
                brace -= 1;
            }
            b'<' => angle += 1,
            b'>' if prev != b'-' => {
                if angle == 0 {
                    break;
                }
                angle -= 1;
            }
            b',' | b';' if paren == 0 && bracket == 0 && brace == 0 && angle == 0 => break,
            _ => {}
        }
        i += 1;
    }
    let raw = s[start..i].trim();
    if raw.is_empty() {
        "()".to_owned()
    } else {
        normalize_type(raw)
    }
}

/// If `s[pos..]` contains an `extern "win64" fn(...)` signature, return its return type.
fn find_win64_fn_return_type(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if is_ident_start(bytes[i]) {
            let (word, after_word) = read_ident(s, i)?;
            if word == "extern" {
                let abi_pos = skip_ws(s, after_word);
                if s[abi_pos..].starts_with("\"win64\"") {
                    let fn_pos = skip_ws(s, abi_pos + "\"win64\"".len());
                    if let Some((kw, after_fn)) = read_ident(s, fn_pos)
                        && kw == "fn"
                    {
                        let paren_pos = skip_ws(s, after_fn);
                        if bytes.get(paren_pos) == Some(&b'(')
                            && let Some(after_paren) = find_matching_delim(s, paren_pos, b'(', b')')
                        {
                            return Some(extract_return_type_after_params(s, after_paren));
                        }
                    }
                }
            }
            i = after_word;
        } else {
            i += 1;
        }
    }
    None
}

/// Collect same-file `type <Name> = [unsafe] extern "win64" fn(...) [-> Ret];` aliases.
fn collect_win64_fn_aliases(clean: &str) -> HashMap<String, String> {
    let mut aliases = HashMap::new();
    let bytes = clean.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if !is_ident_start(bytes[i]) {
            i += 1;
            continue;
        }
        let Some((kw, after_kw)) = read_ident(clean, i) else {
            i += 1;
            continue;
        };
        if kw != "type" {
            i = after_kw;
            continue;
        }
        let name_pos = skip_ws(clean, after_kw);
        let Some((alias_name, after_name)) = read_ident(clean, name_pos) else {
            i = after_kw;
            continue;
        };
        let eq_pos = skip_ws(clean, after_name);
        if bytes.get(eq_pos) != Some(&b'=') {
            i = after_name;
            continue;
        }
        let rhs_start = skip_ws(clean, eq_pos + 1);
        let mut rhs_end = rhs_start;
        let mut paren = 0usize;
        let mut bracket = 0usize;
        let mut brace = 0usize;
        let mut angle = 0usize;
        while rhs_end < bytes.len() {
            let b = bytes[rhs_end];
            let prev = if rhs_end > 0 { bytes[rhs_end - 1] } else { 0 };
            match b {
                b'(' => paren += 1,
                b')' => paren = paren.saturating_sub(1),
                b'[' => bracket += 1,
                b']' => bracket = bracket.saturating_sub(1),
                b'{' => brace += 1,
                b'}' => brace = brace.saturating_sub(1),
                b'<' => angle += 1,
                b'>' if prev != b'-' => angle = angle.saturating_sub(1),
                b';' if paren == 0 && bracket == 0 && brace == 0 && angle == 0 => break,
                _ => {}
            }
            rhs_end += 1;
        }
        let rhs = &clean[rhs_start..rhs_end];
        if let Some(ret_ty) = find_win64_fn_return_type(rhs) {
            aliases.insert(alias_name.to_owned(), ret_ty);
        }
        i = rhs_end.saturating_add(1);
    }

    aliases
}

/// Split a struct or union body into top-level comma-separated fields.
fn split_top_level_fields(body: &str) -> Vec<&str> {
    let bytes = body.as_bytes();
    let mut fields = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    let mut angle = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        let prev = if i > 0 { bytes[i - 1] } else { 0 };
        match b {
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b'{' => brace += 1,
            b'}' => brace = brace.saturating_sub(1),
            b'<' => angle += 1,
            b'>' if prev != b'-' => angle = angle.saturating_sub(1),
            b',' if paren == 0 && bracket == 0 && brace == 0 && angle == 0 => {
                let slice = body[start..i].trim();
                if !slice.is_empty() {
                    fields.push(slice);
                }
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }

    let tail = body[start..].trim();
    if !tail.is_empty() {
        fields.push(tail);
    }
    fields
}

/// Skip leading `#[...]` attributes and optional visibility modifier on a field.
fn parse_field_name_and_type(raw_field: &str) -> Option<(&str, &str)> {
    let bytes = raw_field.as_bytes();
    let mut pos = skip_ws(raw_field, 0);

    // Skip any leading attributes: #[...]
    while bytes.get(pos) == Some(&b'#') {
        let bracket = skip_ws(raw_field, pos + 1);
        pos = find_matching_delim(raw_field, bracket, b'[', b']')?;
        pos = skip_ws(raw_field, pos);
    }

    // Skip optional visibility: `pub`, `pub(crate)`, `pub(super)`, `pub(in ...)`.
    if let Some((word, after_word)) = read_ident(raw_field, pos)
        && word == "pub"
    {
        let after_pub = skip_ws(raw_field, after_word);
        if bytes.get(after_pub) == Some(&b'(') {
            pos = find_matching_delim(raw_field, after_pub, b'(', b')')?;
            pos = skip_ws(raw_field, pos);
        } else {
            pos = after_pub;
        }
    }

    let (field_name, after_name) = read_ident(raw_field, pos)?;
    let colon_pos = skip_ws(raw_field, after_name);
    if bytes.get(colon_pos) != Some(&b':') {
        return None;
    }
    let field_ty = raw_field[colon_pos + 1..].trim();
    Some((field_name, field_ty))
}

/// Check whether `ty` is an `Option<Inner>` wrapper and return `Inner`.
fn unwrap_option_type(ty: &str) -> Option<&str> {
    let trimmed = ty.trim();
    let inner = trimmed
        .strip_prefix("Option<")
        .or_else(|| trimmed.strip_prefix("core::option::Option<"))
        .or_else(|| trimmed.strip_prefix("std::option::Option<"))?;
    inner.strip_suffix('>')
}

/// If `ty` is an array type `[Elem; Len]`, return `Elem`.
fn unwrap_array_type(ty: &str) -> Option<&str> {
    let inner = ty.trim().strip_prefix('[')?.strip_suffix(']')?;
    let bytes = inner.as_bytes();
    let mut i = 0usize;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    let mut angle = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let prev = if i > 0 { bytes[i - 1] } else { 0 };
        match b {
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b'{' => brace += 1,
            b'}' => brace = brace.saturating_sub(1),
            b'<' => angle += 1,
            b'>' if prev != b'-' => angle = angle.saturating_sub(1),
            b';' if paren == 0 && bracket == 0 && brace == 0 && angle == 0 => {
                return Some(inner[..i].trim());
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Repeatedly unwrap `Option<...>` and fixed-size array `[Elem; Len]` wrappers.
fn unwrap_field_type(ty: &str) -> &str {
    let mut cur = ty.trim();
    loop {
        if let Some(inner) = unwrap_option_type(cur) {
            cur = inner.trim();
        } else if let Some(elem) = unwrap_array_type(cur) {
            cur = elem.trim();
        } else {
            return cur;
        }
    }
}

/// Return true if `file_label` corresponds to module stem `mod_name` (`<mod>.rs` or `<mod>/mod.rs`).
fn file_matches_module(file_label: &str, mod_name: &str) -> bool {
    let suffix_file = format!("/{mod_name}.rs");
    let suffix_mod = format!("/{mod_name}/mod.rs");
    file_label == format!("{mod_name}.rs")
        || file_label == format!("{mod_name}/mod.rs")
        || file_label.ends_with(&suffix_file)
        || file_label.ends_with(&suffix_mod)
}

/// Resolve an alias candidate (bare name or qualified path like `crate::mod::Alias`)
/// against per-file aliases and the cross-file alias table. If multiple cross-file
/// entries share the same name, prefer any disallowed return type so a benign alias
/// cannot mask a violating definition.
fn resolve_alias(
    candidate: &str,
    local_aliases: &HashMap<String, String>,
    global_aliases: &HashMap<String, Vec<(String, String)>>,
) -> Option<(String, String)> {
    let norm = normalize_type(candidate);
    let segments: Vec<&str> = norm.split("::").filter(|s| !s.is_empty()).collect();
    let leaf = *segments.last()?;
    if !read_ident(leaf, 0).is_some_and(|(id, end)| id == leaf && end == leaf.len()) {
        return None;
    }

    if segments.len() == 1
        && let Some(ret) = local_aliases.get(leaf)
    {
        return Some((ret.clone(), norm));
    }

    let entries = global_aliases.get(leaf)?;
    let chosen = if segments.len() >= 2 {
        let mod_hint = segments[segments.len() - 2];
        let hint_matches: Vec<&(String, String)> = entries
            .iter()
            .filter(|(file, _)| file_matches_module(file, mod_hint))
            .collect();
        let pool: Vec<&(String, String)> = if !hint_matches.is_empty() {
            hint_matches
        } else {
            entries.iter().collect()
        };
        pool.iter()
            .find(|(_, ret)| !is_allowed_return_type(ret))
            .copied()
            .or_else(|| pool.first().copied())?
    } else {
        entries
            .iter()
            .find(|(_, ret)| !is_allowed_return_type(ret))
            .or_else(|| entries.first())?
    };

    Some((chosen.1.clone(), norm))
}

/// Return true if a normalized return type is guaranteed safe for Win64 COM `extern "win64" fn`.
fn is_allowed_return_type(ret_ty: &str) -> bool {
    let norm = normalize_type(ret_ty);
    if let Some(rest) = norm
        .strip_prefix("*const ")
        .or_else(|| norm.strip_prefix("*mut "))
    {
        return !rest.trim().is_empty();
    }
    ALLOWED_SCALAR_AND_SMALL_STRUCT_RETURNS.contains(&norm.as_str())
}

/// Scan one or more `(file_label, raw_src)` pairs in two passes so aliases defined in
/// any scanned file can be resolved across files.
fn scan_sources(sources: &[(&str, &str)], report: &mut ScanReport) {
    let mut preprocessed: Vec<(&str, String, HashMap<String, String>)> =
        Vec::with_capacity(sources.len());
    let mut global_aliases: HashMap<String, Vec<(String, String)>> = HashMap::new();

    for &(file_label, raw_src) in sources {
        let clean = strip_comments_and_strings(raw_src);
        let local_aliases = collect_win64_fn_aliases(&clean);
        for (name, ret) in &local_aliases {
            global_aliases
                .entry(name.clone())
                .or_default()
                .push((file_label.to_owned(), ret.clone()));
        }
        preprocessed.push((file_label, clean, local_aliases));
    }

    for (file_label, clean, local_aliases) in &preprocessed {
        scan_preprocessed_source(file_label, clean, local_aliases, &global_aliases, report);
    }
}

/// Scan a single Rust source file (raw text) and append findings to `report`.
fn scan_source(file_label: &str, raw_src: &str, report: &mut ScanReport) {
    scan_sources(&[(file_label, raw_src)], report);
}

fn scan_preprocessed_source(
    file_label: &str,
    clean: &str,
    local_aliases: &HashMap<String, String>,
    global_aliases: &HashMap<String, Vec<(String, String)>>,
    report: &mut ScanReport,
) {
    let bytes = clean.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        if !is_ident_start(bytes[i]) {
            i += 1;
            continue;
        }
        let Some((kw, after_kw)) = read_ident(clean, i) else {
            i += 1;
            continue;
        };
        if kw != "struct" && kw != "union" {
            i = after_kw;
            continue;
        }

        let name_pos = skip_ws(clean, after_kw);
        let Some((item_name, after_name)) = read_ident(clean, name_pos) else {
            i = after_kw;
            continue;
        };

        let mut body_pos = skip_ws(clean, after_name);
        // Skip optional generic parameters `<...>`.
        if bytes.get(body_pos) == Some(&b'<')
            && let Some(after_gen) = find_matching_delim(clean, body_pos, b'<', b'>')
        {
            body_pos = skip_ws(clean, after_gen);
        }
        if bytes.get(body_pos) != Some(&b'{') {
            i = after_name;
            continue;
        }

        let Some(after_body) = find_matching_delim(clean, body_pos, b'{', b'}') else {
            panic!("unbalanced braces in {file_label} while scanning {kw} {item_name}");
        };

        let is_target = (kw == "struct" && item_name.contains("Vtbl"))
            || (kw == "union" && item_name.contains("Slot"));
        if !is_target {
            i = after_name;
            continue;
        }

        report.containers_found += 1;
        let body = &clean[body_pos + 1..after_body - 1];

        for field_raw in split_top_level_fields(body) {
            let Some((field_name, field_ty)) = parse_field_name_and_type(field_raw) else {
                continue;
            };

            let (ret_ty, via_alias) = if let Some(ret) = find_win64_fn_return_type(field_ty) {
                (ret, None)
            } else {
                let candidate = unwrap_field_type(field_ty);
                if let Some((ret, alias_name)) =
                    resolve_alias(candidate, local_aliases, global_aliases)
                {
                    (ret, Some(alias_name))
                } else {
                    continue;
                }
            };

            let slot = VtableSlot {
                file: file_label.to_owned(),
                container: item_name.to_owned(),
                field: field_name.to_owned(),
                return_type: ret_ty,
                via_alias,
            };

            if !is_allowed_return_type(&slot.return_type) {
                report.violations.push(slot.clone());
            }
            report.slots.push(slot);
        }

        i = after_body;
    }
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read directory {}: {e}", dir.display()));
    let mut paths: Vec<PathBuf> = entries
        .map(|entry| {
            entry
                .unwrap_or_else(|e| panic!("failed to read entry in {}: {e}", dir.display()))
                .path()
        })
        .collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn format_violations(violations: &[VtableSlot]) -> String {
    let mut msg = String::from(
        "Found forbidden non-scalar/by-value return type(s) in Win64 COM vtable/slot signatures!\n\
         Under the Win64 MSVC C++ COM ABI, returning a >8-byte struct by value passes `this` in\n\
         `rcx` and a hidden `sret` output pointer in `rdx`, shifting all remaining parameters right\n\
         by one register and returning the `sret` pointer in `rax`. Use a dual-convention `sret`\n\
         signature (e.g. `fn(*mut c_void, *mut c_void, ...) -> *mut T`) instead of returning `T`\n\
         by value, or prove `size_of::<T>() <= 8` and add it to the verified allowlist.\n\n",
    );
    for v in violations {
        let alias_note = match &v.via_alias {
            Some(alias) => format!(" (via type alias `{alias}`)"),
            None => String::new(),
        };
        msg.push_str(&format!(
            "  - {}: `{}::{}` returns `{}`{alias_note}\n",
            v.file, v.container, v.field, v.return_type
        ));
    }
    msg
}

#[test]
fn allowlisted_types_are_at_most_eight_bytes() {
    assert!(size_of::<bool>() <= 8);
    assert!(size_of::<u8>() <= 8);
    assert!(size_of::<u16>() <= 8);
    assert!(size_of::<u32>() <= 8);
    assert!(size_of::<u64>() <= 8);
    assert!(size_of::<usize>() <= 8);
    assert!(size_of::<i8>() <= 8);
    assert!(size_of::<i16>() <= 8);
    assert!(size_of::<i32>() <= 8);
    assert!(size_of::<i64>() <= 8);
    assert!(size_of::<isize>() <= 8);
    assert!(size_of::<f32>() <= 8);
    assert!(size_of::<f64>() <= 8);
    assert!(size_of::<c_int>() <= 8);
    assert!(size_of::<c_uint>() <= 8);
    assert!(size_of::<c_void>() <= 8);
    assert!(
        size_of::<HRESULT>() <= 8,
        "HRESULT must be <= 8 bytes, got {}",
        size_of::<HRESULT>()
    );
    assert!(
        size_of::<D3D12_COMMAND_LIST_TYPE>() <= 8,
        "D3D12_COMMAND_LIST_TYPE must be <= 8 bytes, got {}",
        size_of::<D3D12_COMMAND_LIST_TYPE>()
    );
    assert!(
        size_of::<D3D12_GPU_VIRTUAL_ADDRESS>() <= 8,
        "D3D12_GPU_VIRTUAL_ADDRESS must be <= 8 bytes, got {}",
        size_of::<D3D12_GPU_VIRTUAL_ADDRESS>()
    );
    assert!(
        size_of::<D3D12_CPU_DESCRIPTOR_HANDLE>() <= 8,
        "D3D12_CPU_DESCRIPTOR_HANDLE must be <= 8 bytes, got {}",
        size_of::<D3D12_CPU_DESCRIPTOR_HANDLE>()
    );
    assert!(
        size_of::<D3D12_GPU_DESCRIPTOR_HANDLE>() <= 8,
        "D3D12_GPU_DESCRIPTOR_HANDLE must be <= 8 bytes, got {}",
        size_of::<D3D12_GPU_DESCRIPTOR_HANDLE>()
    );
    assert!(
        size_of::<LUID>() <= 8,
        "LUID must be <= 8 bytes, got {}",
        size_of::<LUID>()
    );
}

#[test]
fn com_vtables_have_no_large_by_value_returns() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let crates_root = manifest_dir
        .parent()
        .expect("nyxia-d3d12 manifest dir must have crates/ parent");

    let scan_dirs = [
        crates_root.join("nyxia-d3d12").join("src"),
        crates_root.join("nyxia-hle").join("src"),
    ];

    let mut report = ScanReport::default();
    let mut files = Vec::new();
    for dir in &scan_dirs {
        assert!(dir.is_dir(), "expected source directory {}", dir.display());
        collect_rs_files(dir, &mut files);
    }
    assert!(!files.is_empty(), "expected Rust source files to scan");

    let mut loaded_files: Vec<(String, String)> = Vec::with_capacity(files.len());
    for path in &files {
        let rel = path
            .strip_prefix(crates_root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        let src = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        loaded_files.push((rel, src));
    }
    let sources: Vec<(&str, &str)> = loaded_files
        .iter()
        .map(|(rel, src)| (rel.as_str(), src.as_str()))
        .collect();
    scan_sources(&sources, &mut report);

    assert!(
        report.containers_found >= MIN_EXPECTED_CONTAINERS,
        "expected >= {MIN_EXPECTED_CONTAINERS} Vtbl structs/Slot unions, found {} — scanner may be broken",
        report.containers_found
    );
    assert!(
        report.slots.len() >= MIN_EXPECTED_SLOTS,
        "expected >= {MIN_EXPECTED_SLOTS} `extern \"win64\" fn` slots, found {} — scanner may be broken",
        report.slots.len()
    );
    assert!(
        report.violations.is_empty(),
        "{}",
        format_violations(&report.violations)
    );
}

#[test]
fn self_test_rejects_large_by_value_struct_return() {
    let mut report = ScanReport::default();
    let src = r#"
#[repr(C)]
pub struct BadVtbl {
    pub get_desc: unsafe extern "win64" fn(*mut c_void) -> D3D12_RESOURCE_DESC,
}
"#;
    scan_source("synthetic/bad.rs", src, &mut report);
    assert_eq!(report.containers_found, 1);
    assert_eq!(report.slots.len(), 1);
    assert_eq!(report.violations.len(), 1);
    let v = &report.violations[0];
    assert_eq!(v.file, "synthetic/bad.rs");
    assert_eq!(v.container, "BadVtbl");
    assert_eq!(v.field, "get_desc");
    assert_eq!(v.return_type, "D3D12_RESOURCE_DESC");
    let diag = format_violations(&report.violations);
    assert!(diag.contains("synthetic/bad.rs"));
    assert!(diag.contains("BadVtbl"));
    assert!(diag.contains("get_desc"));
    assert!(diag.contains("D3D12_RESOURCE_DESC"));
    assert!(diag.contains("rcx") && diag.contains("rdx") && diag.contains("sret"));
}

#[test]
fn self_test_accepts_dual_convention_sret_pointer_return() {
    let mut report = ScanReport::default();
    let src = r#"
#[repr(C)]
pub struct GoodSretVtbl {
    pub get_desc: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> *mut D3D12_RESOURCE_DESC,
}
"#;
    scan_source("synthetic/good_sret.rs", src, &mut report);
    assert_eq!(report.containers_found, 1);
    assert_eq!(report.slots.len(), 1);
    assert!(report.violations.is_empty(), "{:?}", report.violations);
    assert_eq!(report.slots[0].return_type, "*mut D3D12_RESOURCE_DESC");
}

#[test]
fn self_test_accepts_small_handle_struct_return() {
    let mut report = ScanReport::default();
    let src = r#"
#[repr(C)]
pub struct GoodHandleVtbl {
    pub get_handle: unsafe extern "win64" fn(*mut c_void) -> D3D12_CPU_DESCRIPTOR_HANDLE,
}
"#;
    scan_source("synthetic/good_handle.rs", src, &mut report);
    assert_eq!(report.containers_found, 1);
    assert_eq!(report.slots.len(), 1);
    assert!(report.violations.is_empty(), "{:?}", report.violations);
    assert_eq!(report.slots[0].return_type, "D3D12_CPU_DESCRIPTOR_HANDLE");
}

#[test]
fn self_test_handles_multiline_nested_parens_and_unit_returns() {
    let mut report = ScanReport::default();
    let src = r#"
#[repr(C)]
pub struct ComplexVtbl {
    pub with_callback_explicit_unit: unsafe extern "win64" fn(
        *mut c_void,
        Option<unsafe extern "win64" fn(u32, (*const u8, usize)) -> HRESULT>,
    ) -> (),
    pub with_callback_implicit_unit: unsafe extern "win64" fn(
        *mut c_void,
        Option<extern "win64" fn(*mut c_void) -> u32>,
    ),
    pub multiline_bad: unsafe extern "win64" fn(
        *mut c_void,
        Option<unsafe extern "win64" fn(u32) -> u32>,
    ) -> D3D12_HEAP_DESC,
}
"#;
    scan_source("synthetic/complex.rs", src, &mut report);
    assert_eq!(report.containers_found, 1);
    assert_eq!(report.slots.len(), 3);
    assert_eq!(report.slots[0].return_type, "()");
    assert_eq!(report.slots[1].return_type, "()");
    assert_eq!(report.slots[2].return_type, "D3D12_HEAP_DESC");
    assert_eq!(report.violations.len(), 1);
    assert_eq!(report.violations[0].field, "multiline_bad");
}

#[test]
fn self_test_ignores_comments_and_strings() {
    let mut report = ScanReport::default();
    let src = r##"
/// Doc comment mentioning:
/// struct FakeDocVtbl { pub boom: unsafe extern "win64" fn(*mut c_void) -> BIG_STRUCT, }
/* Outer block comment
   /* Nested block comment
      struct FakeBlockVtbl { pub boom: unsafe extern "win64" fn(*mut c_void) -> BIG_STRUCT, }
   */
   still inside outer comment
*/
fn decoy() {
    let _s1 = "struct FakeStrVtbl { pub boom: unsafe extern \"win64\" fn(*mut c_void) -> BIG_STRUCT, }";
    let _s2 = r#"struct FakeRawVtbl { pub boom: unsafe extern "win64" fn(*mut c_void) -> BIG_STRUCT, }"#;
    let _brace = '{';
    let _close = '}';
}

#[repr(C)]
pub struct RealVtbl<'a> {
    /// Comment between field name and signature must not break parsing.
    pub ok: /* inline comment */ unsafe extern "win64" fn(*mut c_void) -> HRESULT,
    pub _marker: core::marker::PhantomData<&'a ()>,
}
"##;
    scan_source("synthetic/comments.rs", src, &mut report);
    assert_eq!(report.containers_found, 1);
    assert_eq!(report.slots.len(), 1);
    assert_eq!(report.slots[0].container, "RealVtbl");
    assert_eq!(report.slots[0].field, "ok");
    assert_eq!(report.slots[0].return_type, "HRESULT");
    assert!(report.violations.is_empty(), "{:?}", report.violations);
}

#[test]
fn self_test_checks_slot_unions_and_type_aliases_and_option_wrappers() {
    let mut report = ScanReport::default();
    let src = r#"
pub type BadSlotFn = unsafe extern "win64" fn(*mut c_void) -> D3D12_RESOURCE_DESC;
pub type GoodSlotFn = unsafe extern "win64" fn(*mut c_void, *mut c_void) -> *mut D3D12_RESOURCE_DESC;

#[repr(C)]
pub union ExampleSlot {
    pub bad: BadSlotFn,
    pub good: GoodSlotFn,
    pub opt_bad: Option<unsafe extern "win64" fn(*mut c_void) -> D3D12_HEAP_DESC>,
}
"#;
    scan_source("synthetic/union_alias.rs", src, &mut report);
    assert_eq!(report.containers_found, 1);
    assert_eq!(report.slots.len(), 3);
    assert_eq!(report.violations.len(), 2);
    assert_eq!(report.violations[0].container, "ExampleSlot");
    assert_eq!(report.violations[0].field, "bad");
    assert_eq!(report.violations[0].via_alias.as_deref(), Some("BadSlotFn"));
    assert_eq!(report.violations[1].field, "opt_bad");
    assert_eq!(report.violations[1].return_type, "D3D12_HEAP_DESC");
}

#[test]
fn self_test_checks_array_and_qualified_and_cross_file_aliases() {
    let mut report = ScanReport::default();
    let defs_src = r#"
pub type BadArrayFn = unsafe extern "win64" fn(*mut c_void) -> D3D12_RESOURCE_DESC;
pub type GoodArrayFn = unsafe extern "win64" fn(*mut c_void) -> HRESULT;
pub type BadQualifiedFn = unsafe extern "win64" fn(*mut c_void) -> D3D12_HEAP_DESC;
pub type SameNameFn = unsafe extern "win64" fn(*mut c_void) -> D3D12_RESOURCE_DESC;
"#;
    let use_src = r#"
pub type SameNameFn = unsafe extern "win64" fn(*mut c_void) -> HRESULT;

#[repr(C)]
pub struct CrossFileVtbl {
    pub bad_array: [BadArrayFn; 4],
    pub good_array: [GoodArrayFn; 4],
    pub opt_bad_array: Option<[BadArrayFn; 2]>,
    pub bad_qualified: crate::defs::BadQualifiedFn,
    pub masked_qualified: crate::defs::SameNameFn,
    pub local_good: SameNameFn,
}
"#;
    scan_sources(
        &[
            ("synthetic/defs.rs", defs_src),
            ("synthetic/use_file.rs", use_src),
        ],
        &mut report,
    );
    assert_eq!(report.containers_found, 1);
    assert_eq!(report.slots.len(), 6);
    let bad_fields: Vec<&str> = report.violations.iter().map(|v| v.field.as_str()).collect();
    assert_eq!(
        bad_fields,
        vec![
            "bad_array",
            "opt_bad_array",
            "bad_qualified",
            "masked_qualified"
        ]
    );
    assert_eq!(
        report.violations[0].via_alias.as_deref(),
        Some("BadArrayFn")
    );
    assert_eq!(
        report.violations[2].via_alias.as_deref(),
        Some("crate::defs::BadQualifiedFn")
    );
    assert_eq!(
        report.violations[3].via_alias.as_deref(),
        Some("crate::defs::SameNameFn")
    );
    // Ensure removed unverified Win32 spellings are not accepted without a size_of assert.
    for removed in [
        "NTSTATUS", "BOOL", "DWORD", "UINT", "ULONG", "LONG", "HANDLE", "SIZE_T",
    ] {
        assert!(
            !is_allowed_return_type(removed),
            "unverified alias {removed} must not be allowlisted without a size_of check"
        );
    }
}
