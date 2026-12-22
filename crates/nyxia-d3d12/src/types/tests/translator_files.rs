use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Strip `//` line comments, nested `/* ... */` block comments, and string/char
/// literals while preserving identifiers and punctuation so import scanning ignores
/// doc comments and string contents.
fn strip_comments_and_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        // Line comment.
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Nested block comment.
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            out.push(' ');
            continue;
        }
        // Raw string literal: r"..." / r#"..."#, br"..." / br#"..."#, cr"..." / cr#"..."#.
        let at_word_start = out
            .as_bytes()
            .last()
            .is_none_or(|prev| !is_ident_char(*prev));
        let next = bytes.get(i + 1).copied().unwrap_or(0);
        if at_word_start && (b == b'r' || ((b == b'b' || b == b'c') && next == b'r')) {
            let mut j = if b == b'r' { i + 1 } else { i + 2 };
            let mut hashes = 0usize;
            while j < bytes.len() && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                i = j + 1;
                while i < bytes.len() {
                    if bytes[i] == b'"'
                        && i + hashes < bytes.len()
                        && bytes[i + 1..i + 1 + hashes].iter().all(|&c| c == b'#')
                    {
                        i += 1 + hashes;
                        break;
                    }
                    i += 1;
                }
                out.push(' ');
                continue;
            }
        }
        // Normal string literal.
        if b == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push(' ');
            continue;
        }
        // Char literal (avoid confusing Rust lifetimes like `'a`).
        if b == b'\'' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'\\' {
                let mut j = i + 2;
                while j < bytes.len() && bytes[j] != b'\'' && bytes[j] != b'\n' {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'\'' {
                    i = j + 1;
                    out.push(' ');
                    continue;
                }
            } else if i + 2 < bytes.len() && bytes[i + 2] == b'\'' {
                i += 3;
                out.push(' ');
                continue;
            }
        }
        // Preserve non-ASCII UTF-8 bytes verbatim.
        let ch = src[i..].chars().next().expect("valid utf-8");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn parse_translator_files(build_rs: &str) -> Vec<String> {
    let start_marker = "const TRANSLATOR_FILES: &[&str] = &[";
    let start = build_rs
        .find(start_marker)
        .expect("TRANSLATOR_FILES declaration not found in build.rs")
        + start_marker.len();
    let rest = &build_rs[start..];
    let end = rest
        .find("];")
        .expect("TRANSLATOR_FILES terminator not found in build.rs");
    let body = &rest[..end];

    let mut entries = Vec::new();
    let mut rest = body;
    while let Some(open) = rest.find('"') {
        let after_open = &rest[open + 1..];
        let close = after_open
            .find('"')
            .expect("unterminated string literal in TRANSLATOR_FILES");
        entries.push(after_open[..close].to_string());
        rest = &after_open[close + 1..];
    }
    entries
}

/// Parse `pub use <submod>::...;` and `pub(crate) use <submod>::...;` re-exports in
/// `src/types/mod.rs` into a map of exported symbol name -> `src/types/<submod>.rs`.
fn parse_types_reexports(mod_rs: &str) -> BTreeMap<String, String> {
    let code = strip_comments_and_strings(mod_rs);
    let mut map = BTreeMap::new();
    for stmt in code.split(';') {
        let trimmed = stmt.trim();
        let after_use = if let Some(s) = trimmed.strip_prefix("pub(crate) use ") {
            s
        } else if let Some(s) = trimmed.strip_prefix("pub use ") {
            s
        } else {
            continue;
        };
        let Some((submod, tail)) = after_use.split_once("::") else {
            continue;
        };
        let submod = submod.trim();
        if submod.is_empty() || !submod.bytes().all(is_ident_char) {
            continue;
        }
        let target = format!("src/types/{submod}.rs");
        for sym in parse_import_tail(tail.trim(), "types/mod.rs") {
            map.insert(sym, target.clone());
        }
    }
    map
}

/// Parse the right-hand side of a `prefix::...` path (either `Foo`, `Foo as Bar`,
/// or a braced tree `{Foo, Bar as Baz, sub::Qux}`).
fn parse_import_tail(tail: &str, context: &str) -> Vec<String> {
    let tail = tail.trim();
    if let Some(inner) = tail.strip_prefix('{') {
        let mut depth = 1usize;
        let mut end = None;
        for (idx, ch) in inner.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        let end = end.unwrap_or_else(|| panic!("unbalanced braces in import in {context}: {tail}"));
        let inside = &inner[..end];
        let mut symbols = Vec::new();
        for part in split_top_level_commas(inside) {
            let part = part.trim();
            if part.is_empty() || part == "self" {
                continue;
            }
            if part == "*" {
                panic!("wildcard import in {context} cannot be statically audited: {tail}");
            }
            // For `sub::item` inside a brace, take the leading segment (`sub`).
            let first = part.split("::").next().unwrap().trim();
            let ident = if let Some((orig, _alias)) = first.split_once(" as ") {
                orig.trim()
            } else {
                first
            };
            if ident.is_empty() || ident == "self" {
                continue;
            }
            assert!(
                ident.bytes().all(is_ident_char),
                "unexpected import token `{part}` in {context}"
            );
            symbols.push(ident.to_string());
        }
        symbols
    } else if let Some(first) = tail.split("::").next() {
        let first = first.trim();
        let ident: String = first
            .bytes()
            .take_while(|&b| is_ident_char(b))
            .map(char::from)
            .collect();
        if first.starts_with('*') {
            panic!("wildcard import in {context} cannot be statically audited: {tail}");
        }
        if ident.is_empty() || ident == "self" {
            Vec::new()
        } else {
            vec![ident]
        }
    } else {
        Vec::new()
    }
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(&s[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    parts.push(&s[start..]);
    parts
}

/// Extract the leading symbols referenced after every occurrence of `prefix`
/// (e.g. `"crate::types::"` or `"super::"`) in comment/string-stripped Rust code.
fn extract_path_symbols(code: &str, prefix: &str, context: &str) -> Vec<String> {
    let mut symbols = Vec::new();
    let bytes = code.as_bytes();
    let mut search_from = 0;
    while let Some(rel) = code[search_from..].find(prefix) {
        let pos = search_from + rel;
        let preceded_by_ident = pos > 0 && is_ident_char(bytes[pos - 1]);
        search_from = pos + prefix.len();
        if preceded_by_ident {
            continue;
        }
        let tail = &code[search_from..];
        let trimmed = tail.trim_start();
        if trimmed.starts_with('{') {
            symbols.extend(parse_import_tail(trimmed, context));
        } else if trimmed.starts_with('*') {
            panic!("wildcard import `{prefix}*` in {context} cannot be statically audited");
        } else {
            let ident: String = trimmed
                .bytes()
                .take_while(|&b| is_ident_char(b))
                .map(char::from)
                .collect();
            if !ident.is_empty() && ident != "self" {
                symbols.push(ident);
            }
        }
    }
    symbols
}

/// Extract symbols referenced from the crate's `types` module via `crate::types::...`
/// or `super(::super)*::types::...`.
fn extract_types_module_symbols(code: &str, context: &str) -> Vec<String> {
    let mut symbols = extract_path_symbols(code, "crate::types::", context);
    let bytes = code.as_bytes();
    let mut search_from = 0;
    while let Some(rel) = code[search_from..].find("super::") {
        let pos = search_from + rel;
        let preceded_by_ident = pos > 0 && is_ident_char(bytes[pos - 1]);
        search_from = pos + "super::".len();
        if preceded_by_ident {
            continue;
        }
        let mut cursor = search_from;
        while code[cursor..].starts_with("super::") {
            cursor += "super::".len();
        }
        if !code[cursor..].starts_with("types::") {
            continue;
        }
        cursor += "types::".len();
        search_from = cursor;
        let trimmed = code[cursor..].trim_start();
        if trimmed.starts_with('{') {
            symbols.extend(parse_import_tail(trimmed, context));
        } else if trimmed.starts_with('*') {
            panic!(
                "wildcard import `super::...::types::*` in {context} cannot be statically audited"
            );
        } else {
            let ident: String = trimmed
                .bytes()
                .take_while(|&b| is_ident_char(b))
                .map(char::from)
                .collect();
            if !ident.is_empty() && ident != "self" {
                symbols.push(ident);
            }
        }
    }
    symbols
}

fn collect_rs_files(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path.to_path_buf());
        }
        return;
    }
    if path.is_dir() {
        for entry in fs::read_dir(path).expect("read_dir") {
            let entry = entry.expect("dir entry");
            collect_rs_files(&entry.path(), out);
        }
    }
}

fn resolve_type_symbol(
    sym: &str,
    reexports: &BTreeMap<String, String>,
    manifest: &Path,
    context: &str,
) -> String {
    if let Some(file) = reexports.get(sym) {
        return file.clone();
    }
    let direct_submod = format!("src/types/{sym}.rs");
    if manifest.join(&direct_submod).is_file() {
        return direct_submod;
    }
    panic!("unresolved types symbol `{sym}` referenced in {context}");
}

#[test]
fn translator_files_covers_exact_types_closure() {
    let manifest = manifest_dir();
    let build_rs = fs::read_to_string(manifest.join("build.rs")).expect("read build.rs");
    let entries = parse_translator_files(&build_rs);
    let entry_set: BTreeSet<String> = entries.iter().cloned().collect();

    assert!(
        !entry_set.contains("src/types"),
        "build.rs must not hash the entire src/types directory"
    );
    for excluded in [
        "src/types/resource.rs",
        "src/types/pipeline.rs",
        "src/types/mod.rs",
    ] {
        assert!(
            !entry_set.contains(excluded),
            "non-shader file {excluded} must not be in TRANSLATOR_FILES"
        );
    }

    let mod_rs = fs::read_to_string(manifest.join("src/types/mod.rs")).expect("read types/mod.rs");
    let reexports = parse_types_reexports(&mod_rs);
    assert!(
        !reexports.is_empty(),
        "failed to parse re-exports from src/types/mod.rs"
    );

    // Seed closure from all non-types translator sources listed in build.rs.
    let mut closure = BTreeSet::new();
    let mut queue = VecDeque::new();
    for rel in &entries {
        if !rel.starts_with("src/") || rel.starts_with("src/types/") {
            continue;
        }
        let mut files = Vec::new();
        collect_rs_files(&manifest.join(rel), &mut files);
        for file in files {
            let src = fs::read_to_string(&file).expect("read translator source");
            let code = strip_comments_and_strings(&src);
            let ctx = file.display().to_string();
            for sym in extract_types_module_symbols(&code, &ctx) {
                let target = resolve_type_symbol(&sym, &reexports, &manifest, &ctx);
                if closure.insert(target.clone()) {
                    queue.push_back(target);
                }
            }
        }
    }

    // Transitively follow `super::` and `crate::types::` edges inside resolved type files.
    while let Some(rel) = queue.pop_front() {
        let path = manifest.join(&rel);
        let src = fs::read_to_string(&path).expect("read types submodule");
        let code = strip_comments_and_strings(&src);
        for prefix in ["super::", "crate::types::"] {
            for sym in extract_path_symbols(&code, prefix, &rel) {
                let target = resolve_type_symbol(&sym, &reexports, &manifest, &rel);
                if closure.insert(target.clone()) {
                    queue.push_back(target);
                }
            }
        }
    }

    assert!(
        closure.contains("src/types/root_sig.rs") && closure.contains("src/types/sampler.rs"),
        "expected translator types closure to include root_sig.rs and sampler.rs, got {closure:?}"
    );

    let types_entries: BTreeSet<String> = entries
        .iter()
        .filter(|rel| rel.starts_with("src/types/"))
        .cloned()
        .collect();
    assert_eq!(
        types_entries, closure,
        "TRANSLATOR_FILES src/types/ entries must match the transitive closure of types files used by translator modules"
    );
}

#[test]
fn scanner_handles_super_types_and_raw_byte_strings() {
    let sample = r##"
        // crate::types::D3D12_RESOURCE_DESC
        /* /* nested */ crate::types::D3D12_RESOURCE_DESC */
        const RAW_BYTES: &[u8] = br"\";
        const RAW_C: &core::ffi::CStr = cr#"\"#;
        const IN_STR: &str = "crate::types::D3D12_RESOURCE_DESC";
        use super::types::D3D12_RASTERIZER_DESC;
        use super::super::types::{D3D12_SAMPLER_DESC, D3D12_ROOT_CONSTANTS};
        use crate::types::d3d12_sampler_to_gantry;
    "##;
    let code = strip_comments_and_strings(sample);
    let syms = extract_types_module_symbols(&code, "synthetic");
    assert_eq!(
        syms,
        vec![
            "d3d12_sampler_to_gantry",
            "D3D12_RASTERIZER_DESC",
            "D3D12_SAMPLER_DESC",
            "D3D12_ROOT_CONSTANTS",
        ]
    );
}
