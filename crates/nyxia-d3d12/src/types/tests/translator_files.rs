use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

#[allow(dead_code)]
#[path = "../../../build_fingerprint.rs"]
mod build_fingerprint;
use build_fingerprint::{
    BUCKET_COUNT, BUCKET_DXBC, BUCKET_DXIL, BUCKET_NOBC_FSSM, BUCKET_NYXS, BUCKET_RAW,
    LOCK_FALLBACK_DOMAIN, LOCK_SCOPED_DOMAIN, Sha256, SourceBucket, compute_bucket_fingerprints,
    hash_lockfile_scope, parse_scoped_package,
};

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

fn parse_source_bucket(token: &str) -> SourceBucket {
    match token.trim().trim_end_matches(',').trim() {
        "SourceBucket::SharedCore" => SourceBucket::SharedCore,
        "SourceBucket::RootSigTypes" => SourceBucket::RootSigTypes,
        "SourceBucket::DxbcShared" => SourceBucket::DxbcShared,
        "SourceBucket::DxbcSpvBuilder" => SourceBucket::DxbcSpvBuilder,
        "SourceBucket::DxbcSm45" => SourceBucket::DxbcSm45,
        "SourceBucket::DxilHeader" => SourceBucket::DxilHeader,
        "SourceBucket::Dxil" => SourceBucket::Dxil,
        "SourceBucket::NobcFssm" => SourceBucket::NobcFssm,
        other => panic!("unknown SourceBucket variant in build.rs: {other}"),
    }
}

fn parse_translator_files_with_buckets(build_rs: &str) -> Vec<(String, SourceBucket)> {
    let start_marker = "const TRANSLATOR_FILES: &[(&str, SourceBucket)] = &[";
    let start = build_rs
        .find(start_marker)
        .expect("TRANSLATOR_FILES declaration not found in build.rs")
        + start_marker.len();
    let rest = &build_rs[start..];
    let end = rest
        .find("];")
        .expect("TRANSLATOR_FILES terminator not found in build.rs");
    let body: String = rest[..end]
        .lines()
        .map(|line| line.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");

    let mut entries = Vec::new();
    let mut rest = body.as_str();
    while let Some(open) = rest.find('(') {
        let after_open = &rest[open + 1..];
        let close = after_open
            .find(')')
            .expect("unterminated tuple literal in TRANSLATOR_FILES");
        let tuple = &after_open[..close];
        let q1 = tuple.find('"').expect("missing path literal");
        let after_q1 = &tuple[q1 + 1..];
        let q2 = after_q1.find('"').expect("unterminated path literal");
        let path = after_q1[..q2].to_string();
        let after_comma = after_q1[q2 + 1..]
            .split_once(',')
            .expect("missing bucket separator")
            .1;
        let bucket = parse_source_bucket(after_comma);
        entries.push((path, bucket));
        rest = &after_open[close + 1..];
    }
    entries
}

fn parse_translator_files(build_rs: &str) -> Vec<String> {
    parse_translator_files_with_buckets(build_rs)
        .into_iter()
        .map(|(path, _)| path)
        .collect()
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
        !entries.iter().any(|e| e.ends_with("Cargo.lock")),
        "Cargo.lock must not be a whole-file TRANSLATOR_FILES entry; only the gfx10-spv stanza is hashed"
    );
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
fn translator_files_bucket_partition_and_soundness_audit() {
    let manifest = manifest_dir();
    let build_rs = fs::read_to_string(manifest.join("build.rs")).expect("read build.rs");
    let pairs = parse_translator_files_with_buckets(&build_rs);
    assert!(!pairs.is_empty(), "TRANSLATOR_FILES must not be empty");

    // Every entry belongs to exactly one bucket (no duplicate paths).
    let mut path_to_bucket = BTreeMap::new();
    for (path, bucket) in &pairs {
        let prev = path_to_bucket.insert(path.clone(), *bucket);
        assert!(
            prev.is_none(),
            "translator path {path} listed more than once across buckets"
        );
    }

    // Non-translator cache plumbing and runtime adapter modules MUST stay unhashed.
    for excluded in [
        "src/shader_mem_cache.rs",
        "src/shader_word_store.rs",
        "src/spirv_rt_adapt.rs",
        "src/shader_cache.rs",
    ] {
        assert!(
            !path_to_bucket.contains_key(excluded),
            "unhashed module {excluded} must NOT appear in TRANSLATOR_FILES"
        );
    }

    // SharedCore membership and soundness invariants.
    assert_eq!(
        path_to_bucket.get("src/shader.rs"),
        Some(&SourceBucket::SharedCore),
        "src/shader.rs dispatch/types must stay in SharedCore"
    );
    assert_eq!(
        path_to_bucket.get("src/dxil/mod.rs"),
        Some(&SourceBucket::DxilHeader),
        "src/dxil/mod.rs header parser must stay in DxilHeader"
    );
    assert_eq!(
        path_to_bucket.get("src/dxbc/spv_builder.rs"),
        Some(&SourceBucket::DxbcSpvBuilder),
        "src/dxbc/spv_builder.rs must stay in DxbcSpvBuilder"
    );
    for (root_file, expected) in [
        ("src/root_sig.rs", SourceBucket::RootSigTypes),
        ("src/types/root_sig.rs", SourceBucket::RootSigTypes),
        ("src/types/sampler.rs", SourceBucket::RootSigTypes),
        ("src/nobc_fssm", SourceBucket::NobcFssm),
    ] {
        assert_eq!(path_to_bucket.get(root_file), Some(&expected));
    }

    // SharedCore affects EVERY effective bucket.
    for b in 0..BUCKET_COUNT {
        assert!(
            SourceBucket::SharedCore.affects(b),
            "SharedCore must affect bucket {b}"
        );
    }
    // Cross-family shared modules affect all their consumers.
    for b in [BUCKET_DXBC, BUCKET_DXIL, BUCKET_NOBC_FSSM] {
        assert!(SourceBucket::RootSigTypes.affects(b));
        assert!(SourceBucket::DxbcShared.affects(b));
    }
    assert!(SourceBucket::DxbcSpvBuilder.affects(BUCKET_DXBC));
    assert!(SourceBucket::DxbcSpvBuilder.affects(BUCKET_DXIL));
    assert!(!SourceBucket::DxbcSpvBuilder.affects(BUCKET_NOBC_FSSM));
    assert!(SourceBucket::DxilHeader.affects(BUCKET_DXIL));
    assert!(SourceBucket::DxilHeader.affects(BUCKET_NOBC_FSSM));
    assert!(!SourceBucket::DxilHeader.affects(BUCKET_DXBC));

    // Guard against new files added directly under split directories (`src/dxbc`, `src/dxil`)
    // silently escaping TRANSLATOR_FILES.
    for split_dir in ["src/dxbc", "src/dxil"] {
        for entry in fs::read_dir(manifest.join(split_dir)).expect("read split dir") {
            let entry = entry.expect("dir entry");
            let file_type = entry.file_type().expect("file_type");
            let name = entry.file_name().to_string_lossy().into_owned();
            if file_type.is_dir() || name.ends_with(".rs") {
                let rel = format!("{split_dir}/{name}");
                assert!(
                    path_to_bucket.contains_key(&rel),
                    "entry {rel} inside split directory {split_dir} is missing from TRANSLATOR_FILES"
                );
            }
        }
    }
}

#[test]
fn bucket_fingerprints_scope_family_edits_and_core_moves_all() {
    let base_digests = [[0x11u8; 32]; SourceBucket::ALL.len()];
    let lock_ok = lock_fp(Some(&synthetic_lock(GFX_STANZA, "0.30.0", "aaaa", "1.5.0")));
    let base = compute_bucket_fingerprints("nyxia-d3d12", &base_digests, lock_ok);

    let changed_buckets = |src: SourceBucket| -> Vec<usize> {
        let mut digests = base_digests;
        digests[src.index()][0] ^= 0xAA;
        let next = compute_bucket_fingerprints("nyxia-d3d12", &digests, lock_ok);
        (0..BUCKET_COUNT).filter(|&i| next[i] != base[i]).collect()
    };

    assert_eq!(
        changed_buckets(SourceBucket::SharedCore),
        vec![0, 1, 2, 3, 4]
    );
    assert_eq!(
        changed_buckets(SourceBucket::RootSigTypes),
        vec![BUCKET_DXBC, BUCKET_DXIL, BUCKET_NOBC_FSSM]
    );
    assert_eq!(
        changed_buckets(SourceBucket::DxbcShared),
        vec![BUCKET_DXBC, BUCKET_DXIL, BUCKET_NOBC_FSSM]
    );
    assert_eq!(
        changed_buckets(SourceBucket::DxbcSpvBuilder),
        vec![BUCKET_DXBC, BUCKET_DXIL]
    );
    assert_eq!(changed_buckets(SourceBucket::DxbcSm45), vec![BUCKET_DXBC]);
    assert_eq!(
        changed_buckets(SourceBucket::DxilHeader),
        vec![BUCKET_DXIL, BUCKET_NOBC_FSSM]
    );
    assert_eq!(changed_buckets(SourceBucket::Dxil), vec![BUCKET_DXIL]);
    assert_eq!(
        changed_buckets(SourceBucket::NobcFssm),
        vec![BUCKET_NOBC_FSSM]
    );

    // Unrelated lockfile changes keep ALL 5 buckets identical.
    let lock_unrelated = lock_fp(Some(&synthetic_lock(GFX_STANZA, "0.31.0", "bbbb", "1.9.0")));
    assert_eq!(
        compute_bucket_fingerprints("nyxia-d3d12", &base_digests, lock_unrelated),
        base
    );

    // Malformed lockfile fails closed and moves ALL 5 buckets (and tracks unrelated edits).
    let bad_lock_a = synthetic_lock(
        &GFX_STANZA.replace("version = \"0.1.0-alpha.2\"", "version = 123"),
        "0.30.0",
        "aaaa",
        "1.5.0",
    );
    let bad_lock_b = bad_lock_a.replace("0.30.0", "0.30.1");
    let fp_bad_a =
        compute_bucket_fingerprints("nyxia-d3d12", &base_digests, lock_fp(Some(&bad_lock_a)));
    let fp_bad_b =
        compute_bucket_fingerprints("nyxia-d3d12", &base_digests, lock_fp(Some(&bad_lock_b)));
    for b in 0..BUCKET_COUNT {
        assert_ne!(fp_bad_a[b], base[b]);
        assert_ne!(fp_bad_b[b], fp_bad_a[b]);
    }
    assert_ne!(base[BUCKET_RAW], base[BUCKET_NYXS]);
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

fn lock_fp(lock: Option<&str>) -> [u8; 32] {
    let mut h = Sha256::new();
    hash_lockfile_scope(&mut h, lock.map(str::as_bytes));
    h.finalize()
}

const GFX_STANZA: &str = r#"[[package]]
name = "gfx10-spv"
version = "0.1.0-alpha.2"
source = "git+https://github.com/example/gantry?rev=aaaa#aaaa"
dependencies = [
 "thiserror 2.0.21",
]
"#;

fn synthetic_lock(gfx: &str, egui: &str, gantry_host: &str, blake3: &str) -> String {
    format!(
        "# This file is automatically @generated by Cargo.\nversion = 4\n\n\
[[package]]\nname = \"blake3\"\nversion = \"{blake3}\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\nchecksum = \"abc\"\n\n\
{gfx}\n\
[[package]]\nname = \"egui\"\nversion = \"{egui}\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\nchecksum = \"def\"\n\n\
[[package]]\nname = \"gantry-host\"\nversion = \"0.1.0-alpha.2\"\nsource = \"git+https://github.com/example/gantry?rev={gantry_host}#{gantry_host}\"\ndependencies = [\n \"gfx10-spv\",\n]\n"
    )
}

#[test]
fn sha256_known_answers() {
    let mut h = Sha256::new();
    h.update(b"abc");
    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        hex,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn unrelated_lock_changes_keep_fingerprint_identical() {
    let base = synthetic_lock(GFX_STANZA, "0.30.0", "aaaa", "1.5.0");
    let changed = synthetic_lock(GFX_STANZA, "0.31.1", "bbbb", "1.8.2");
    assert_ne!(base, changed);
    assert_eq!(lock_fp(Some(&base)), lock_fp(Some(&changed)));
    // CRLF line endings and `dependencies` changes inside the stanza are not identity.
    let crlf = base.replace('\n', "\r\n");
    assert_eq!(lock_fp(Some(&base)), lock_fp(Some(&crlf)));
    let deps = GFX_STANZA.replace("thiserror 2.0.21", "thiserror 2.0.99");
    let dep_changed = synthetic_lock(&deps, "0.30.0", "aaaa", "1.5.0");
    assert_eq!(lock_fp(Some(&base)), lock_fp(Some(&dep_changed)));
}

#[test]
fn gfx10_spv_identity_changes_alter_fingerprint_deterministically() {
    let base = synthetic_lock(GFX_STANZA, "0.30.0", "aaaa", "1.5.0");
    let fp = lock_fp(Some(&base));
    assert_eq!(fp, lock_fp(Some(&base)));

    let version = GFX_STANZA.replace("0.1.0-alpha.2", "0.1.0-alpha.3");
    let rev = GFX_STANZA.replace("rev=aaaa#aaaa", "rev=bbbb#bbbb");
    let checksum = GFX_STANZA.replace(
        "source = \"git+https://github.com/example/gantry?rev=aaaa#aaaa\"\n",
        "source = \"git+https://github.com/example/gantry?rev=aaaa#aaaa\"\nchecksum = \"c0ffee\"\n",
    );
    let mut seen = BTreeSet::new();
    seen.insert(fp);
    for stanza in [&version, &rev, &checksum] {
        let lock = synthetic_lock(stanza, "0.30.0", "aaaa", "1.5.0");
        let a = lock_fp(Some(&lock));
        assert_eq!(a, lock_fp(Some(&lock)));
        assert!(
            seen.insert(a),
            "identity change must produce a new fingerprint"
        );
    }
}

#[test]
fn missing_malformed_or_duplicate_stanza_falls_back_to_full_hash() {
    let good = synthetic_lock(GFX_STANZA, "0.30.0", "aaaa", "1.5.0");
    let scoped = lock_fp(Some(&good));

    let missing = synthetic_lock("", "0.30.0", "aaaa", "1.5.0");
    let malformed = synthetic_lock(
        &GFX_STANZA.replace("version = \"0.1.0-alpha.2\"", "version = 0.1"),
        "0.30.0",
        "aaaa",
        "1.5.0",
    );
    let no_version = synthetic_lock(
        &GFX_STANZA.replace("version = \"0.1.0-alpha.2\"\n", ""),
        "0.30.0",
        "aaaa",
        "1.5.0",
    );
    let duplicate = synthetic_lock(
        &format!("{GFX_STANZA}\n{}", GFX_STANZA.replace("alpha.2", "alpha.9")),
        "0.30.0",
        "aaaa",
        "1.5.0",
    );
    for bad in [&missing, &malformed, &no_version, &duplicate] {
        assert!(parse_scoped_package(bad).is_none());
        let fp = lock_fp(Some(bad));
        assert_ne!(fp, scoped);
        // Fallback hashes the full file, so an unrelated edit still invalidates.
        let edited = bad.replace("0.30.0", "0.30.1");
        assert_ne!(fp, lock_fp(Some(&edited)));
        // And it is domain-separated from a scoped digest of any kind.
        let mut h = Sha256::new();
        h.update(LOCK_SCOPED_DOMAIN);
        h.update(bad.as_bytes());
        assert_ne!(fp, h.finalize());
    }
    assert_ne!(LOCK_SCOPED_DOMAIN, LOCK_FALLBACK_DOMAIN);
    // Unreadable or non-UTF-8 lockfiles also fail closed, distinctly.
    assert_ne!(lock_fp(None), scoped);
    let mut h = Sha256::new();
    hash_lockfile_scope(&mut h, Some(&[0xff, 0xfe, 0x00]));
    assert_ne!(h.finalize(), lock_fp(None));
}

#[test]
fn repository_lockfile_resolves_a_scoped_gfx10_spv_stanza() {
    let lock_path = manifest_dir().join("../../Cargo.lock");
    let lock = fs::read_to_string(lock_path).expect("read Cargo.lock");
    let pkg = parse_scoped_package(&lock).expect("Cargo.lock must contain one gfx10-spv stanza");
    assert_eq!(pkg.name, "gfx10-spv");
    assert!(!pkg.version.is_empty());
    assert!(
        pkg.source.is_some_and(|s| s.starts_with("git+")),
        "gfx10-spv is pinned through a git source"
    );
}

#[test]
fn build_script_drops_package_version_and_tracks_lockfile() {
    let build_rs = fs::read_to_string(manifest_dir().join("build.rs")).expect("read build.rs");
    assert!(!build_rs.contains("CARGO_PKG_VERSION"));
    assert!(build_rs.contains("cargo:rerun-if-changed=../../Cargo.lock"));
}
