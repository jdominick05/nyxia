//! Normalized UTF-8 forward-slash VFS path utilities.

use crate::error::{VfsError, VfsResult};

/// Normalize a VFS path into canonical relative forward-slash UTF-8 form.
///
/// - Backslashes (`\`) are converted to forward slashes (`/`).
/// - Leading `/` and `./` prefixes and trailing `/` are stripped.
/// - Repeated slashes (`//`) and `.` segments are collapsed.
/// - `..` segments and NUL bytes are rejected with [`VfsError::InvalidPath`].
/// - The root directory normalizes to `""`.
pub fn normalize_path(path: &str) -> VfsResult<String> {
    if path.contains('\0') {
        return Err(VfsError::InvalidPath("path contains NUL byte".to_string()));
    }
    let mut parts: Vec<&str> = Vec::new();
    for segment in path.split(['/', '\\']) {
        match segment {
            "" | "." => {}
            ".." => {
                return Err(VfsError::InvalidPath(format!(
                    "parent traversal '..' is not allowed: {path}"
                )));
            }
            seg => parts.push(seg),
        }
    }
    Ok(parts.join("/"))
}

/// Split a normalized path into `(parent_dir, file_name)`.
///
/// Returns `None` for the empty root path `""`.
pub(crate) fn split_parent(norm: &str) -> Option<(&str, &str)> {
    if norm.is_empty() {
        return None;
    }
    match norm.rfind('/') {
        Some(idx) => Some((&norm[..idx], &norm[idx + 1..])),
        None => Some(("", norm)),
    }
}

/// Iterate over strict ancestor directory paths of `norm` from shallowest to deepest.
pub(crate) fn ancestors(norm: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for (idx, b) in norm.bytes().enumerate() {
        if b == b'/' {
            out.push(&norm[..idx]);
        }
    }
    out
}

/// Lookup table supporting exact-case match with case-insensitive fallback.
#[derive(Debug, Clone, Default)]
pub(crate) struct CaseIndex<T> {
    exact: std::collections::BTreeMap<String, T>,
    lower: std::collections::BTreeMap<String, Vec<(String, T)>>,
}

impl<T: Clone> CaseIndex<T> {
    pub fn insert(&mut self, norm_path: String, value: T) {
        let lower_key = norm_path.to_lowercase();
        let entry = self.lower.entry(lower_key).or_default();
        if let Some(pos) = entry.iter().position(|(k, _)| k == &norm_path) {
            entry[pos].1 = value.clone();
        } else {
            entry.push((norm_path.clone(), value.clone()));
            entry.sort_by(|a, b| a.0.cmp(&b.0));
        }
        self.exact.insert(norm_path, value);
    }

    pub fn get(&self, norm_path: &str) -> Option<(&str, &T)> {
        if let Some((k, v)) = self.exact.get_key_value(norm_path) {
            return Some((k.as_str(), v));
        }
        let lower_key = norm_path.to_lowercase();
        self.lower
            .get(&lower_key)
            .and_then(|list| list.first())
            .map(|(k, v)| (k.as_str(), v))
    }

    pub fn contains_exact_or_ci(&self, norm_path: &str) -> bool {
        self.get(norm_path).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_slashes_and_rejects_traversal() {
        assert_eq!(normalize_path("").unwrap(), "");
        assert_eq!(normalize_path("/").unwrap(), "");
        assert_eq!(normalize_path("./foo\\bar//baz/").unwrap(), "foo/bar/baz");
        assert!(normalize_path("../secret").is_err());
        assert!(normalize_path("a/../b").is_err());
        assert!(normalize_path("a\0b").is_err());
    }

    #[test]
    fn exact_case_wins_before_case_insensitive_fallback() {
        let mut idx = CaseIndex::default();
        idx.insert("Assets/Texture.bin".to_string(), 1);
        idx.insert("assets/texture.bin".to_string(), 2);

        assert_eq!(
            idx.get("Assets/Texture.bin"),
            Some(("Assets/Texture.bin", &1))
        );
        assert_eq!(
            idx.get("assets/texture.bin"),
            Some(("assets/texture.bin", &2))
        );
        assert_eq!(
            idx.get("ASSETS/TEXTURE.BIN"),
            Some(("Assets/Texture.bin", &1))
        );
    }
}
