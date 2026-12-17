//! Build script for `nyxia-app` that embeds release tag and short Git SHA.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=NYXIA_RELEASE_TAG");
    println!("cargo:rerun-if-env-changed=GITHUB_SHA");

    let release_tag = env::var("NYXIA_RELEASE_TAG")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            let pkg_ver = env::var("CARGO_PKG_VERSION")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "0.1.0-alpha.1".to_string());
            format!("v{pkg_ver}")
        });

    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));

    emit_git_rerun_hints(&manifest_dir);
    let git_sha = resolve_git_sha(&manifest_dir);

    println!("cargo:rustc-env=NYXIA_RELEASE_TAG={release_tag}");
    println!("cargo:rustc-env=NYXIA_GIT_SHA={git_sha}");
}

fn resolve_git_sha(manifest_dir: &Path) -> String {
    if let Ok(github_sha) = env::var("GITHUB_SHA") {
        let trimmed = github_sha.trim();
        if let Some(short) = trimmed.get(..7)
            && short.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return short.to_ascii_lowercase();
        }
    }

    if let Some(short) = run_git(manifest_dir, &["rev-parse", "--short=7", "HEAD"])
        && !short.is_empty()
        && short.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return short.to_ascii_lowercase();
    }

    "unknown".to_string()
}

fn emit_git_rerun_hints(manifest_dir: &Path) {
    if let Some(head_path) = git_existing_path(manifest_dir, "HEAD") {
        println!("cargo:rerun-if-changed={}", head_path.display());
        if let Ok(head_contents) = fs::read_to_string(&head_path)
            && let Some(symref) = head_contents.trim().strip_prefix("ref:")
        {
            let symref = symref.trim();
            if !symref.is_empty()
                && let Some(ref_path) = git_existing_path(manifest_dir, symref)
            {
                println!("cargo:rerun-if-changed={}", ref_path.display());
            }
        }
    }
}

fn git_existing_path(manifest_dir: &Path, git_rel: &str) -> Option<PathBuf> {
    let raw = run_git(manifest_dir, &["rev-parse", "--git-path", git_rel])?;
    let p = PathBuf::from(raw);
    let resolved = if p.is_absolute() {
        p
    } else {
        manifest_dir.join(p)
    };
    resolved.exists().then_some(resolved)
}

fn run_git(manifest_dir: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .args(args)
        .current_dir(manifest_dir)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}
