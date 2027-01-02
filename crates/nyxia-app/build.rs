//! Build script for `nyxia-app` that embeds release tag and short Git SHA.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "../../tools/win32_icon_res.rs"]
mod win32_icon_res;

fn main() {
    println!("cargo:rerun-if-env-changed=NYXIA_RELEASE_TAG");
    println!("cargo:rerun-if-env-changed=GITHUB_SHA");

    win32_icon_res::embed_windows_icon("nyxia-app");

    // On Windows x64 MSVC, default `/HIGHENTROPYVA` forces unhinted `vkMapMemory`
    // mappings for `MemoryClass::DeviceHostCoherent` (ReBAR) buffers to 42-bit+
    // addresses (> 1 TiB), exceeding `GUEST_VA_LIMIT_40BIT`. Disabling it keeps
    // `/DYNAMICBASE`, `/NXCOMPAT`, and `/LARGEADDRESSAWARE` enabled (keeping
    // `nyxia-app.exe` in `0x7ff6_xxxx_xxxx`) while placing ReBAR mappings safely
    // below 1 TiB.
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if should_disable_high_entropy_va(&target_os, &target_env) {
        println!("cargo:rustc-link-arg-bin=nyxia-app=/HIGHENTROPYVA:NO");
    }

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
    let gantry_sha = resolve_gantry_sha(&manifest_dir);

    println!("cargo:rustc-env=NYXIA_RELEASE_TAG={release_tag}");
    println!("cargo:rustc-env=NYXIA_GIT_SHA={git_sha}");
    println!("cargo:rustc-env=NYXIA_GANTRY_SHA={gantry_sha}");
}

fn should_disable_high_entropy_va(target_os: &str, target_env: &str) -> bool {
    target_os == "windows" && target_env == "msvc"
}

fn resolve_gantry_sha(manifest_dir: &Path) -> String {
    let workspace_toml = manifest_dir.join("../../Cargo.toml");
    if workspace_toml.exists() {
        println!("cargo:rerun-if-changed={}", workspace_toml.display());
    }
    let Ok(contents) = fs::read_to_string(&workspace_toml) else {
        return "unknown".to_string();
    };
    for line in contents.lines() {
        let trimmed = line.trim();
        if !(trimmed.starts_with("gantry-host ")
            || trimmed.starts_with("gantry-host=")
            || trimmed.starts_with("gfx10-spv "))
        {
            continue;
        }
        if let Some(idx) = trimmed.find("rev") {
            let after = &trimmed[idx + 3..];
            if let Some(eq_idx) = after.find('=') {
                let val = after[eq_idx + 1..].trim_start();
                if let Some(rest) = val.strip_prefix('"')
                    && let Some(end) = rest.find('"')
                {
                    let rev = &rest[..end];
                    if let Some(short) = rev.get(..7)
                        && short.bytes().all(|b| b.is_ascii_hexdigit())
                    {
                        return short.to_ascii_lowercase();
                    }
                }
            }
        }
    }
    "unknown".to_string()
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
