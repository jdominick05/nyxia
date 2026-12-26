use std::io::ErrorKind;
use std::path::{Path, PathBuf};

/// Snapshot of on-disk persistent shader & pipeline cache sizes for the GUI Settings tab.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct DiskCacheSnapshot {
    pub(crate) pipeline_path: Option<PathBuf>,
    pub(crate) pipeline_bytes: u64,
    pub(crate) shader_path: Option<PathBuf>,
    pub(crate) shader_bytes: u64,
    pub(crate) shader_entries: Option<u32>,
    pub(crate) shader_matches_build: Option<bool>,
}

/// Inspect on-disk sizes and header metadata without loading cache payloads into memory.
pub(crate) fn inspect_disk_caches(
    pipeline_path: Option<&Path>,
    shader_path: Option<&Path>,
) -> DiskCacheSnapshot {
    let pipeline_bytes = pipeline_path
        .and_then(|p| std::fs::metadata(p).ok())
        .filter(|m| m.is_file())
        .map_or(0, |m| m.len());
    let (shader_bytes, shader_entries, shader_matches_build) = match shader_path {
        Some(p) => {
            let base_bytes = std::fs::metadata(p)
                .ok()
                .filter(|m| m.is_file())
                .map_or(0, |m| m.len());
            let wal_bytes = std::fs::metadata(nyxia_d3d12::sibling_shader_cache_wal_path(p))
                .ok()
                .filter(|m| m.is_file())
                .map_or(0, |m| m.len());
            let info = nyxia_d3d12::inspect_shader_cache_header(p);
            (
                base_bytes.saturating_add(wal_bytes),
                info.map(|i| i.entry_count),
                info.map(|i| i.matches_current_build),
            )
        }
        None => (0, None, None),
    };
    DiskCacheSnapshot {
        pipeline_path: pipeline_path.map(Path::to_path_buf),
        pipeline_bytes,
        shader_path: shader_path.map(Path::to_path_buf),
        shader_bytes,
        shader_entries,
        shader_matches_build,
    }
}

/// Delete existing pipeline cache, SPIR-V shader cache, and sibling `.wal` files,
/// returning `(files_removed, bytes_freed)`.
pub(crate) fn clear_disk_caches(
    pipeline_path: Option<&Path>,
    shader_path: Option<&Path>,
) -> std::result::Result<(usize, u64), String> {
    let wal_path = shader_path.map(nyxia_d3d12::sibling_shader_cache_wal_path);
    let mut removed = 0usize;
    let mut freed = 0u64;
    for path in [pipeline_path, shader_path, wal_path.as_deref()]
        .into_iter()
        .flatten()
    {
        let meta = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(err) if err.kind() == ErrorKind::NotFound => continue,
            Err(err) => return Err(format!("failed to inspect cache file: {err}")),
        };
        if !meta.is_file() {
            continue;
        }
        let len = meta.len();
        std::fs::remove_file(path).map_err(|err| format!("failed to remove cache file: {err}"))?;
        removed += 1;
        freed = freed.saturating_add(len);
    }
    Ok((removed, freed))
}

/// Format a byte count into a compact human-readable string (`B`, `KiB`, `MiB`, `GiB`).
pub(crate) fn format_bytes_human(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", b / GIB)
    } else if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", b / MIB)
    } else if bytes >= 1024 {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use gantry_host_api::pipeline::ShaderStage;

    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-shader-cache-helpers-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn inspect_clear_and_format_disk_caches() {
        let dir = unique_temp_dir("inspect-clear");
        let pc_path = dir.join("vk_pipeline_cache.bin");
        let sc_path = dir.join("vk_pipeline_cache.bin.spvcache");

        fs::write(&pc_path, vec![0xAAu8; 2048]).expect("write fake pipeline cache");
        let cache = nyxia_d3d12::ShaderCache::new();
        let words: [u32; 5] = [nyxia_d3d12::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let mut blob = Vec::new();
        for w in words {
            blob.extend_from_slice(&w.to_le_bytes());
        }
        cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("compile synthetic spirv");
        let saved = cache.save_to_path(&sc_path).expect("save shader cache");
        assert!(saved.saved);

        let wal_path = nyxia_d3d12::sibling_shader_cache_wal_path(&sc_path);
        fs::write(&wal_path, vec![0xBBu8; 512]).expect("write fake wal");

        let snap = inspect_disk_caches(Some(&pc_path), Some(&sc_path));
        assert_eq!(snap.pipeline_bytes, 2048);
        assert_eq!(snap.shader_bytes, saved.saved_bytes + 512);
        assert_eq!(snap.shader_entries, Some(1));
        assert_eq!(snap.shader_matches_build, Some(true));

        // Flipping `bvh_epoch` in the `.spvcache` v6 header (offset 172..176) flags the shader
        // cache as mismatched while leaving the Vulkan pipeline cache completely untouched.
        let mut sc_bytes = fs::read(&sc_path).expect("read v6 spvcache");
        let old_bvh_epoch = u32::from_le_bytes(sc_bytes[172..176].try_into().unwrap());
        sc_bytes[172..176].copy_from_slice(&old_bvh_epoch.wrapping_add(1).to_le_bytes());
        fs::write(&sc_path, &sc_bytes).expect("write bumped bvh_epoch spvcache");
        let snap_bvh_bump = inspect_disk_caches(Some(&pc_path), Some(&sc_path));
        assert_eq!(snap_bvh_bump.pipeline_bytes, 2048);
        assert_eq!(snap_bvh_bump.shader_entries, Some(1));
        assert_eq!(snap_bvh_bump.shader_matches_build, Some(false));
        assert_eq!(
            fs::read(&pc_path).expect("pipeline cache intact"),
            vec![0xAAu8; 2048]
        );

        let (removed, freed) =
            clear_disk_caches(Some(&pc_path), Some(&sc_path)).expect("clear caches");
        assert_eq!(removed, 3);
        assert_eq!(freed, 2048 + saved.saved_bytes + 512);
        assert!(!pc_path.exists());
        assert!(!sc_path.exists());
        assert!(!wal_path.exists());

        // Clearing again when files are missing is a clean no-op.
        let (removed2, freed2) =
            clear_disk_caches(Some(&pc_path), Some(&sc_path)).expect("clear missing");
        assert_eq!(removed2, 0);
        assert_eq!(freed2, 0);

        assert_eq!(format_bytes_human(0), "0 B");
        assert_eq!(format_bytes_human(512), "512 B");
        assert_eq!(format_bytes_human(2048), "2.0 KiB");
        assert_eq!(format_bytes_human(5 * 1024 * 1024), "5.0 MiB");
        assert_eq!(format_bytes_human(2 * 1024 * 1024 * 1024), "2.00 GiB");

        let _ = fs::remove_dir_all(&dir);
    }
}
