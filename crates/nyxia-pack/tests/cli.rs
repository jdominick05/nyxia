use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-pack-test-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_nyxia-pack")
}

#[test]
fn cli_exercises_all_five_subcommands() {
    let tmp = TempDir::new("all-cmds");
    let base_dir = tmp.path().join("base");
    let updated_dir = tmp.path().join("updated");
    let out_dir = tmp.path().join("out");
    let base_szvd = tmp.path().join("base.szvd");
    let patch_szvd = tmp.path().join("patch.szvd");

    fs::create_dir_all(base_dir.join("sub")).unwrap();
    fs::create_dir_all(updated_dir.join("sub")).unwrap();

    let keep_data = vec![0x42u8; 96 * 1024];
    let mut mod_v1 = vec![0x11u8; 192 * 1024];
    for (i, b) in mod_v1.iter_mut().enumerate() {
        *b = (i % 199) as u8;
    }
    let mut mod_v2 = mod_v1.clone();
    mod_v2[10] ^= 0xFF;

    fs::write(base_dir.join("sub/keep.bin"), &keep_data).unwrap();
    fs::write(base_dir.join("sub/mod.bin"), &mod_v1).unwrap();
    fs::write(base_dir.join("remove_me.txt"), b"gone in patch").unwrap();

    fs::write(updated_dir.join("sub/keep.bin"), &keep_data).unwrap();
    fs::write(updated_dir.join("sub/mod.bin"), &mod_v2).unwrap();
    fs::write(updated_dir.join("added.txt"), b"hello nyxia").unwrap();

    // 1. pack
    let out = Command::new(bin())
        .arg("pack")
        .arg(&base_dir)
        .arg("-o")
        .arg(&base_szvd)
        .args(["--chunk-kib", "64", "--level", "5"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pack failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. verify base
    let out = Command::new(bin())
        .arg("verify")
        .arg(&base_szvd)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "verify base failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("verified "));
    assert!(stdout.contains("merkle=true"));

    // 3. info
    let out = Command::new(bin())
        .arg("info")
        .arg(&base_szvd)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "info failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let info_out = String::from_utf8_lossy(&out.stdout);
    assert!(info_out.contains("chunk_size: 65536 bytes"));
    assert!(info_out.contains("files: 3"));

    // 4. delta
    let out = Command::new(bin())
        .arg("delta")
        .arg("--base")
        .arg(&base_szvd)
        .arg(&updated_dir)
        .arg("-o")
        .arg(&patch_szvd)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "delta failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 4b. verify delta with --base
    let out = Command::new(bin())
        .arg("verify")
        .arg(&patch_szvd)
        .arg("--base")
        .arg(&base_szvd)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "verify delta failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 5. extract base + overlay
    let out = Command::new(bin())
        .arg("extract")
        .arg(&base_szvd)
        .arg("--overlay")
        .arg(&patch_szvd)
        .arg("-o")
        .arg(&out_dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "extract failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    assert_eq!(fs::read(out_dir.join("sub/keep.bin")).unwrap(), keep_data);
    assert_eq!(fs::read(out_dir.join("sub/mod.bin")).unwrap(), mod_v2);
    assert_eq!(fs::read(out_dir.join("added.txt")).unwrap(), b"hello nyxia");
    assert!(!out_dir.join("remove_me.txt").exists());
}
