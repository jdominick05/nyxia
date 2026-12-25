use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_void};
use std::fs;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::super::async_ops::XAsyncBlock;
use super::super::common::{
    E_FAIL, E_GS_BLOB_NOT_FOUND, E_GS_PROVIDED_BUFFER_TOO_SMALL, S_OK, XUserHandle,
};
use super::persistence::{
    FAIL_NEXT_PERSIST, container_file_path, crc32_ieee, hex_prefix_lower, parse_container_file,
    partition_dir_path, serialize_container_file, sha256,
};
use super::state::{ContainerEntry, SaveKey};
use super::*;

static PERSIST_TEST_LOCK: Mutex<()> = Mutex::new(());

struct TestDir(PathBuf);

impl TestDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "nyxia-gamesave-test-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create test dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordedContainer {
    name: String,
    display_name: String,
    blob_count: u32,
    total_size: u64,
    last_modified_time: i64,
}

extern "win64" fn collect_containers(
    info: *const XGameSaveContainerInfo,
    context: *mut c_void,
) -> bool {
    // SAFETY: called synchronously by `invoke_container_callbacks` with live pointers.
    unsafe {
        let info = &*info;
        let out = &mut *(context as *mut Vec<RecordedContainer>);
        let name = CStr::from_ptr(info.name as *const i8)
            .to_string_lossy()
            .into_owned();
        let display_name = CStr::from_ptr(info.display_name as *const i8)
            .to_string_lossy()
            .into_owned();
        out.push(RecordedContainer {
            name,
            display_name,
            blob_count: info.blob_count,
            total_size: info.total_size,
            last_modified_time: info.last_modified_time,
        });
    }
    true
}

fn open_provider(xuid: u64, scid: &str) -> (XUserHandle, XGameSaveProviderHandle) {
    let user = super::super::user::alloc_user(xuid, 1);
    let scid_c = CString::new(scid).expect("scid cstr");
    let mut provider: XGameSaveProviderHandle = std::ptr::null_mut();
    // SAFETY: valid CString and writable out-pointer.
    let hr = unsafe {
        win64_xgame_save_initialize_provider(
            user,
            scid_c.as_ptr() as *const u8,
            false,
            &mut provider,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!provider.is_null());
    (user, provider)
}

fn close_provider_and_user(user: XUserHandle, provider: XGameSaveProviderHandle) {
    win64_xgame_save_close_provider(provider);
    super::super::user::win64_xuser_close_handle(user);
}

fn list_containers(provider: XGameSaveProviderHandle) -> Vec<RecordedContainer> {
    let mut out = Vec::new();
    // SAFETY: `out` lives for the entire synchronous enumeration call.
    let hr = unsafe {
        win64_xgame_save_enumerate_container_info(
            provider,
            (&mut out as *mut Vec<RecordedContainer>).cast(),
            Some(collect_containers),
        )
    };
    assert_eq!(hr, S_OK);
    out
}

fn read_blob(
    provider: XGameSaveProviderHandle,
    container_name: &str,
    blob_name: &str,
) -> Result<Vec<u8>, i32> {
    let cname = CString::new(container_name).unwrap();
    let mut container: XGameSaveContainerHandle = std::ptr::null_mut();
    // SAFETY: valid pointers.
    let hr = unsafe {
        win64_xgame_save_create_container(provider, cname.as_ptr() as *const u8, &mut container)
    };
    if hr != S_OK {
        return Err(hr);
    }
    let bname = CString::new(blob_name).unwrap();
    let names = [bname.as_ptr() as *const u8];
    let mut count = 1u32;
    let mut buf = vec![0u8; size_of::<XGameSaveBlob>() + blob_name.len() + 1 + 4096];
    // SAFETY: valid pointers and sized buffer.
    let mut read_hr = unsafe {
        win64_xgame_save_read_blob_data(
            container,
            names.as_ptr(),
            &mut count,
            buf.len(),
            buf.as_mut_ptr().cast(),
        )
    };
    if read_hr == E_GS_PROVIDED_BUFFER_TOO_SMALL {
        // Re-read with a larger buffer when testing multi-megabyte blobs.
        let mut async_block = XAsyncBlock::default();
        // SAFETY: valid pointers.
        let async_hr = unsafe {
            win64_xgame_save_read_blob_data_async(container, names.as_ptr(), 1, &mut async_block)
        };
        if async_hr != S_OK {
            win64_xgame_save_close_container(container);
            return Err(async_hr);
        }
        let mut needed = 0usize;
        // SAFETY: valid async block.
        let _ = unsafe {
            super::super::async_ops::win64_xasync_get_result_size(&mut async_block, &mut needed)
        };
        buf.resize(needed.max(size_of::<XGameSaveBlob>()), 0);
        let mut out_count = 0u32;
        // SAFETY: valid buffer of exact size `needed`.
        read_hr = unsafe {
            win64_xgame_save_read_blob_data_result(
                &mut async_block,
                buf.len(),
                buf.as_mut_ptr().cast(),
                &mut out_count,
            )
        };
        count = out_count;
    }
    win64_xgame_save_close_container(container);
    if read_hr != S_OK {
        return Err(read_hr);
    }
    assert_eq!(count, 1);
    // SAFETY: `pack_blobs_into_buffer` initialized entry 0 inside `buf`.
    let blob = unsafe { std::ptr::read_unaligned(buf.as_ptr().cast::<XGameSaveBlob>()) };
    // SAFETY: `blob.data` points inside `buf` for `blob.info.size` bytes.
    let data = unsafe { std::slice::from_raw_parts(blob.data, blob.info.size as usize) };
    Ok(data.to_vec())
}

fn write_container_update(
    provider: XGameSaveProviderHandle,
    container_name: &str,
    display_name: Option<&str>,
    writes: &[(&str, &[u8])],
    deletes: &[&str],
) -> i32 {
    let cname = CString::new(container_name).unwrap();
    let mut container: XGameSaveContainerHandle = std::ptr::null_mut();
    // SAFETY: valid pointers.
    let hr = unsafe {
        win64_xgame_save_create_container(provider, cname.as_ptr() as *const u8, &mut container)
    };
    assert_eq!(hr, S_OK);

    let dn_c = display_name.map(|s| CString::new(s).unwrap());
    let dn_ptr = dn_c
        .as_ref()
        .map_or(std::ptr::null(), |c| c.as_ptr() as *const u8);
    let mut update: XGameSaveUpdateHandle = std::ptr::null_mut();
    // SAFETY: valid pointers.
    assert_eq!(
        unsafe { win64_xgame_save_create_update(container, dn_ptr, &mut update) },
        S_OK
    );
    for (blob_name, payload) in writes {
        let bn = CString::new(*blob_name).unwrap();
        // SAFETY: valid pointers and lengths.
        assert_eq!(
            unsafe {
                win64_xgame_save_submit_blob_write(
                    update,
                    bn.as_ptr() as *const u8,
                    payload.as_ptr(),
                    payload.len(),
                )
            },
            S_OK
        );
    }
    for blob_name in deletes {
        let bn = CString::new(*blob_name).unwrap();
        // SAFETY: valid pointers.
        assert_eq!(
            unsafe { win64_xgame_save_submit_blob_delete(update, bn.as_ptr() as *const u8) },
            S_OK
        );
    }
    let submit_hr = win64_xgame_save_submit_update(update);
    win64_xgame_save_close_update(update);
    win64_xgame_save_close_container(container);
    submit_hr
}

fn collect_all_rel_paths(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if let Ok(rel) = p.strip_prefix(root) {
                out.push(rel.to_string_lossy().into_owned());
            }
            if p.is_dir() {
                stack.push(p);
            }
        }
    }
    out.sort();
    out
}

#[test]
fn sha256_and_crc32_match_standard_vectors() {
    assert_eq!(
        hex_prefix_lower(&sha256(b""), 32),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex_prefix_lower(&sha256(b"abc"), 32),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex_prefix_lower(
            &sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            32
        ),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
}

#[test]
fn default_none_root_stays_in_memory_and_isolates_roots() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir_a = TestDir::new("iso-a");
    let dir_b = TestDir::new("iso-b");
    let scid = "00000000-0000-0000-0000-000000000101";
    let xuid = 0x1111_2222_3333_4444;

    {
        let _g = enter_gamesave_root(None);
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p, "mem_only", Some("Mem"), &[("b", b"inmem")], &[]),
            S_OK
        );
        assert_eq!(read_blob(p, "mem_only", "b"), Ok(b"inmem".to_vec()));
        close_provider_and_user(u, p);
    }
    assert!(collect_all_rel_paths(dir_a.path()).is_empty());

    {
        let _g = enter_gamesave_root(Some(dir_a.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        assert!(list_containers(p).is_empty());
        assert_eq!(
            write_container_update(p, "root_a", Some("Root A"), &[("b", b"alpha")], &[]),
            S_OK
        );
        close_provider_and_user(u, p);
    }

    {
        let _g = enter_gamesave_root(Some(dir_b.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        assert!(list_containers(p).is_empty());
        assert_eq!(read_blob(p, "root_a", "b"), Err(E_GS_BLOB_NOT_FOUND));
        close_provider_and_user(u, p);
    }
}

#[test]
fn persistence_round_trip_covers_paths_case_empty_delete_and_quota() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("round-trip");
    let scid = "secret-scid-00000000-0000-0000-0001";
    let xuid = 0x0102_0304_0506_0708;

    let expected_before: Vec<RecordedContainer>;
    let expected_quota: i64;
    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);

        // CreateContainer alone must remain handle-only (not persisted yet).
        let cname = CString::new("uncommitted").unwrap();
        let mut ch: XGameSaveContainerHandle = std::ptr::null_mut();
        // SAFETY: valid pointers.
        assert_eq!(
            unsafe { win64_xgame_save_create_container(p, cname.as_ptr() as *const u8, &mut ch) },
            S_OK
        );
        win64_xgame_save_close_container(ch);
        assert!(list_containers(p).is_empty());

        // Nested /, case-distinct (SaveA vs savea), Windows reserved (CON), and empty update.
        assert_eq!(
            write_container_update(
                p,
                "dir/sub/slot_1",
                Some("Nested Slot"),
                &[("header", b"HDR1"), ("payload", &[0xaa; 512])],
                &[],
            ),
            S_OK
        );
        assert_eq!(
            write_container_update(p, "SaveA", Some("Upper"), &[("v", b"UPPER")], &[]),
            S_OK
        );
        assert_eq!(
            write_container_update(p, "savea", Some("Lower"), &[("v", b"lower")], &[]),
            S_OK
        );
        assert_eq!(
            write_container_update(p, "CON", Some("Reserved"), &[("k", b"reserved")], &[]),
            S_OK
        );
        assert_eq!(
            write_container_update(p, "empty_box", Some("Empty Box"), &[], &[]),
            S_OK
        );
        // Delete one blob from nested container and keep the other.
        assert_eq!(
            write_container_update(p, "dir/sub/slot_1", None, &[], &["header"]),
            S_OK
        );
        // Create then delete a container.
        assert_eq!(
            write_container_update(p, "temp_del", Some("Temp"), &[("x", b"gone")], &[]),
            S_OK
        );
        let del_name = CString::new("temp_del").unwrap();
        // SAFETY: valid pointers.
        assert_eq!(
            unsafe { win64_xgame_save_delete_container(p, del_name.as_ptr() as *const u8) },
            S_OK
        );
        // Deleting a missing container succeeds cleanly.
        let missing_name = CString::new("does_not_exist").unwrap();
        // SAFETY: valid pointers.
        assert_eq!(
            unsafe { win64_xgame_save_delete_container(p, missing_name.as_ptr() as *const u8) },
            S_OK
        );

        expected_before = list_containers(p);
        let mut rem = 0i64;
        // SAFETY: valid writable pointer.
        assert_eq!(
            unsafe { win64_xgame_save_get_remaining_quota(p, &mut rem) },
            S_OK
        );
        expected_quota = rem;
        close_provider_and_user(u, p);
    }

    // Verify no raw guest strings appear anywhere in host paths.
    let rel_paths = collect_all_rel_paths(dir.path());
    assert_eq!(rel_paths.len(), 6); // 1 partition dir + 5 container files
    for rel in &rel_paths {
        assert!(!rel.contains("secret-scid"));
        assert!(!rel.contains("SaveA"));
        assert!(!rel.contains("savea"));
        assert!(!rel.contains("CON"));
        assert!(!rel.contains("slot_1"));
        assert!(!rel.contains("empty_box"));
    }

    // Simulated restart: re-enter root and verify fresh load from disk.
    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);

        let after = list_containers(p);
        assert_eq!(after, expected_before);
        assert_eq!(after.len(), 5);
        assert!(after.iter().all(|c| c.name != "uncommitted"));
        assert!(after.iter().all(|c| c.name != "temp_del"));

        let mut rem_after = 0i64;
        // SAFETY: valid writable pointer.
        assert_eq!(
            unsafe { win64_xgame_save_get_remaining_quota(p, &mut rem_after) },
            S_OK
        );
        assert_eq!(rem_after, expected_quota);

        assert_eq!(
            read_blob(p, "dir/sub/slot_1", "header"),
            Err(E_GS_BLOB_NOT_FOUND)
        );
        assert_eq!(
            read_blob(p, "dir/sub/slot_1", "payload"),
            Ok(vec![0xaa; 512])
        );
        assert_eq!(read_blob(p, "SaveA", "v"), Ok(b"UPPER".to_vec()));
        assert_eq!(read_blob(p, "savea", "v"), Ok(b"lower".to_vec()));
        assert_eq!(read_blob(p, "CON", "k"), Ok(b"reserved".to_vec()));
        close_provider_and_user(u, p);
    }
}

#[test]
fn corrupt_and_foreign_files_are_skipped_with_privacy_safe_diag() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _trace_lock = crate::trace::lock_trace_for_test();
    let prev_trace = crate::trace::hle_trace_stderr_enabled();
    crate::trace::clear_hle_trace();
    crate::trace::set_hle_trace_stderr(true);

    let dir = TestDir::new("corrupt");
    let scid = "scid-corrupt-test";
    let xuid = 0x5555_6666_7777_8888;
    let key = SaveKey {
        scid: scid.to_string(),
        xuid,
    };

    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p, "good", Some("Good"), &[("b", b"ok")], &[]),
            S_OK
        );
        close_provider_and_user(u, p);
    }

    let pdir = partition_dir_path(dir.path(), &key);
    // Truncated header.
    fs::write(pdir.join("c_00000000000000000000000000000001.gs"), b"NXGS").unwrap();
    // Valid magic, bad checksum.
    let mut bad_crc = serialize_container_file(
        &key,
        "bad_crc",
        &ContainerEntry {
            display_name: "Bad".to_string(),
            blobs: BTreeMap::new(),
            last_modified_time: 123,
        },
    )
    .unwrap();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0xff;
    fs::write(container_file_path(dir.path(), &key, "bad_crc"), &bad_crc).unwrap();
    // Foreign container identity stored inside this partition.
    let foreign_key = SaveKey {
        scid: "other-scid".to_string(),
        xuid: 99,
    };
    let foreign_bytes = serialize_container_file(
        &foreign_key,
        "foreign",
        &ContainerEntry {
            display_name: "Foreign".to_string(),
            blobs: BTreeMap::new(),
            last_modified_time: 456,
        },
    )
    .unwrap();
    fs::write(
        container_file_path(dir.path(), &key, "foreign"),
        &foreign_bytes,
    )
    .unwrap();
    // Valid header/identity but filename does not match container_name hash.
    let renamed_bytes = serialize_container_file(
        &key,
        "real_name",
        &ContainerEntry {
            display_name: "Renamed".to_string(),
            blobs: BTreeMap::new(),
            last_modified_time: 789,
        },
    )
    .unwrap();
    fs::write(
        container_file_path(dir.path(), &key, "wrong_name"),
        &renamed_bytes,
    )
    .unwrap();

    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        let containers = list_containers(p);
        assert_eq!(containers.len(), 1);
        assert_eq!(containers[0].name, "good");
        assert_eq!(read_blob(p, "good", "b"), Ok(b"ok".to_vec()));
        close_provider_and_user(u, p);
    }

    let recent = crate::trace::recent_hle_calls(64);
    crate::trace::set_hle_trace_stderr(prev_trace);
    let skip_lines: Vec<&String> = recent
        .iter()
        .filter(|l| l.contains("XGameSave persistence skip"))
        .collect();
    assert!(
        skip_lines.len() >= 4,
        "expected skip diagnostics, got {recent:?}"
    );
    let dir_str = dir.path().to_string_lossy();
    for line in skip_lines {
        assert!(!line.contains(dir_str.as_ref()));
        assert!(!line.contains(scid));
        assert!(!line.contains("other-scid"));
        assert!(!line.contains("foreign"));
    }
}

#[test]
fn write_and_delete_failures_keep_memory_and_disk_consistent() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("failures");
    let scid = "scid-failure-test";
    let xuid = 0xaaaa_bbbb_cccc_dddd;
    let key = SaveKey {
        scid: scid.to_string(),
        xuid,
    };

    let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
    let (u, p) = open_provider(xuid, scid);

    // Initial valid v1 write.
    assert_eq!(
        write_container_update(p, "slot1", Some("V1"), &[("data", b"v1-bytes")], &[]),
        S_OK
    );

    // Case 1: injected atomic write failure preserves v1 in memory, v1 on disk, and leaves update unsubmitted.
    let cname = CString::new("slot1").unwrap();
    let mut ch: XGameSaveContainerHandle = std::ptr::null_mut();
    // SAFETY: valid pointers.
    assert_eq!(
        unsafe { win64_xgame_save_create_container(p, cname.as_ptr() as *const u8, &mut ch) },
        S_OK
    );
    let mut upd: XGameSaveUpdateHandle = std::ptr::null_mut();
    let v2_dn = CString::new("V2").unwrap();
    // SAFETY: valid pointers.
    assert_eq!(
        unsafe { win64_xgame_save_create_update(ch, v2_dn.as_ptr() as *const u8, &mut upd) },
        S_OK
    );
    let bn = CString::new("data").unwrap();
    // SAFETY: valid pointers.
    assert_eq!(
        unsafe {
            win64_xgame_save_submit_blob_write(
                upd,
                bn.as_ptr() as *const u8,
                b"v2-bytes".as_ptr(),
                8,
            )
        },
        S_OK
    );
    FAIL_NEXT_PERSIST.store(true, Ordering::SeqCst);
    assert_eq!(win64_xgame_save_submit_update(upd), E_FAIL);
    assert_eq!(read_blob(p, "slot1", "data"), Ok(b"v1-bytes".to_vec()));
    let slot1_path = container_file_path(dir.path(), &key, "slot1");
    let (_, disk_entry) = parse_container_file(&slot1_path, &key).unwrap();
    assert_eq!(disk_entry.display_name, "V1");
    assert_eq!(disk_entry.blobs.get("data").unwrap(), b"v1-bytes");

    // Retry with the same unsubmitted update handle succeeds.
    assert_eq!(win64_xgame_save_submit_update(upd), S_OK);
    win64_xgame_save_close_update(upd);
    win64_xgame_save_close_container(ch);
    assert_eq!(read_blob(p, "slot1", "data"), Ok(b"v2-bytes".to_vec()));

    // Case 2: directory at destination causes rename failure + temp cleanup.
    let blocked_path = container_file_path(dir.path(), &key, "blocked");
    fs::create_dir_all(&blocked_path).unwrap();
    assert_eq!(
        write_container_update(p, "blocked", Some("Blocked"), &[("k", b"v")], &[]),
        E_FAIL
    );
    assert!(list_containers(p).iter().all(|c| c.name != "blocked"));
    let pdir = partition_dir_path(dir.path(), &key);
    let leftover_tmps: Vec<_> = fs::read_dir(&pdir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("tmp"))
        .collect();
    assert!(leftover_tmps.is_empty());

    // Case 3: foreign file at destination refuses overwrite and preserves foreign bytes.
    let foreign_dest = container_file_path(dir.path(), &key, "collision");
    let foreign_key = SaveKey {
        scid: "foreign-scid".to_string(),
        xuid: 1234,
    };
    let foreign_bytes = serialize_container_file(
        &foreign_key,
        "other",
        &ContainerEntry {
            display_name: "Foreign".to_string(),
            blobs: BTreeMap::new(),
            last_modified_time: 1,
        },
    )
    .unwrap();
    fs::write(&foreign_dest, &foreign_bytes).unwrap();
    assert_eq!(
        write_container_update(p, "collision", Some("Mine"), &[("k", b"v")], &[]),
        E_FAIL
    );
    assert_eq!(fs::read(&foreign_dest).unwrap(), foreign_bytes);
    assert!(list_containers(p).iter().all(|c| c.name != "collision"));

    // Case 4: DeleteContainer fails with E_FAIL if removal fails (directory at path),
    // keeping the in-memory entry intact.
    fs::remove_file(&slot1_path).unwrap();
    fs::create_dir_all(&slot1_path).unwrap();
    assert_eq!(
        unsafe { win64_xgame_save_delete_container(p, cname.as_ptr() as *const u8) },
        E_FAIL
    );
    assert!(list_containers(p).iter().any(|c| c.name == "slot1"));

    close_provider_and_user(u, p);
}

#[test]
fn container_accumulating_above_16mib_persists_and_reloads() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("large-container");
    let scid = "scid-large-container";
    let xuid = 0x9999_0000_1111_2222;
    let nine_mib = vec![0x5a_u8; 9 * 1024 * 1024];

    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p, "big", Some("Big"), &[("part1", &nine_mib)], &[]),
            S_OK
        );
        assert_eq!(
            write_container_update(p, "big", None, &[("part2", &nine_mib)], &[]),
            S_OK
        );
        close_provider_and_user(u, p);
    }

    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        let containers = list_containers(p);
        assert_eq!(containers.len(), 1);
        assert_eq!(containers[0].blob_count, 2);
        assert_eq!(containers[0].total_size, (18 * 1024 * 1024) as u64);
        let mut rem = 0i64;
        // SAFETY: valid writable pointer.
        assert_eq!(
            unsafe { win64_xgame_save_get_remaining_quota(p, &mut rem) },
            S_OK
        );
        assert_eq!(
            rem,
            (XGAMESAVE_DEFAULT_QUOTA_BYTES as i64) - (18 * 1024 * 1024) as i64
        );
        close_provider_and_user(u, p);
    }
}

#[test]
fn overlapping_guards_and_out_of_order_drops_preserve_roots_and_handles() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir_a = TestDir::new("ooo-a");
    let dir_b = TestDir::new("ooo-b");
    let scid = "scid-overlap-test";
    let xuid = 0x1234_5678_9abc_def0;

    let g_a = enter_gamesave_root(Some(dir_a.path().to_path_buf()));
    let (u_a, p_a) = open_provider(xuid, scid);
    assert_eq!(
        write_container_update(p_a, "slot", Some("A"), &[("v", b"from-a")], &[]),
        S_OK
    );

    let g_b = enter_gamesave_root(Some(dir_b.path().to_path_buf()));
    let (u_b, p_b) = open_provider(xuid, scid);
    assert_eq!(
        write_container_update(p_b, "slot", Some("B"), &[("v", b"from-b")], &[]),
        S_OK
    );

    // Enter an ephemeral fallback guard and drop g_a out of order while p_a/p_b remain live.
    let g_none = enter_gamesave_root(None);
    drop(g_a);

    // Both open handles must stay pinned to the exact roots they were opened under.
    assert_eq!(read_blob(p_a, "slot", "v"), Ok(b"from-a".to_vec()));
    assert_eq!(read_blob(p_b, "slot", "v"), Ok(b"from-b".to_vec()));

    // Updates through p_a must still persist to dir_a, never dir_b or memory-only.
    assert_eq!(
        write_container_update(p_a, "slot", Some("A2"), &[("v", b"from-a-v2")], &[]),
        S_OK
    );
    drop(g_none);
    assert_eq!(read_blob(p_b, "slot", "v"), Ok(b"from-b".to_vec()));

    // A new provider allocated while g_b is still top of stack sees dir_b, not dir_a.
    let (u_b2, p_b2) = open_provider(xuid, scid);
    assert_eq!(read_blob(p_b2, "slot", "v"), Ok(b"from-b".to_vec()));
    close_provider_and_user(u_b2, p_b2);
    close_provider_and_user(u_b, p_b);
    drop(g_b);
    close_provider_and_user(u_a, p_a);

    // Fresh reload from dir_a confirms A2 persisted accurately.
    let _g_reload = enter_gamesave_root(Some(dir_a.path().to_path_buf()));
    let (u_r, p_r) = open_provider(xuid, scid);
    assert_eq!(read_blob(p_r, "slot", "v"), Ok(b"from-a-v2".to_vec()));
    close_provider_and_user(u_r, p_r);
}

#[test]
fn concurrent_kernel_contexts_isolate_persistent_and_ephemeral_sessions() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir_a = TestDir::new("ctx-a");
    let dir_b = TestDir::new("ctx-b");
    let scid = "scid-concurrent-ctx";
    let xuid = 0xfeed_face_cafe_babe;

    let make_ctx = |console_dir: Option<PathBuf>, gamesave_dir: Option<PathBuf>| {
        let vfs: std::sync::Arc<dyn nyxia_vfs::TitleVfs> =
            std::sync::Arc::new(nyxia_vfs::LooseDirVfs::open(dir_a.path()).unwrap());
        let mem: std::sync::Arc<dyn nyxia_os::HostMemory> =
            std::sync::Arc::from(nyxia_os::default_memory());
        let clock: std::sync::Arc<dyn nyxia_os::HostClock> =
            std::sync::Arc::from(nyxia_os::default_clock());
        match console_dir {
            Some(cdir) => crate::kernel::KernelContext::with_storage_roots(
                vfs,
                mem,
                clock,
                cdir,
                gamesave_dir,
            ),
            None => crate::kernel::KernelContext::new(vfs, mem, clock),
        }
    };

    // Even if a global fallback root is active, KernelContext::new stays strictly ephemeral.
    let _g_fallback = enter_gamesave_root(Some(dir_b.path().to_path_buf()));
    let ctx_a = make_ctx(
        Some(dir_a.path().join("console")),
        Some(dir_a.path().join("gamesave")),
    );
    let ctx_mem = make_ctx(None, None);

    let t1 = std::thread::spawn(move || {
        let _guard = crate::kernel::KernelContext::enter(&ctx_a);
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p, "slot", Some("CtxA"), &[("v", b"persist-a")], &[]),
            S_OK
        );
        close_provider_and_user(u, p);
    });
    let t2 = std::thread::spawn(move || {
        let _guard = crate::kernel::KernelContext::enter(&ctx_mem);
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p, "slot", Some("Mem"), &[("v", b"ephemeral")], &[]),
            S_OK
        );
        assert_eq!(read_blob(p, "slot", "v"), Ok(b"ephemeral".to_vec()));
        close_provider_and_user(u, p);
    });
    t1.join().unwrap();
    t2.join().unwrap();

    // Ephemeral session must never write to either persistent directory.
    assert!(collect_all_rel_paths(dir_b.path()).is_empty());
    assert_eq!(
        collect_all_rel_paths(&dir_a.path().join("gamesave")).len(),
        2
    );

    // Reload ctx_a fresh and confirm persisted bytes are intact.
    let ctx_a_reload = make_ctx(
        Some(dir_a.path().join("console")),
        Some(dir_a.path().join("gamesave")),
    );
    {
        let _guard = crate::kernel::KernelContext::enter(&ctx_a_reload);
        let (u, p) = open_provider(xuid, scid);
        assert_eq!(read_blob(p, "slot", "v"), Ok(b"persist-a".to_vec()));
        close_provider_and_user(u, p);
    }
}

#[test]
fn corrupt_destination_file_is_replaced_on_commit_while_foreign_is_refused() {
    let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("corrupt-overwrite");
    let scid = "scid-corrupt-overwrite";
    let xuid = 0x2468_1357_2468_1357;
    let key = SaveKey {
        scid: scid.to_string(),
        xuid,
    };

    // Write a corrupt truncated file directly at the container's hashed destination.
    let dest = container_file_path(dir.path(), &key, "slot_corrupt");
    fs::create_dir_all(dest.parent().unwrap()).unwrap();
    fs::write(&dest, b"NXGSAVE1-corrupt-garbage").unwrap();

    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        assert!(list_containers(p).is_empty());
        assert_eq!(
            write_container_update(p, "slot_corrupt", Some("Healed"), &[("v", b"good")], &[]),
            S_OK
        );
        close_provider_and_user(u, p);
    }

    {
        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);
        let containers = list_containers(p);
        assert_eq!(containers.len(), 1);
        assert_eq!(containers[0].display_name, "Healed");
        assert_eq!(read_blob(p, "slot_corrupt", "v"), Ok(b"good".to_vec()));
        close_provider_and_user(u, p);
    }
}
