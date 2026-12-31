//! zlib unpacks into a buffer of the host's own: the destination is live title memory, and other
//! threads may write to it while a request runs.

use super::*;
use std::io::Write;

const LEN: usize = 200_000;
const UNTOUCHED: u8 = 0xEE;

fn packed() -> (Vec<u8>, Vec<u8>) {
    let plain: Vec<u8> = (0..LEN).map(|i| ((i / 7) ^ (i * 5)) as u8).collect();
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(&plain).unwrap();
    (plain, enc.finish().unwrap())
}

/// Raw pointers, since the source may lie inside the destination.
fn unpack(src: *const u8, src_len: usize, dst: *mut u8, dst_len: usize) -> DStorageRequestResult {
    let mut queued = dummy_mem_req(
        DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
        dst as *mut c_void,
        dst_len as u32,
        src as *const c_void,
        src_len as u32,
    );
    execute_request_xbox(&mut queued, &mut DStorageScratch::default())
}

/// Only the checksum at the end is wrong, so every byte is unpacked before the request fails.
#[test]
fn a_failed_request_leaves_the_destination_alone() {
    let (_, mut bytes) = packed();
    *bytes.last_mut().unwrap() ^= 1;
    let mut dst = vec![UNTOUCHED; LEN];
    let res = unpack(bytes.as_ptr(), bytes.len(), dst.as_mut_ptr(), dst.len());
    assert_eq!(
        res,
        DStorageRequestResult::err(E_FAIL, "zlib_decompress_failed", bytes.len() as u64)
    );
    assert!(dst.iter().all(|&b| b == UNTOUCHED));
}

#[test]
fn a_stream_shorter_than_the_destination_leaves_the_rest_alone() {
    let (plain, bytes) = packed();
    let mut dst = vec![UNTOUCHED; LEN + 100];
    let res = unpack(bytes.as_ptr(), bytes.len(), dst.as_mut_ptr(), dst.len());
    assert_eq!(res, DStorageRequestResult::OK);
    assert!(dst[..LEN] == plain[..]);
    assert!(dst[LEN..].iter().all(|&b| b == UNTOUCHED));
}

#[test]
fn an_empty_source_fails() {
    let mut dst = vec![UNTOUCHED; 16];
    let res = unpack(
        std::ptr::NonNull::dangling().as_ptr(),
        0,
        dst.as_mut_ptr(),
        16,
    );
    assert_eq!(
        res,
        DStorageRequestResult::err(E_FAIL, "zlib_decompress_failed", 0)
    );
    assert!(dst.iter().all(|&b| b == UNTOUCHED));
}

/// The packed bytes lie inside the destination, at its start and at its end.
#[test]
fn a_source_inside_the_destination_unpacks() {
    let (plain, bytes) = packed();
    assert!(bytes.len() < LEN);
    for at in [0, LEN - bytes.len()] {
        let mut dst = vec![UNTOUCHED; LEN];
        dst[at..at + bytes.len()].copy_from_slice(&bytes);
        let dst_ptr = dst.as_mut_ptr();
        // SAFETY: `at` lies inside `dst`.
        let src = unsafe { dst_ptr.add(at) };
        let res = unpack(src, bytes.len(), dst_ptr, LEN);
        assert_eq!(res, DStorageRequestResult::OK, "source at {at}");
        assert!(dst == plain, "source at {at}");
    }
}
