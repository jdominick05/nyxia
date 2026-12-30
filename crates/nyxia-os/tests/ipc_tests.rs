//! Integration tests for platform-neutral local same-user IPC (`LocalIpcListener` /
//! `LocalIpcStream`).

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use nyxia_os::test_wait::{BoundedGate, DEFAULT_TIMEOUT, recv_timeout};
use nyxia_os::{
    LocalIpcListener, LocalIpcStream, OsError, UnsupportedLocalIpc, UnsupportedLocalIpcListener,
    UnsupportedLocalIpcStream, bind_local_ipc, connect_local_ipc, read_exact_timeout,
    write_all_timeout,
};

static NEXT_NAME_ID: AtomicU64 = AtomicU64::new(1);

fn unique_channel_name(tag: &str) -> String {
    let seq = NEXT_NAME_ID.fetch_add(1, Ordering::Relaxed);
    format!("nx-{}-{tag}-{seq}", std::process::id())
}

#[test]
fn unsupported_local_ipc_fallback_reports_not_supported() {
    assert!(matches!(
        UnsupportedLocalIpc::bind("nyxia-fallback"),
        Err(OsError::Unsupported(msg)) if msg.contains("not supported")
    ));
    assert!(matches!(
        UnsupportedLocalIpc::connect("nyxia-fallback"),
        Err(OsError::Unsupported(msg)) if msg.contains("not supported")
    ));

    let listener = UnsupportedLocalIpcListener::new();
    assert!(matches!(
        listener.accept(Some(Duration::from_millis(5))),
        Err(OsError::Unsupported(msg)) if msg.contains("not supported")
    ));
    assert!(matches!(
        listener.try_accept(),
        Err(OsError::Unsupported(msg)) if msg.contains("not supported")
    ));
    listener.close();

    let stream = UnsupportedLocalIpcStream::new();
    let mut buf = [0u8; 8];
    assert!(matches!(
        stream.read(&mut buf, Some(Duration::from_millis(5))),
        Err(OsError::Unsupported(msg)) if msg.contains("not supported")
    ));
    assert!(matches!(
        stream.write(&buf, Some(Duration::from_millis(5))),
        Err(OsError::Unsupported(msg)) if msg.contains("not supported")
    ));
    stream.close();
}

#[test]
fn local_ipc_round_trip_and_clean_eof() {
    let name = unique_channel_name("rt");
    let listener: Arc<dyn LocalIpcListener> =
        Arc::from(bind_local_ipc(&name).expect("bind_local_ipc should succeed"));
    assert!(!listener.endpoint().is_empty());

    let (tx, rx) = mpsc::channel();
    let accept_listener = Arc::clone(&listener);
    let server_thread = thread::spawn(move || {
        let accepted = accept_listener
            .accept(Some(DEFAULT_TIMEOUT))
            .expect("accept should succeed")
            .expect("client should connect before timeout");
        let mut req = [0u8; 5];
        read_exact_timeout(accepted.as_ref(), &mut req, DEFAULT_TIMEOUT)
            .expect("server read should succeed");
        assert_eq!(&req, b"hello");
        write_all_timeout(accepted.as_ref(), b"world!", DEFAULT_TIMEOUT)
            .expect("server write should succeed");
        let mut eof_buf = [0u8; 4];
        let eof = accepted
            .read(&mut eof_buf, Some(DEFAULT_TIMEOUT))
            .expect("server read after client drop should return Ok(0)");
        let _ = tx.send(eof);
    });

    let client = connect_local_ipc(&name).expect("connect_local_ipc should succeed");
    write_all_timeout(client.as_ref(), b"hello", DEFAULT_TIMEOUT)
        .expect("client write should succeed");
    let mut resp = [0u8; 6];
    read_exact_timeout(client.as_ref(), &mut resp, DEFAULT_TIMEOUT)
        .expect("client read should succeed");
    assert_eq!(&resp, b"world!");
    drop(client);

    let server_eof = recv_timeout(&rx, DEFAULT_TIMEOUT, "wait for server EOF observation");
    assert_eq!(server_eof, 0);
    server_thread.join().expect("server thread should join");
}

#[test]
fn local_ipc_duplicate_bind_is_rejected() {
    let name = unique_channel_name("dup");
    let first = bind_local_ipc(&name).expect("first bind should succeed");
    let second = bind_local_ipc(&name);
    assert!(
        matches!(second, Err(OsError::Io(_))),
        "binding an already-active local IPC name must fail"
    );
    drop(first);
}

#[test]
fn local_ipc_silent_client_times_out_and_next_client_succeeds() {
    let name = unique_channel_name("silent");
    let listener: Arc<dyn LocalIpcListener> =
        Arc::from(bind_local_ipc(&name).expect("bind_local_ipc should succeed"));
    let first_connected = BoundedGate::new();
    let release_silent = BoundedGate::new();
    let _release_guard = release_silent.release_guard();

    let (tx, rx) = mpsc::channel();
    let server_listener = Arc::clone(&listener);
    let server_thread = thread::spawn(move || {
        // First client connects and says nothing; read must time out promptly.
        let s1 = server_listener
            .accept(Some(DEFAULT_TIMEOUT))
            .expect("accept first client")
            .expect("first client should connect");
        let mut buf = [0u8; 16];
        let err = s1
            .read(&mut buf, Some(Duration::from_millis(80)))
            .expect_err("silent client read must time out");
        assert!(
            matches!(err, OsError::Io(ref io_err) if io_err.kind() == io::ErrorKind::TimedOut),
            "expected TimedOut for silent client, got {err:?}"
        );
        drop(s1);

        // Immediately accept the second client and complete a round-trip.
        let s2 = server_listener
            .accept(Some(DEFAULT_TIMEOUT))
            .expect("accept second client")
            .expect("second client should connect after silent client dropped");
        let mut ping = [0u8; 4];
        read_exact_timeout(s2.as_ref(), &mut ping, DEFAULT_TIMEOUT)
            .expect("second client read should succeed");
        write_all_timeout(s2.as_ref(), &ping, DEFAULT_TIMEOUT)
            .expect("second client echo should succeed");
        let _ = tx.send(ping);
    });

    let silent_name = name.clone();
    let c1_connected = Arc::clone(&first_connected);
    let c1_release = Arc::clone(&release_silent);
    let silent_client_thread = thread::spawn(move || {
        let _silent = connect_local_ipc(&silent_name).expect("silent client should connect");
        c1_connected.release();
        c1_release.wait("hold silent client open until server finishes");
    });

    first_connected.wait("wait for silent client connection");

    // Wait briefly until client 1 is dropped and connect client 2 (retry on Windows WouldBlock
    // while client 1's timeout elapses).
    let deadline = std::time::Instant::now() + DEFAULT_TIMEOUT;
    let client2 = loop {
        match connect_local_ipc(&name) {
            Ok(stream) => break stream,
            Err(OsError::Io(err)) if err.kind() == io::ErrorKind::WouldBlock => {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for silent client slot to clear"
                );
                thread::sleep(Duration::from_millis(15));
            }
            Err(other) => panic!("unexpected connect error for second client: {other:?}"),
        }
    };
    write_all_timeout(client2.as_ref(), b"ping", DEFAULT_TIMEOUT)
        .expect("client 2 write should succeed");
    let mut pong = [0u8; 4];
    read_exact_timeout(client2.as_ref(), &mut pong, DEFAULT_TIMEOUT)
        .expect("client 2 read should succeed");
    assert_eq!(&pong, b"ping");

    let echoed = recv_timeout(&rx, DEFAULT_TIMEOUT, "wait for server second-client echo");
    assert_eq!(&echoed, b"ping");
    release_silent.release();
    server_thread.join().expect("server thread should join");
    silent_client_thread
        .join()
        .expect("silent client thread should join");
}

#[test]
fn local_ipc_second_client_while_first_active() {
    let name = unique_channel_name("second");
    let listener = bind_local_ipc(&name).expect("bind_local_ipc should succeed");
    let client1 = connect_local_ipc(&name).expect("first client should connect");
    let server1 = listener
        .accept(Some(DEFAULT_TIMEOUT))
        .expect("accept first client")
        .expect("first client should be accepted");

    #[cfg(windows)]
    {
        let err = connect_local_ipc(&name)
            .err()
            .expect("Windows single-instance pipe must refuse a second concurrent client");
        assert!(
            matches!(err, OsError::Io(ref io_err) if io_err.kind() == io::ErrorKind::WouldBlock),
            "expected WouldBlock (ERROR_PIPE_BUSY), got {err:?}"
        );
        assert!(
            listener
                .try_accept()
                .expect("try_accept while busy should not error")
                .is_none()
        );
    }

    #[cfg(unix)]
    {
        let client2 = connect_local_ipc(&name).expect("Unix second client queues on socket");
        let server2 = listener
            .accept(Some(DEFAULT_TIMEOUT))
            .expect("accept second queued client")
            .expect("second queued client should be returned");
        write_all_timeout(server2.as_ref(), b"busy", DEFAULT_TIMEOUT)
            .expect("server can reply busy to second Unix client");
        let mut msg = [0u8; 4];
        read_exact_timeout(client2.as_ref(), &mut msg, DEFAULT_TIMEOUT)
            .expect("second Unix client should read busy reply");
        assert_eq!(&msg, b"busy");
        drop(server2);
        drop(client2);
    }

    drop(server1);
    drop(client1);
}

#[test]
fn local_ipc_close_wakes_pending_accept() {
    let name = unique_channel_name("wakeacc");
    let listener: Arc<dyn LocalIpcListener> =
        Arc::from(bind_local_ipc(&name).expect("bind_local_ipc should succeed"));
    let entered = BoundedGate::new();
    let (tx, rx) = mpsc::channel();

    let worker_listener = Arc::clone(&listener);
    let worker_entered = Arc::clone(&entered);
    let handle = thread::spawn(move || {
        worker_entered.release();
        let res = worker_listener.accept(Some(Duration::from_secs(10)));
        let _ = tx.send(res.err());
    });

    entered.wait("wait for accept thread start");
    thread::sleep(Duration::from_millis(25));
    listener.close();

    let err = recv_timeout(
        &rx,
        Duration::from_secs(2),
        "close must wake pending accept",
    )
    .expect("accept after close must return Err");
    assert!(
        matches!(err, OsError::Io(ref io_err) if io_err.kind() == io::ErrorKind::Interrupted),
        "expected Interrupted after listener.close(), got {err:?}"
    );
    handle.join().expect("accept thread should join");
}

#[test]
fn local_ipc_close_wakes_pending_read() {
    let name = unique_channel_name("wakeread");
    let listener = bind_local_ipc(&name).expect("bind_local_ipc should succeed");
    let _client = connect_local_ipc(&name).expect("client should connect");
    let server_stream: Arc<dyn LocalIpcStream> = Arc::from(
        listener
            .accept(Some(DEFAULT_TIMEOUT))
            .expect("accept should succeed")
            .expect("client should connect"),
    );

    let entered = BoundedGate::new();
    let (tx, rx) = mpsc::channel();
    let reader_stream = Arc::clone(&server_stream);
    let reader_entered = Arc::clone(&entered);
    let handle = thread::spawn(move || {
        let mut buf = [0u8; 32];
        reader_entered.release();
        let res = reader_stream.read(&mut buf, Some(Duration::from_secs(10)));
        let _ = tx.send(res);
    });

    entered.wait("wait for read thread start");
    thread::sleep(Duration::from_millis(25));
    server_stream.close();

    let res = recv_timeout(&rx, Duration::from_secs(2), "close must wake pending read");
    assert!(
        matches!(res, Err(OsError::Io(ref io_err)) if io_err.kind() == io::ErrorKind::Interrupted),
        "expected Interrupted after stream.close(), got {res:?}"
    );
    handle.join().expect("read thread should join");
}

#[test]
fn local_ipc_close_concurrent_with_read_never_returns_clean_eof() {
    for iter in 0..32u32 {
        let name = unique_channel_name(&format!("closeread{iter}"));
        let listener = bind_local_ipc(&name).expect("bind_local_ipc should succeed");
        let _client = connect_local_ipc(&name).expect("client should connect");
        let server_stream: Arc<dyn LocalIpcStream> = Arc::from(
            listener
                .accept(Some(DEFAULT_TIMEOUT))
                .expect("accept should succeed")
                .expect("client should connect"),
        );

        let go = BoundedGate::new();
        let (tx, rx) = mpsc::channel();
        let reader_stream = Arc::clone(&server_stream);
        let reader_go = Arc::clone(&go);
        let handle = thread::spawn(move || {
            let mut buf = [0u8; 32];
            reader_go.wait("start concurrent read");
            let res = reader_stream.read(&mut buf, Some(Duration::from_secs(5)));
            let _ = tx.send(res);
        });

        go.release();
        server_stream.close();

        let res = recv_timeout(
            &rx,
            Duration::from_secs(2),
            "concurrent close must wake read",
        );
        assert!(
            matches!(res, Err(OsError::Io(ref io_err)) if io_err.kind() == io::ErrorKind::Interrupted),
            "iteration {iter}: local close must return Interrupted, never clean EOF, got {res:?}"
        );
        handle.join().expect("read thread should join");
    }
}

#[test]
fn local_ipc_peer_disconnect_cleanup_leaves_no_stale_state() {
    let name = unique_channel_name("cleanup");
    let listener: Arc<dyn LocalIpcListener> =
        Arc::from(bind_local_ipc(&name).expect("bind_local_ipc should succeed"));

    // 1. Client 1 connects and disconnects immediately before `accept()` runs.
    let c1 = connect_local_ipc(&name).expect("client 1 should connect");
    drop(c1);

    let (tx, rx) = mpsc::channel();
    let c3_prefix_read = BoundedGate::new();
    let c5_accepted = BoundedGate::new();
    let c5_dropped = BoundedGate::new();
    let _c5_drop_guard = c5_dropped.release_guard();

    let server_listener = Arc::clone(&listener);
    let server_c3_prefix_read = Arc::clone(&c3_prefix_read);
    let server_c5_accepted = Arc::clone(&c5_accepted);
    let server_c5_dropped = Arc::clone(&c5_dropped);
    let server_thread = thread::spawn(move || {
        let _c3_guard = server_c3_prefix_read.release_guard();
        let _c5_acc_guard = server_c5_accepted.release_guard();

        // Recover from client 1's pre-accept disconnect (Windows resets via `ERROR_NO_DATA` +
        // `DisconnectNamedPipe`; Unix returns client 1 and immediately sees EOF) and serve
        // client 2.
        let mut msg = [0u8; 4];
        loop {
            let s = server_listener
                .accept(Some(DEFAULT_TIMEOUT))
                .expect("accept should recover from pre-accept disconnect")
                .expect("client 2 should connect");
            match read_exact_timeout(s.as_ref(), &mut msg, DEFAULT_TIMEOUT) {
                Ok(()) => {
                    assert_eq!(&msg, b"next");
                    write_all_timeout(s.as_ref(), b"ok!!", DEFAULT_TIMEOUT)
                        .expect("reply to client 2");
                    drop(s);
                    break;
                }
                Err(OsError::Io(ref err)) if err.kind() == io::ErrorKind::UnexpectedEof => {
                    drop(s);
                }
                Err(other) => {
                    panic!("unexpected read error after pre-accept disconnect: {other:?}")
                }
            }
        }

        // 2. Read only 2 bytes of client 3's payload and drop the stream; client 4 must not see
        //    any leftover unread bytes.
        let s3 = server_listener
            .accept(Some(DEFAULT_TIMEOUT))
            .expect("accept client 3")
            .expect("client 3 should connect");
        let mut head = [0u8; 2];
        read_exact_timeout(s3.as_ref(), &mut head, DEFAULT_TIMEOUT)
            .expect("read prefix from client 3");
        assert_eq!(&head, b"st");
        server_c3_prefix_read.release();
        drop(s3);

        let s4 = server_listener
            .accept(Some(DEFAULT_TIMEOUT))
            .expect("accept client 4")
            .expect("client 4 should connect");
        let mut clean = [0u8; 4];
        read_exact_timeout(s4.as_ref(), &mut clean, DEFAULT_TIMEOUT).expect("read from client 4");
        assert_eq!(&clean, b"good");
        write_all_timeout(s4.as_ref(), b"good", DEFAULT_TIMEOUT).expect("echo to client 4");
        drop(s4);

        // 3. Client 5 closes after accept and before the server writes; write must report
        //    BrokenPipe and client 6 must still round-trip cleanly.
        let s5 = server_listener
            .accept(Some(DEFAULT_TIMEOUT))
            .expect("accept client 5")
            .expect("client 5 should connect");
        server_c5_accepted.release();
        server_c5_dropped.wait("wait for client 5 to close before writing");
        let write_err = s5
            .write(b"late", Some(DEFAULT_TIMEOUT))
            .expect_err("write to closed peer must fail");
        assert!(
            matches!(write_err, OsError::Io(ref e) if e.kind() == io::ErrorKind::BrokenPipe),
            "expected BrokenPipe when writing after peer closed, got {write_err:?}"
        );
        drop(s5);

        let s6 = server_listener
            .accept(Some(DEFAULT_TIMEOUT))
            .expect("accept client 6")
            .expect("client 6 should connect after BrokenPipe");
        let mut final_msg = [0u8; 4];
        read_exact_timeout(s6.as_ref(), &mut final_msg, DEFAULT_TIMEOUT)
            .expect("read from client 6");
        write_all_timeout(s6.as_ref(), &final_msg, DEFAULT_TIMEOUT).expect("echo to client 6");
        let _ = tx.send(final_msg);
    });

    let connect_retry = |chan: &str| {
        let deadline = std::time::Instant::now() + DEFAULT_TIMEOUT;
        loop {
            match connect_local_ipc(chan) {
                Ok(stream) => return stream,
                Err(OsError::Io(ref err)) if err.kind() == io::ErrorKind::WouldBlock => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "timed out waiting for local IPC slot"
                    );
                    thread::sleep(Duration::from_millis(5));
                }
                Err(other) => panic!("unexpected connect error: {other:?}"),
            }
        }
    };

    let c2 = connect_retry(&name);
    write_all_timeout(c2.as_ref(), b"next", DEFAULT_TIMEOUT).expect("client 2 write");
    let mut c2_reply = [0u8; 4];
    read_exact_timeout(c2.as_ref(), &mut c2_reply, DEFAULT_TIMEOUT).expect("client 2 read");
    assert_eq!(&c2_reply, b"ok!!");
    drop(c2);

    let c3 = connect_retry(&name);
    write_all_timeout(c3.as_ref(), b"stale-garbage", DEFAULT_TIMEOUT).expect("client 3 write");
    c3_prefix_read.wait("wait for server to read prefix from client 3");
    drop(c3);

    let c4 = connect_retry(&name);
    write_all_timeout(c4.as_ref(), b"good", DEFAULT_TIMEOUT).expect("client 4 write");
    let mut c4_reply = [0u8; 4];
    read_exact_timeout(c4.as_ref(), &mut c4_reply, DEFAULT_TIMEOUT).expect("client 4 read");
    assert_eq!(&c4_reply, b"good");
    drop(c4);

    let c5 = connect_retry(&name);
    c5_accepted.wait("wait for server to accept client 5");
    drop(c5);
    c5_dropped.release();

    let c6 = connect_retry(&name);
    write_all_timeout(c6.as_ref(), b"done", DEFAULT_TIMEOUT).expect("client 6 write");
    let mut c6_reply = [0u8; 4];
    read_exact_timeout(c6.as_ref(), &mut c6_reply, DEFAULT_TIMEOUT).expect("client 6 read");
    assert_eq!(&c6_reply, b"done");
    drop(c6);

    let echoed = recv_timeout(&rx, DEFAULT_TIMEOUT, "wait for client 6 server echo");
    assert_eq!(&echoed, b"done");
    server_thread.join().expect("server thread should join");
}

#[cfg(unix)]
#[test]
fn unix_ipc_enforces_0700_dir_and_0600_socket_and_removes_on_drop() {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    let name = unique_channel_name("perms");
    let listener = bind_local_ipc(&name).expect("bind_local_ipc should succeed");
    let sock_path = PathBuf::from(listener.endpoint());
    let dir_path = sock_path
        .parent()
        .expect("Unix socket path must have a parent directory");

    let dir_meta = fs::symlink_metadata(dir_path).expect("stat socket directory");
    assert!(dir_meta.is_dir());
    assert!(!dir_meta.file_type().is_symlink());
    assert_eq!(dir_meta.permissions().mode() & 0o777, 0o700);

    let sock_meta = fs::symlink_metadata(&sock_path).expect("stat socket file");
    assert!(!sock_meta.file_type().is_symlink());
    assert_eq!(sock_meta.permissions().mode() & 0o777, 0o600);

    drop(listener);
    assert!(
        !sock_path.exists(),
        "dropping UnixLocalIpcListener must unlink the socket file"
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn unix_ipc_close_removes_socket_before_drop_refuses_clients_and_allows_rebind() {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    struct LockCleanup(PathBuf);
    impl Drop for LockCleanup {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    let name = unique_channel_name("closeunlink");
    let listener1 = bind_local_ipc(&name).expect("first bind_local_ipc should succeed");
    let sock_path = PathBuf::from(listener1.endpoint());
    let lock_path = sock_path.with_extension("lock");
    let _cleanup_lock = LockCleanup(lock_path.clone());

    let lock_meta = fs::symlink_metadata(&lock_path).expect("stat sibling lock file");
    assert!(!lock_meta.file_type().is_symlink());
    assert!(lock_meta.file_type().is_file());
    assert_eq!(lock_meta.permissions().mode() & 0o777, 0o600);

    // Close without dropping (matching a detached worker still holding `Arc<dyn LocalIpcListener>`).
    listener1.close();
    assert!(
        !sock_path.exists(),
        "close() must remove the Unix socket file before Drop"
    );
    let connect_err = connect_local_ipc(&name)
        .err()
        .expect("new client must be refused immediately after close()");
    assert!(
        matches!(connect_err, OsError::Io(ref err) if err.kind() == io::ErrorKind::NotFound),
        "expected NotFound after close(), got {connect_err:?}"
    );

    // A new session can take the name immediately, and later closing/dropping the old listener
    // must leave the new socket intact.
    let listener2 = bind_local_ipc(&name)
        .expect("new session should bind immediately after previous listener closed");
    listener1.close();
    drop(listener1);

    assert!(
        sock_path.exists(),
        "dropping the closed first listener must not remove the second listener's socket"
    );
    let client = connect_local_ipc(&name).expect("client should connect to replacement listener");
    let server = listener2
        .accept(Some(DEFAULT_TIMEOUT))
        .expect("replacement listener accept")
        .expect("client should be accepted");
    write_all_timeout(client.as_ref(), b"ping", DEFAULT_TIMEOUT).expect("client write");
    let mut buf = [0u8; 4];
    read_exact_timeout(server.as_ref(), &mut buf, DEFAULT_TIMEOUT).expect("server read");
    assert_eq!(&buf, b"ping");

    drop(server);
    drop(client);
    drop(listener2);
    assert!(
        !sock_path.exists(),
        "dropping the replacement listener must remove its own socket"
    );
}
