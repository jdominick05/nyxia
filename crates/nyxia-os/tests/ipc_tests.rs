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
