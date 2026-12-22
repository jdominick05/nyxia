use std::ffi::c_void;
use std::ptr;

use nyxia_hle::audio_dsp::{
    AcpHalObject, win64_acp_hal_allocate_shape_contexts, win64_acp_hal_create,
    win64_acp_hal_release_shape_contexts, win64_apu_alloc, win64_apu_create_heap, win64_apu_free,
    win64_apu_is_virtual_address_valid, win64_apu_map_apu_address, win64_apu_map_virtual_address,
    win64_xapu_connect, win64_xapu_dequeue_result, win64_xapu_disconnect,
    win64_xapu_enqueue_command, win64_xapu_get_result_count, win64_xdsp_activate,
    win64_xdsp_connect_with_max_stream_limit, win64_xdsp_deactivate, win64_xdsp_disconnect,
    win64_xdsp_submit_command,
};
use nyxia_hle::dstorage::E_NOTIMPL;
use nyxia_hle::gdk::S_OK;
use nyxia_hle::kernel::get_last_error;
use nyxia_hle::media::{
    win64_mf_create_attributes, win64_mf_create_media_type,
    win64_mf_create_source_reader_from_media_source, win64_mf_create_source_resolver,
    win64_mf_get_system_time, win64_mf_shutdown, win64_mf_startup,
};
use nyxia_hle::pe::{
    IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE,
};
use nyxia_hle::winhttp::{
    ERROR_WINHTTP_CANNOT_CONNECT, ERROR_WINHTTP_UNRECOGNIZED_SCHEME, INTERNET_SCHEME_HTTP,
    INTERNET_SCHEME_HTTPS, UrlComponentsW, WINHTTP_INVALID_STATUS_CALLBACK,
    win64_winhttp_add_request_headers, win64_winhttp_close_handle, win64_winhttp_connect,
    win64_winhttp_crack_url, win64_winhttp_open, win64_winhttp_open_request,
    win64_winhttp_query_data_available, win64_winhttp_query_headers, win64_winhttp_read_data,
    win64_winhttp_receive_response, win64_winhttp_send_request, win64_winhttp_set_option,
    win64_winhttp_set_status_callback, win64_winhttp_set_timeouts, win64_winhttp_write_data,
};
use nyxia_hle::winsock::{
    FdSet, INADDR_NONE, INVALID_SOCKET, SOCKET_ERROR, WSAEFAULT, WSAENETUNREACH, WSAENOTSOCK,
    WSAHOST_NOT_FOUND, WSAVERNOTSUPPORTED, WsaData, win64_accept, win64_closesocket, win64_connect,
    win64_getaddrinfo, win64_gethostbyname, win64_gethostname, win64_htonl, win64_htons,
    win64_inet_addr, win64_ntohl, win64_ntohs, win64_socket, win64_wsa_cleanup,
    win64_wsa_fd_is_set, win64_wsa_get_last_error, win64_wsa_set_last_error, win64_wsa_startup,
};
use nyxia_hle::{
    ExportRegistry, LoadOptions, PeLoader, SymbolAuditStatus, audit_pe_imports,
    register_kernel_exports,
};
use nyxia_os::default_memory;

const ERROR_INVALID_HANDLE: u32 = 6;

#[derive(Clone)]
enum TestImport<'a> {
    Name(&'a str),
    Ordinal(u16),
}

fn build_pe32_plus_with_imports(imports: &[(&str, &[TestImport<'_>])]) -> Vec<u8> {
    let sec_rva: u32 = 0x1000;
    let sec_file_off: usize = 0x200;
    let mut sec = Vec::<u8>::new();

    let write_u16 = |buf: &mut Vec<u8>, off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };
    let write_u32 = |buf: &mut Vec<u8>, off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let write_u64 = |buf: &mut Vec<u8>, off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };

    let mut import_dir_rva = 0u32;
    let mut import_dir_size = 0u32;
    if !imports.is_empty() {
        import_dir_rva = sec_rva;
        let desc_count = imports.len() + 1;
        let desc_bytes = desc_count * 20;
        sec.resize(desc_bytes, 0);
        import_dir_size = desc_bytes as u32;

        for (idx, (dll_name, syms)) in imports.iter().enumerate() {
            let dll_name_rva = sec_rva + sec.len() as u32;
            sec.extend_from_slice(dll_name.as_bytes());
            sec.push(0);
            while !sec.len().is_multiple_of(8) {
                sec.push(0);
            }

            let int_off = sec.len();
            let int_rva = sec_rva + int_off as u32;
            sec.resize(int_off + (syms.len() + 1) * 8, 0);

            let iat_off = sec.len();
            let iat_rva = sec_rva + iat_off as u32;
            sec.resize(iat_off + (syms.len() + 1) * 8, 0);

            for (s_idx, sym) in syms.iter().enumerate() {
                let thunk_val: u64 = match sym {
                    TestImport::Ordinal(ord) => (1u64 << 63) | u64::from(*ord),
                    TestImport::Name(name) => {
                        let hint_rva = sec_rva + sec.len() as u32;
                        sec.extend_from_slice(&0u16.to_le_bytes());
                        sec.extend_from_slice(name.as_bytes());
                        sec.push(0);
                        if !sec.len().is_multiple_of(2) {
                            sec.push(0);
                        }
                        u64::from(hint_rva)
                    }
                };
                write_u64(&mut sec, int_off + s_idx * 8, thunk_val);
                write_u64(&mut sec, iat_off + s_idx * 8, thunk_val);
            }

            let desc_off = idx * 20;
            write_u32(&mut sec, desc_off, int_rva);
            write_u32(&mut sec, desc_off + 12, dll_name_rva);
            write_u32(&mut sec, desc_off + 16, iat_rva);
        }
    }

    let sec_file_size = sec.len().max(0x200).next_multiple_of(0x200);
    sec.resize(sec_file_size, 0);

    let total_size = sec_file_off + sec_file_size;
    let mut pe = vec![0u8; total_size];
    pe[0..2].copy_from_slice(b"MZ");
    let pe_off: usize = 0x80;
    write_u32(&mut pe, 0x3C, pe_off as u32);
    pe[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");

    let coff = pe_off + 4;
    write_u16(&mut pe, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut pe, coff + 2, 1);
    write_u16(&mut pe, coff + 16, 0xF0);
    write_u16(&mut pe, coff + 18, 0x0022);

    let opt = coff + 20;
    write_u16(&mut pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u64(&mut pe, opt + 24, 0x0001_4000_0000);
    write_u32(&mut pe, opt + 32, 0x1000);
    write_u32(&mut pe, opt + 36, 0x200);
    write_u32(
        &mut pe,
        opt + 56,
        sec_rva + sec_file_size.next_multiple_of(0x1000) as u32,
    );
    write_u32(&mut pe, opt + 60, sec_file_off as u32);
    write_u32(&mut pe, opt + 108, 16);

    let dd = opt + 112;
    if import_dir_rva != 0 {
        write_u32(
            &mut pe,
            dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8,
            import_dir_rva,
        );
        write_u32(
            &mut pe,
            dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4,
            import_dir_size,
        );
    }

    let sec_hdr = opt + 0xF0;
    pe[sec_hdr..sec_hdr + 8].copy_from_slice(b".rdata\0\0");
    write_u32(&mut pe, sec_hdr + 8, sec_file_size as u32);
    write_u32(&mut pe, sec_hdr + 12, sec_rva);
    write_u32(&mut pe, sec_hdr + 16, sec_file_size as u32);
    write_u32(&mut pe, sec_hdr + 20, sec_file_off as u32);
    write_u32(
        &mut pe,
        sec_hdr + 36,
        IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    );

    pe[sec_file_off..sec_file_off + sec_file_size].copy_from_slice(&sec);
    pe
}

fn to_utf16_z(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn from_utf16_buf(buf: &[u16], len: u32) -> String {
    String::from_utf16(&buf[..len as usize]).unwrap()
}

#[test]
fn pe32_plus_audit_and_loader_resolve_winsock_ordinals_winhttp_media_and_dsp() {
    let ws2_ordinals: [u16; 28] = [
        1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 52, 57, 111,
        112, 115, 116, 151,
    ];
    let mut ws2_syms: Vec<TestImport<'_>> = ws2_ordinals
        .iter()
        .map(|&o| TestImport::Ordinal(o))
        .collect();
    ws2_syms.extend([
        TestImport::Name("WSAStartup"),
        TestImport::Name("WSAGetLastError"),
        TestImport::Name("htons"),
        TestImport::Name("inet_addr"),
        TestImport::Name("getaddrinfo"),
        TestImport::Name("freeaddrinfo"),
    ]);

    let winhttp_syms = [
        TestImport::Name("WinHttpOpen"),
        TestImport::Name("WinHttpConnect"),
        TestImport::Name("WinHttpOpenRequest"),
        TestImport::Name("WinHttpAddRequestHeaders"),
        TestImport::Name("WinHttpSendRequest"),
        TestImport::Name("WinHttpReceiveResponse"),
        TestImport::Name("WinHttpQueryHeaders"),
        TestImport::Name("WinHttpQueryDataAvailable"),
        TestImport::Name("WinHttpReadData"),
        TestImport::Name("WinHttpWriteData"),
        TestImport::Name("WinHttpSetOption"),
        TestImport::Name("WinHttpSetStatusCallback"),
        TestImport::Name("WinHttpSetTimeouts"),
        TestImport::Name("WinHttpCrackUrl"),
        TestImport::Name("WinHttpCloseHandle"),
    ];

    let mfplat_syms = [
        TestImport::Name("MFStartup"),
        TestImport::Name("MFShutdown"),
        TestImport::Name("MFGetSystemTime"),
        TestImport::Name("MFCreateAttributes"),
        TestImport::Name("MFCreateMediaType"),
        TestImport::Name("MFCreateSourceResolver"),
    ];
    let mfreadwrite_syms = [TestImport::Name("MFCreateSourceReaderFromMediaSource")];

    let acphal_syms = [
        TestImport::Name("ApuCreateHeap"),
        TestImport::Name("ApuAlloc"),
        TestImport::Name("ApuFree"),
        TestImport::Name("ApuIsVirtualAddressValid"),
        TestImport::Name("ApuMapVirtualAddress"),
        TestImport::Name("ApuMapApuAddress"),
        TestImport::Name("AcpHalCreate"),
        TestImport::Name("AcpHalAllocateShapeContexts"),
        TestImport::Name("AcpHalReleaseShapeContexts"),
    ];
    let xapu_syms = [
        TestImport::Name("XApuConnect"),
        TestImport::Name("XApuDisconnect"),
        TestImport::Name("XApuEnqueueCommand"),
        TestImport::Name("XApuDequeueResult"),
        TestImport::Name("XApuGetResultCount"),
    ];
    let chad_syms = [
        TestImport::Name("XDspConnectWithMaximumStreamLimit"),
        TestImport::Name("XDspDisconnect"),
        TestImport::Name("XDspActivate"),
        TestImport::Name("XDspDeactivate"),
        TestImport::Name("XDspSubmitCommand"),
    ];

    let pe_bytes = build_pe32_plus_with_imports(&[
        ("WS2_32.dll", &ws2_syms),
        ("WINHTTP.dll", &winhttp_syms),
        ("MFPlat.DLL", &mfplat_syms),
        ("MFReadWrite.dll", &mfreadwrite_syms),
        ("acphal.dll", &acphal_syms),
        ("xapu.dll", &xapu_syms),
        ("chad.dll", &chad_syms),
    ]);

    let audit = audit_pe_imports(&pe_bytes).expect("PE audit should succeed");
    assert_eq!(audit.missing_count, 0, "{}", audit.format_report());
    assert_eq!(audit.resolved_count, audit.total_imports);
    for dll in &audit.dlls {
        for sym in &dll.symbols {
            assert!(
                matches!(sym.status, SymbolAuditStatus::ResolvedHle { .. }),
                "expected ResolvedHle for {}::{}",
                dll.dll_name,
                sym.symbol
            );
        }
    }

    let mut reg = ExportRegistry::new();
    register_kernel_exports(&mut reg);
    let loaded = PeLoader::load_bytes(
        &pe_bytes,
        default_memory().into(),
        &reg,
        LoadOptions::default(),
    )
    .expect("PeLoader should resolve all imports including ws2_32 ordinals");
    assert!(loaded.base() != 0);
}

#[test]
fn winsock2_offline_safe_helpers_and_honest_failures() {
    unsafe {
        assert_eq!(win64_wsa_startup(0x0202, ptr::null_mut()), WSAEFAULT);

        let mut data = WsaData::default();
        assert_eq!(win64_wsa_startup(0x0000, &mut data), WSAVERNOTSUPPORTED);
        assert_eq!(win64_wsa_startup(0x0909, &mut data), 0);
        assert_eq!(data.w_version, 0x0202);
        assert_eq!(win64_wsa_cleanup(), 0);
        assert_eq!(win64_wsa_startup(0x0202, &mut data), 0);
        assert_eq!(data.w_version, 0x0202);
        assert_eq!(data.w_high_version, 0x0202);
        assert_eq!(win64_wsa_get_last_error(), 0);

        win64_wsa_set_last_error(12345);
        assert_eq!(win64_wsa_get_last_error(), 12345);

        assert_eq!(win64_htons(0x1234), 0x1234u16.to_be());
        assert_eq!(win64_ntohs(0x1234u16.to_be()), 0x1234);
        assert_eq!(win64_htonl(0x1234_5678), 0x1234_5678u32.to_be());
        assert_eq!(win64_ntohl(0x1234_5678u32.to_be()), 0x1234_5678);

        assert_eq!(
            win64_inet_addr(b"127.0.0.1\0".as_ptr()),
            u32::from_ne_bytes([127, 0, 0, 1])
        );
        assert_eq!(win64_inet_addr(b"999.0.0.1\0".as_ptr()), INADDR_NONE);
        assert_eq!(win64_inet_addr(ptr::null()), INADDR_NONE);

        let mut small = [0u8; 4];
        assert_eq!(win64_gethostname(small.as_mut_ptr(), 4), SOCKET_ERROR);
        assert_eq!(win64_wsa_get_last_error(), WSAEFAULT);

        let mut host = [0u8; 32];
        assert_eq!(win64_gethostname(host.as_mut_ptr(), 32), 0);
        let nul = host.iter().position(|&b| b == 0).unwrap();
        assert_eq!(&host[..nul], b"nyxia-host");

        let mut fds = FdSet::default();
        fds.fd_count = 2;
        fds.fd_array[0] = 0x100;
        fds.fd_array[1] = 0x200;
        assert_eq!(win64_wsa_fd_is_set(0x100, &fds), 1);
        assert_eq!(win64_wsa_fd_is_set(0x200, &fds), 1);
        assert_eq!(win64_wsa_fd_is_set(0x300, &fds), 0);
        assert_eq!(win64_wsa_fd_is_set(0x100, ptr::null()), 0);

        // Honest offline failures
        assert_eq!(win64_socket(2, 1, 6), INVALID_SOCKET);
        assert_eq!(win64_wsa_get_last_error(), WSAENETUNREACH);
        assert_eq!(win64_connect(1, ptr::null(), 0), SOCKET_ERROR);
        assert_eq!(win64_wsa_get_last_error(), WSAENETUNREACH);
        assert_eq!(
            win64_accept(1, ptr::null_mut(), ptr::null_mut()),
            INVALID_SOCKET
        );
        assert_eq!(win64_wsa_get_last_error(), WSAENOTSOCK);
        assert_eq!(win64_closesocket(1), SOCKET_ERROR);
        assert_eq!(win64_wsa_get_last_error(), WSAENOTSOCK);
        assert!(win64_gethostbyname(b"example.com\0".as_ptr()).is_null());
        assert_eq!(win64_wsa_get_last_error(), WSAHOST_NOT_FOUND);
        let mut res: *mut c_void = 0x1234usize as *mut c_void;
        assert_eq!(
            win64_getaddrinfo(
                b"example.com\0".as_ptr(),
                ptr::null(),
                ptr::null(),
                &mut res,
            ),
            WSAHOST_NOT_FOUND
        );
        assert!(res.is_null());

        assert_eq!(win64_wsa_cleanup(), 0);
    }
}

#[test]
fn winhttp_lifecycle_crack_url_and_offline_failures() {
    unsafe {
        let agent = to_utf16_z("NyxiaTest/1.0");
        let host = to_utf16_z("example.com");
        let verb = to_utf16_z("GET");
        let path = to_utf16_z("/api/status");
        let hdr = to_utf16_z("Accept: application/json\r\n");

        let h_sess = win64_winhttp_open(agent.as_ptr(), 0, ptr::null(), ptr::null(), 0);
        assert_ne!(h_sess, 0);

        let h_conn = win64_winhttp_connect(h_sess, host.as_ptr(), 443, 0);
        assert_ne!(h_conn, 0);

        let h_req = win64_winhttp_open_request(
            h_conn,
            verb.as_ptr(),
            path.as_ptr(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
        );
        assert_ne!(h_req, 0);

        assert_eq!(
            win64_winhttp_add_request_headers(h_req, hdr.as_ptr(), u32::MAX, 0),
            1
        );
        assert_eq!(
            win64_winhttp_add_request_headers(h_req, hdr.as_ptr(), 0, 0),
            1
        );
        assert_eq!(
            win64_winhttp_add_request_headers(h_req, hdr.as_ptr(), u32::MAX - 1, 0),
            0
        );
        assert_eq!(win64_winhttp_set_timeouts(h_req, 1000, 2000, 3000, 4000), 1);
        assert_eq!(win64_winhttp_set_option(h_req, 1, ptr::null(), 0), 1);
        assert_eq!(
            win64_winhttp_set_status_callback(h_req, 0xDEAD_BEEF, 0, 0),
            0
        );
        assert_eq!(
            win64_winhttp_set_status_callback(h_req, 0, 0, 0),
            0xDEAD_BEEF
        );

        // Honest offline failures on network I/O
        assert_eq!(
            win64_winhttp_send_request(h_req, ptr::null(), 0, ptr::null(), 0, 0, 0),
            0
        );
        assert_eq!(get_last_error(), ERROR_WINHTTP_CANNOT_CONNECT);
        assert_eq!(win64_winhttp_receive_response(h_req, ptr::null_mut()), 0);
        assert_eq!(get_last_error(), ERROR_WINHTTP_CANNOT_CONNECT);
        assert_eq!(
            win64_winhttp_query_headers(
                h_req,
                0,
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            0
        );
        assert_eq!(get_last_error(), ERROR_WINHTTP_CANNOT_CONNECT);
        let mut avail = 99u32;
        assert_eq!(win64_winhttp_query_data_available(h_req, &mut avail), 0);
        assert_eq!(avail, 0);
        assert_eq!(get_last_error(), ERROR_WINHTTP_CANNOT_CONNECT);
        let mut read = 99u32;
        assert_eq!(
            win64_winhttp_read_data(h_req, ptr::null_mut(), 16, &mut read),
            0
        );
        assert_eq!(read, 0);
        let mut written = 99u32;
        assert_eq!(
            win64_winhttp_write_data(h_req, ptr::null(), 16, &mut written),
            0
        );
        assert_eq!(written, 0);

        assert_eq!(win64_winhttp_close_handle(h_req), 1);
        assert_eq!(win64_winhttp_close_handle(h_req), 0);
        assert_eq!(get_last_error(), ERROR_INVALID_HANDLE);
        assert_eq!(win64_winhttp_close_handle(h_conn), 1);
        assert_eq!(win64_winhttp_close_handle(h_sess), 1);
        assert_eq!(
            win64_winhttp_set_status_callback(h_sess, 0, 0, 0),
            WINHTTP_INVALID_STATUS_CALLBACK
        );

        // WinHttpCrackUrl: buffer-copy mode
        let url = to_utf16_z("https://api.example.com:8443/v1/items?page=2");
        let mut scheme_buf = [0u16; 16];
        let mut host_buf = [0u16; 64];
        let mut path_buf = [0u16; 64];
        let mut extra_buf = [0u16; 64];
        let mut comps = UrlComponentsW {
            lpsz_scheme: scheme_buf.as_mut_ptr(),
            dw_scheme_length: scheme_buf.len() as u32,
            lpsz_host_name: host_buf.as_mut_ptr(),
            dw_host_name_length: host_buf.len() as u32,
            lpsz_url_path: path_buf.as_mut_ptr(),
            dw_url_path_length: path_buf.len() as u32,
            lpsz_extra_info: extra_buf.as_mut_ptr(),
            dw_extra_info_length: extra_buf.len() as u32,
            ..Default::default()
        };
        assert_eq!(win64_winhttp_crack_url(url.as_ptr(), 0, 0, &mut comps), 1);
        assert_eq!(comps.n_scheme, INTERNET_SCHEME_HTTPS);
        assert_eq!(comps.n_port, 8443);
        assert_eq!(from_utf16_buf(&scheme_buf, comps.dw_scheme_length), "https");
        assert_eq!(
            from_utf16_buf(&host_buf, comps.dw_host_name_length),
            "api.example.com"
        );
        assert_eq!(
            from_utf16_buf(&path_buf, comps.dw_url_path_length),
            "/v1/items"
        );
        assert_eq!(
            from_utf16_buf(&extra_buf, comps.dw_extra_info_length),
            "?page=2"
        );

        // WinHttpCrackUrl: zero-copy pointer mode + default HTTP port
        let url_http = to_utf16_z("http://localhost/health");
        let mut zc = UrlComponentsW {
            dw_host_name_length: 1,
            dw_url_path_length: 1,
            ..Default::default()
        };
        assert_eq!(win64_winhttp_crack_url(url_http.as_ptr(), 0, 0, &mut zc), 1);
        assert_eq!(zc.n_scheme, INTERNET_SCHEME_HTTP);
        assert_eq!(zc.n_port, 80);
        let zc_host =
            std::slice::from_raw_parts(zc.lpsz_host_name, zc.dw_host_name_length as usize);
        assert_eq!(String::from_utf16(zc_host).unwrap(), "localhost");
        let zc_path = std::slice::from_raw_parts(zc.lpsz_url_path, zc.dw_url_path_length as usize);
        assert_eq!(String::from_utf16(zc_path).unwrap(), "/health");

        // WinHttpCrackUrl: path-only caller gets query folded into lpsz_url_path
        let url_q = to_utf16_z("https://example.com/search?q=1");
        let mut q_comps = UrlComponentsW {
            dw_url_path_length: 1,
            ..Default::default()
        };
        assert_eq!(
            win64_winhttp_crack_url(url_q.as_ptr(), 0, 0, &mut q_comps),
            1
        );
        let q_path =
            std::slice::from_raw_parts(q_comps.lpsz_url_path, q_comps.dw_url_path_length as usize);
        assert_eq!(String::from_utf16(q_path).unwrap(), "/search?q=1");

        // WinHttpCrackUrl: unrecognized scheme fails with ERROR_WINHTTP_UNRECOGNIZED_SCHEME
        let url_ftp = to_utf16_z("ftp://example.com/file");
        let mut ftp_comps = UrlComponentsW::default();
        assert_eq!(
            win64_winhttp_crack_url(url_ftp.as_ptr(), 0, 0, &mut ftp_comps),
            0
        );
        assert_eq!(get_last_error(), ERROR_WINHTTP_UNRECOGNIZED_SCHEME);
    }
}

#[test]
fn media_foundation_lifecycle_and_honest_notimpl() {
    unsafe {
        assert_eq!(win64_mf_startup(0x0002_0070, 0), S_OK);
        let t0 = win64_mf_get_system_time();
        let t1 = win64_mf_get_system_time();
        assert!(t1 >= t0);
        assert_eq!(win64_mf_shutdown(), S_OK);

        let mut out: *mut c_void = 0x1234usize as *mut c_void;
        assert_eq!(win64_mf_create_attributes(&mut out, 4), E_NOTIMPL);
        assert!(out.is_null());

        out = 0x1234usize as *mut c_void;
        assert_eq!(win64_mf_create_media_type(&mut out), E_NOTIMPL);
        assert!(out.is_null());

        out = 0x1234usize as *mut c_void;
        assert_eq!(win64_mf_create_source_resolver(&mut out), E_NOTIMPL);
        assert!(out.is_null());

        out = 0x1234usize as *mut c_void;
        assert_eq!(
            win64_mf_create_source_reader_from_media_source(
                ptr::null_mut(),
                ptr::null_mut(),
                &mut out,
            ),
            E_NOTIMPL
        );
        assert!(out.is_null());
    }
}

#[test]
fn audio_dsp_apu_heap_and_honest_notimpl() {
    unsafe {
        assert_eq!(win64_apu_create_heap(64 * 1024, 16 * 1024), S_OK);

        let mut virt: *mut c_void = ptr::null_mut();
        let mut apu_addr: u32 = 0;
        assert_eq!(
            win64_apu_alloc(&mut virt, &mut apu_addr, 4096, 256, 0),
            S_OK
        );
        assert!(!virt.is_null());
        assert_eq!((virt as usize) % 256, 0);
        assert_ne!(apu_addr, 0);

        assert_eq!(win64_apu_is_virtual_address_valid(virt, 4096), 1);
        assert_eq!(
            win64_apu_is_virtual_address_valid((virt as usize + 128) as *const c_void, 512),
            1
        );
        assert_eq!(win64_apu_is_virtual_address_valid(virt, 8192), 0);

        assert_eq!(win64_apu_map_virtual_address(virt), apu_addr);
        assert_eq!(
            win64_apu_map_virtual_address((virt as usize + 64) as *const c_void),
            apu_addr + 64
        );
        assert_eq!(win64_apu_map_apu_address(apu_addr), virt);
        assert_eq!(
            win64_apu_map_apu_address(apu_addr + 64),
            (virt as usize + 64) as *mut c_void
        );

        assert_eq!(win64_apu_free(virt), S_OK);
        assert_eq!(win64_apu_is_virtual_address_valid(virt, 4096), 0);
        assert_eq!(win64_apu_map_virtual_address(virt), 0);
        assert!(win64_apu_map_apu_address(apu_addr).is_null());

        // Clean-room IAcpHal lifecycle for AcpHalCreate; clean-room silent-DSP
        // session lifecycle for CHAD DSP; clean-room validation for ACP shape
        // contexts and XAPU session lifecycle.
        let mut out: *mut c_void = 0x1234usize as *mut c_void;
        assert_eq!(win64_acp_hal_create(&mut out), S_OK);
        assert!(!out.is_null());
        let acp_vtbl = &*(*out.cast::<AcpHalObject>()).lp_vtbl;
        assert_eq!((acp_vtbl.release)(out), 0);
        assert_eq!(
            win64_acp_hal_allocate_shape_contexts(ptr::null_mut()),
            nyxia_hle::gdk::E_POINTER
        );
        assert_eq!(
            win64_acp_hal_release_shape_contexts(ptr::null_mut()),
            nyxia_hle::gdk::E_POINTER
        );

        let base_sentinel = 0x1000usize as *mut c_void;
        out = 0x1234usize as *mut c_void;
        assert_eq!(
            win64_xapu_connect(ptr::null(), ptr::null_mut(), &mut out),
            S_OK
        );
        assert!(!out.is_null());
        assert_eq!(
            win64_xapu_enqueue_command(out, ptr::null()),
            nyxia_hle::gdk::E_POINTER
        );
        assert_eq!(
            win64_xapu_enqueue_command(out, base_sentinel),
            nyxia_hle::gdk::E_INVALIDARG
        );
        assert_eq!(
            win64_xapu_dequeue_result(out, ptr::null_mut()),
            nyxia_hle::gdk::E_POINTER
        );
        let mut xapu_result = [0xAAu8; 8];
        let dequeue_hr = win64_xapu_dequeue_result(out, xapu_result.as_mut_ptr().cast());
        assert_eq!(dequeue_hr, nyxia_hle::gdk::E_PENDING);
        assert!(dequeue_hr < 0);
        assert!(xapu_result.iter().all(|&b| b == 0xAA));
        assert_eq!(win64_xapu_get_result_count(out, 0), 0);
        assert_eq!(win64_xapu_get_result_count(out, 0xDEAD_BEEF), 0);
        assert_eq!(win64_xapu_disconnect(out), S_OK);
        assert_eq!(
            win64_xapu_disconnect(ptr::null_mut()),
            nyxia_hle::gdk::E_INVALIDARG
        );
        assert_eq!(win64_xapu_get_result_count(out, 0), 0);
        assert_eq!(
            win64_xapu_enqueue_command(out, base_sentinel),
            nyxia_hle::gdk::E_INVALIDARG
        );
        assert_eq!(
            win64_xapu_dequeue_result(out, xapu_result.as_mut_ptr().cast()),
            nyxia_hle::gdk::E_INVALIDARG
        );

        out = 0x1234usize as *mut c_void;
        assert_eq!(
            win64_xdsp_connect_with_max_stream_limit(base_sentinel, 0x60000, 30, 8, 1, &mut out),
            S_OK
        );
        assert!(!out.is_null());
        assert_eq!(win64_xdsp_activate(out, 0, 0, 0), S_OK);
        assert_eq!(
            win64_xdsp_submit_command(out, ptr::null()),
            nyxia_hle::gdk::E_POINTER
        );
        assert_eq!(win64_xdsp_submit_command(out, base_sentinel), S_OK);
        assert_eq!(win64_xdsp_deactivate(out), S_OK);
        assert_eq!(win64_xdsp_deactivate(out), nyxia_hle::gdk::E_FAIL);
        assert_eq!(win64_xdsp_disconnect(out), S_OK);
        assert_eq!(win64_xdsp_disconnect(out), nyxia_hle::gdk::E_INVALIDARG);
        assert_eq!(
            win64_xdsp_disconnect(ptr::null_mut()),
            nyxia_hle::gdk::E_INVALIDARG
        );
        assert_eq!(
            win64_xdsp_activate(ptr::null_mut(), 0, 0, 0),
            nyxia_hle::gdk::E_INVALIDARG
        );
        assert_eq!(
            win64_xdsp_deactivate(ptr::null_mut()),
            nyxia_hle::gdk::E_INVALIDARG
        );
        assert_eq!(
            win64_xdsp_submit_command(ptr::null_mut(), base_sentinel),
            nyxia_hle::gdk::E_INVALIDARG
        );
    }
}
