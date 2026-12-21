use crate::boot_cli::frames::{
    FirstFrameDumpOutcome, FirstFrameDumper, FirstNonBlackFrameDumper, LateFrameDumper,
    format_first_frame_dump_line, format_first_nonblack_frame_dump_line,
    format_frame_at_dump_lines, format_last_frame_dump_line, sanitize_dump_error,
};
use nyxia_d3d12::{FrameSink, PresentedFrame};
use std::sync::Arc;
use std::time::Duration;

#[test]
fn first_frame_dumper_captures_exact_rgba_png_even_if_guest_fails_after_present() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-first-frame-dumper-capture-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let out_path = tmp.join("frames").join("frame0.png");

    let sink = Arc::new(FrameSink::new());
    let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), out_path.clone()).unwrap();

    let width = 4u32;
    let height = 3u32;
    let mut rgba0 = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            rgba0.extend_from_slice(&[
                (x * 60 + 10) as u8,
                (y * 80 + 20) as u8,
                ((x + y) * 35 + 15) as u8,
                (128 + x * 30 + y * 5) as u8,
            ]);
        }
    }
    sink.publish(PresentedFrame {
        width,
        height,
        rgba8: rgba0.clone(),
        frame_index: 0,
        elapsed_ms: 1.0,
    });

    // Verify the PNG is flushed to disk immediately while the simulated guest is still running,
    // before calling finish() or publishing frame #1.
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while !out_path.exists() {
        assert!(
            std::time::Instant::now() < deadline,
            "first frame PNG was not persisted promptly before finish()"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    let rgba1 = vec![0xAAu8; (width * height * 4) as usize];
    sink.publish(PresentedFrame {
        width,
        height,
        rgba8: rgba1,
        frame_index: 1,
        elapsed_ms: 16.7,
    });

    let outcome = dumper.finish();
    assert_eq!(outcome.frames_presented, 2);
    assert!(outcome.first_frame_dumped);
    assert_eq!(outcome.first_frame_dimensions, Some([width, height]));
    assert!(outcome.error.is_none(), "{:?}", outcome.error);

    let png_bytes = std::fs::read(&out_path).unwrap();
    let decoded = image::load_from_memory_with_format(&png_bytes, image::ImageFormat::Png)
        .expect("decode dumped PNG")
        .to_rgba8();
    assert_eq!(decoded.dimensions(), (width, height));
    assert_eq!(decoded.as_raw(), &rgba0);

    let parent = out_path.parent().unwrap();
    assert!(std::fs::read_dir(parent).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .contains(".tmp-")
    }));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn first_frame_dumper_zero_frames_creates_no_file_and_joins_cleanly() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-first-frame-dumper-zero-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let nested_dir = tmp.join("never_created");
    let out_path = nested_dir.join("frame0.png");

    let sink = Arc::new(FrameSink::new());
    let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), out_path.clone()).unwrap();
    let started = std::time::Instant::now();
    let outcome = dumper.finish();
    let elapsed = started.elapsed();

    assert!(elapsed < Duration::from_secs(1), "slow finish: {elapsed:?}");
    assert_eq!(outcome.frames_presented, 0);
    assert!(!outcome.first_frame_dumped);
    assert_eq!(outcome.first_frame_dimensions, None);
    assert!(outcome.error.is_none());
    assert!(!out_path.exists());
    assert!(!nested_dir.exists());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn first_frame_dumper_rejects_malformed_frame_and_handles_atomic_write_error() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-first-frame-dumper-err-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Malformed zero-dimension frame.
    let zero_path = tmp.join("zero.png");
    let sink = Arc::new(FrameSink::new());
    let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), zero_path.clone()).unwrap();
    sink.publish(PresentedFrame {
        width: 0,
        height: 4,
        rgba8: Vec::new(),
        frame_index: 0,
        elapsed_ms: 0.0,
    });
    let outcome = dumper.finish();
    assert_eq!(outcome.frames_presented, 1);
    assert!(!outcome.first_frame_dumped);
    assert_eq!(outcome.first_frame_dimensions, None);
    assert!(outcome.error.is_some());
    assert!(!zero_path.exists());

    // 2. Malformed RGBA8 byte length.
    let bad_len_path = tmp.join("bad_len.png");
    let sink = Arc::new(FrameSink::new());
    let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), bad_len_path.clone()).unwrap();
    sink.publish(PresentedFrame {
        width: 2,
        height: 2,
        rgba8: vec![0u8; 12],
        frame_index: 0,
        elapsed_ms: 0.0,
    });
    let outcome = dumper.finish();
    assert_eq!(outcome.frames_presented, 1);
    assert!(!outcome.first_frame_dumped);
    assert!(outcome.error.is_some());
    assert!(!bad_len_path.exists());

    // 3. Parent component is a regular file.
    let blocker = tmp.join("blocker");
    std::fs::write(&blocker, b"not a dir").unwrap();
    let blocked_path = blocker.join("frame0.png");
    let sink = Arc::new(FrameSink::new());
    let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), blocked_path.clone()).unwrap();
    sink.publish(PresentedFrame {
        width: 1,
        height: 1,
        rgba8: vec![1, 2, 3, 255],
        frame_index: 0,
        elapsed_ms: 0.0,
    });
    let outcome = dumper.finish();
    assert_eq!(outcome.frames_presented, 1);
    assert!(!outcome.first_frame_dumped);
    assert!(outcome.error.is_some());
    assert!(!blocked_path.exists());

    // 4. Target path is an existing directory.
    let dir_target = tmp.join("dir_target");
    std::fs::create_dir_all(&dir_target).unwrap();
    let sink = Arc::new(FrameSink::new());
    let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), dir_target.clone()).unwrap();
    sink.publish(PresentedFrame {
        width: 1,
        height: 1,
        rgba8: vec![1, 2, 3, 255],
        frame_index: 0,
        elapsed_ms: 0.0,
    });
    let outcome = dumper.finish();
    assert_eq!(outcome.frames_presented, 1);
    assert!(!outcome.first_frame_dumped);
    assert!(outcome.error.is_some());
    assert!(dir_target.is_dir());
    assert!(std::fs::read_dir(&tmp).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".dir_target.tmp-")
    }));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn first_frame_dumper_retains_frame_zero_on_back_to_back_publish() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-first-frame-dumper-race-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let out_path = tmp.join("frame0.png");

    let sink = Arc::new(FrameSink::new());
    let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), out_path.clone()).unwrap();

    let width = 3u32;
    let height = 2u32;
    let rgba0: Vec<u8> = (0..(width * height * 4) as usize)
        .map(|i| ((i * 19 + 7) & 0xFF) as u8)
        .collect();
    let rgba1 = vec![0xEEu8; (width * height * 4) as usize];

    // Publish frame #0 and frame #1 back-to-back with zero wait in between.
    sink.publish(PresentedFrame {
        width,
        height,
        rgba8: rgba0.clone(),
        frame_index: 0,
        elapsed_ms: 0.5,
    });
    sink.publish(PresentedFrame {
        width,
        height,
        rgba8: rgba1,
        frame_index: 1,
        elapsed_ms: 0.6,
    });

    let outcome = dumper.finish();
    assert_eq!(outcome.frames_presented, 2);
    assert!(outcome.first_frame_dumped);
    assert_eq!(outcome.first_frame_dimensions, Some([width, height]));
    assert!(outcome.error.is_none(), "{:?}", outcome.error);

    let png_bytes = std::fs::read(&out_path).unwrap();
    let decoded = image::load_from_memory_with_format(&png_bytes, image::ImageFormat::Png)
        .expect("decode dumped PNG")
        .to_rgba8();
    assert_eq!(decoded.dimensions(), (width, height));
    assert_eq!(decoded.as_raw(), &rgba0);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn first_frame_dump_error_and_report_line_sanitize_host_paths() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-first-frame-sanitize-secret-dir-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let tmp_str = tmp.to_string_lossy().into_owned();

    let dir_target = tmp.join("secret_target_dir");
    std::fs::create_dir_all(&dir_target).unwrap();
    let sink = Arc::new(FrameSink::new());
    let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), dir_target.clone()).unwrap();
    sink.publish(PresentedFrame {
        width: 1,
        height: 1,
        rgba8: vec![1, 2, 3, 255],
        frame_index: 0,
        elapsed_ms: 0.0,
    });
    let outcome = dumper.finish();
    assert!(!outcome.first_frame_dumped);
    let err_msg = outcome.error.as_deref().expect("expected sanitized error");
    assert!(
        err_msg.contains("--dump-first-frame I/O error"),
        "{err_msg}"
    );
    assert!(!err_msg.contains(&tmp_str), "host path leaked: {err_msg}");
    assert!(
        !err_msg.contains("secret_target_dir"),
        "target name leaked: {err_msg}"
    );
    assert!(!err_msg.contains(".tmp-"), "temp name leaked: {err_msg}");

    let err_line = format_first_frame_dump_line(&outcome);
    assert!(
        err_line.starts_with("First Frame Dump: ERROR ("),
        "{err_line}"
    );
    assert!(!err_line.contains(&tmp_str), "{err_line}");
    assert!(!err_line.contains("secret_target_dir"), "{err_line}");

    let none_outcome = FirstFrameDumpOutcome {
        frames_presented: 3,
        first_frame_dumped: false,
        first_frame_dimensions: None,
        error: None,
    };
    assert_eq!(
        format_first_frame_dump_line(&none_outcome),
        "First Frame Dump: NONE (3 frames presented)\n"
    );

    let raw_path_err = anyhow::anyhow!("unexpected failure touching {tmp_str}/secret.png");
    let sanitized = sanitize_dump_error(&raw_path_err);
    assert_eq!(sanitized, "--dump-first-frame failed");
    assert!(!sanitized.contains(&tmp_str));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn first_frame_dumper_drop_stops_and_joins_without_finish() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-first-frame-dumper-drop-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let out_path = tmp.join("frame0.png");

    let sink = Arc::new(FrameSink::new());
    let dumper = FirstFrameDumper::spawn(Arc::clone(&sink), out_path.clone()).unwrap();
    let started = std::time::Instant::now();
    drop(dumper);
    let elapsed = started.elapsed();

    assert!(elapsed < Duration::from_secs(1), "slow drop: {elapsed:?}");
    assert!(!out_path.exists());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn first_nonblack_frame_dumper_skips_black_and_persists_exact_rgba_png_with_index() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-first-nonblack-dumper-capture-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let frame0_path = tmp.join("frames").join("frame0.png");
    let nonblack_path = tmp.join("frames").join("nonblack.png");

    let sink = Arc::new(FrameSink::new());
    let mut first_dumper = FirstFrameDumper::spawn(Arc::clone(&sink), frame0_path.clone()).unwrap();
    let mut nb_dumper =
        FirstNonBlackFrameDumper::spawn(Arc::clone(&sink), nonblack_path.clone()).unwrap();

    let width = 3u32;
    let height = 2u32;
    let transparent_black = vec![0u8; (width * height * 4) as usize];
    let mut opaque_black = vec![0u8; (width * height * 4) as usize];
    for px in opaque_black.chunks_exact_mut(4) {
        px[3] = 255;
    }
    let mut nonblack = opaque_black.clone();
    // Set a single pixel's blue channel to 1 near the end.
    let last = nonblack.len() - 4;
    nonblack[last + 2] = 1;
    nonblack[last + 3] = 200;
    let later = vec![0x77u8; (width * height * 4) as usize];

    // Publish transparent black (0) and opaque black (1); non-black output must not exist yet.
    sink.publish(PresentedFrame {
        width,
        height,
        rgba8: transparent_black.clone(),
        frame_index: 0,
        elapsed_ms: 1.0,
    });
    sink.publish(PresentedFrame {
        width,
        height,
        rgba8: opaque_black,
        frame_index: 1,
        elapsed_ms: 16.0,
    });
    std::thread::sleep(Duration::from_millis(40));
    assert!(!nonblack_path.exists());

    // Publish non-black frame (2); verify it flushes promptly before finish() or frame 3.
    sink.publish(PresentedFrame {
        width,
        height,
        rgba8: nonblack.clone(),
        frame_index: 2,
        elapsed_ms: 32.0,
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while !nonblack_path.exists() {
        assert!(
            std::time::Instant::now() < deadline,
            "first non-black PNG was not persisted promptly before finish()"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    sink.publish(PresentedFrame {
        width,
        height,
        rgba8: later,
        frame_index: 3,
        elapsed_ms: 48.0,
    });

    let first_outcome = first_dumper.finish();
    let nb_outcome = nb_dumper.finish();

    assert_eq!(first_outcome.frames_presented, 4);
    assert!(first_outcome.first_frame_dumped);
    assert_eq!(first_outcome.first_frame_dimensions, Some([width, height]));
    assert!(first_outcome.error.is_none(), "{:?}", first_outcome.error);

    assert_eq!(nb_outcome.frames_presented, 4);
    assert!(nb_outcome.first_nonblack_frame_dumped);
    assert_eq!(
        nb_outcome.first_nonblack_frame_dimensions,
        Some([width, height])
    );
    assert_eq!(nb_outcome.first_nonblack_frame_index, Some(2));
    assert!(nb_outcome.error.is_none(), "{:?}", nb_outcome.error);

    let f0_bytes = std::fs::read(&frame0_path).unwrap();
    let f0_img = image::load_from_memory_with_format(&f0_bytes, image::ImageFormat::Png)
        .unwrap()
        .to_rgba8();
    assert_eq!(f0_img.dimensions(), (width, height));
    assert_eq!(f0_img.as_raw(), &transparent_black);

    let nb_bytes = std::fs::read(&nonblack_path).unwrap();
    let nb_img = image::load_from_memory_with_format(&nb_bytes, image::ImageFormat::Png)
        .unwrap()
        .to_rgba8();
    assert_eq!(nb_img.dimensions(), (width, height));
    assert_eq!(nb_img.as_raw(), &nonblack);

    assert_eq!(
        format_first_nonblack_frame_dump_line(&nb_outcome),
        "First Non-Black Frame Dump: SAVED (3x2, frame_index=2, frames_presented=4)\n"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn first_nonblack_frame_dumper_all_black_and_zero_frames_create_no_file() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-first-nonblack-dumper-none-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Zero frames.
    let zero_dir = tmp.join("never_zero");
    let zero_path = zero_dir.join("nb.png");
    let sink = Arc::new(FrameSink::new());
    let mut dumper = FirstNonBlackFrameDumper::spawn(Arc::clone(&sink), zero_path.clone()).unwrap();
    let zero_outcome = dumper.finish();
    assert_eq!(zero_outcome.frames_presented, 0);
    assert!(!zero_outcome.first_nonblack_frame_dumped);
    assert_eq!(zero_outcome.first_nonblack_frame_dimensions, None);
    assert_eq!(zero_outcome.first_nonblack_frame_index, None);
    assert!(zero_outcome.error.is_none());
    assert!(!zero_path.exists());
    assert!(!zero_dir.exists());

    // Only transparent black and opaque black frames.
    let black_dir = tmp.join("never_black");
    let black_path = black_dir.join("nb.png");
    let sink = Arc::new(FrameSink::new());
    let mut dumper =
        FirstNonBlackFrameDumper::spawn(Arc::clone(&sink), black_path.clone()).unwrap();
    sink.publish(PresentedFrame {
        width: 2,
        height: 2,
        rgba8: vec![0u8; 16],
        frame_index: 0,
        elapsed_ms: 0.0,
    });
    sink.publish(PresentedFrame {
        width: 2,
        height: 2,
        rgba8: [0, 0, 0, 255].repeat(4),
        frame_index: 1,
        elapsed_ms: 16.0,
    });
    let black_outcome = dumper.finish();
    assert_eq!(black_outcome.frames_presented, 2);
    assert!(!black_outcome.first_nonblack_frame_dumped);
    assert_eq!(black_outcome.first_nonblack_frame_dimensions, None);
    assert_eq!(black_outcome.first_nonblack_frame_index, None);
    assert!(black_outcome.error.is_none());
    assert!(!black_path.exists());
    assert!(!black_dir.exists());
    assert_eq!(
        format_first_nonblack_frame_dump_line(&black_outcome),
        "First Non-Black Frame Dump: NONE (2 frames presented)\n"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn first_nonblack_frame_dump_error_and_drop_sanitize_host_paths() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-first-nonblack-sanitize-secret-dir-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let tmp_str = tmp.to_string_lossy().into_owned();

    let dir_target = tmp.join("secret_nb_dir");
    std::fs::create_dir_all(&dir_target).unwrap();
    let sink = Arc::new(FrameSink::new());
    let mut dumper =
        FirstNonBlackFrameDumper::spawn(Arc::clone(&sink), dir_target.clone()).unwrap();
    sink.publish(PresentedFrame {
        width: 1,
        height: 1,
        rgba8: vec![1, 2, 3, 255],
        frame_index: 0,
        elapsed_ms: 0.0,
    });
    let outcome = dumper.finish();
    assert!(!outcome.first_nonblack_frame_dumped);
    assert_eq!(outcome.first_nonblack_frame_index, None);
    let err_msg = outcome.error.as_deref().expect("expected sanitized error");
    assert!(
        err_msg.contains("--dump-first-nonblack-frame I/O error"),
        "{err_msg}"
    );
    assert!(!err_msg.contains(&tmp_str), "host path leaked: {err_msg}");
    assert!(!err_msg.contains("secret_nb_dir"), "{err_msg}");
    let err_line = format_first_nonblack_frame_dump_line(&outcome);
    assert!(
        err_line.starts_with("First Non-Black Frame Dump: ERROR ("),
        "{err_line}"
    );
    assert!(!err_line.contains(&tmp_str), "{err_line}");

    // Drop without finish() joins promptly and writes nothing.
    let drop_path = tmp.join("drop_nb.png");
    let sink = Arc::new(FrameSink::new());
    let dumper = FirstNonBlackFrameDumper::spawn(Arc::clone(&sink), drop_path.clone()).unwrap();
    let started = std::time::Instant::now();
    drop(dumper);
    assert!(started.elapsed() < Duration::from_secs(1));
    assert!(!drop_path.exists());

    let _ = std::fs::remove_dir_all(&tmp);
}

fn make_solid_frame(width: u32, height: u32, rgba: [u8; 4], frame_index: u64) -> PresentedFrame {
    PresentedFrame {
        width,
        height,
        rgba8: rgba.repeat((width * height) as usize),
        frame_index,
        elapsed_ms: frame_index as f64 * 16.0,
    }
}

#[test]
fn late_frame_dumper_captures_multiple_targets_with_overshoot_and_releases_demand() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-late-frame-dumper-targets-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let p2 = tmp.join("frames").join("at_2.png");
    let p5 = tmp.join("frames").join("at_5.png");
    let p6 = tmp.join("frames").join("at_6.png");
    let sink = Arc::new(FrameSink::new());
    assert!(!sink.needs_readback());

    let mut dumper = LateFrameDumper::spawn(
        Arc::clone(&sink),
        None,
        vec![(2, p2.clone()), (5, p5.clone()), (6, p6.clone())],
    )
    .unwrap();
    assert!(sink.is_continuous_readback());
    assert!(sink.needs_readback());

    // Frames 0 and 1 must not trigger any target.
    sink.publish(make_solid_frame(2, 2, [10, 0, 0, 255], 0));
    sink.publish(make_solid_frame(2, 2, [20, 0, 0, 255], 1));
    std::thread::sleep(Duration::from_millis(40));
    assert!(!p2.exists());
    assert!(sink.is_continuous_readback());

    // Frame 3 overshoots target 2 and must write promptly before finish().
    let frame3_rgba = [30, 60, 90, 255];
    sink.publish(make_solid_frame(2, 2, frame3_rgba, 3));
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while !p2.exists() {
        assert!(
            std::time::Instant::now() < deadline,
            "target 2 PNG was not persisted promptly"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(!p5.exists());
    assert!(!p6.exists());
    assert!(sink.is_continuous_readback());

    // Frame 7 overshoots both targets 5 and 6; worker must write both and release demand.
    let frame7_rgba = [120, 150, 180, 255];
    sink.publish(make_solid_frame(2, 2, frame7_rgba, 7));
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while !p5.exists() || !p6.exists() || sink.is_continuous_readback() {
        assert!(
            std::time::Instant::now() < deadline,
            "targets 5/6 did not complete and release readback demand promptly"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(!sink.needs_readback());

    // Further frames after demand release leave captured targets intact.
    sink.publish(make_solid_frame(2, 2, [255, 255, 255, 255], 8));
    let outcome = dumper.finish();
    assert_eq!(outcome.frames_presented, 5);
    assert!(!outcome.last_frame_dumped);
    assert_eq!(outcome.frame_at.len(), 3);
    assert_eq!(outcome.frame_at[0].target_frame, 2);
    assert!(outcome.frame_at[0].dumped);
    assert_eq!(outcome.frame_at[0].captured_frame_index, Some(3));
    assert_eq!(outcome.frame_at[0].dimensions, Some([2, 2]));
    assert_eq!(outcome.frame_at[1].target_frame, 5);
    assert!(outcome.frame_at[1].dumped);
    assert_eq!(outcome.frame_at[1].captured_frame_index, Some(7));
    assert_eq!(outcome.frame_at[2].target_frame, 6);
    assert!(outcome.frame_at[2].dumped);
    assert_eq!(outcome.frame_at[2].captured_frame_index, Some(7));

    for (path, rgba) in [(&p2, frame3_rgba), (&p5, frame7_rgba), (&p6, frame7_rgba)] {
        let img = image::load_from_memory_with_format(
            &std::fs::read(path).unwrap(),
            image::ImageFormat::Png,
        )
        .unwrap()
        .to_rgba8();
        assert_eq!(img.dimensions(), (2, 2));
        assert_eq!(img.as_raw(), &rgba.repeat(4));
    }

    let lines = format_frame_at_dump_lines(&outcome);
    assert!(
        lines.contains("Frame-At Dump (target=2): SAVED (2x2, frame_index=3, frames_presented=5)")
    );
    assert!(
        lines.contains("Frame-At Dump (target=5): SAVED (2x2, frame_index=7, frames_presented=5)")
    );
    assert!(
        lines.contains("Frame-At Dump (target=6): SAVED (2x2, frame_index=7, frames_presented=5)")
    );
    assert!(!lines.contains(&tmp.to_string_lossy().to_string()));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn late_frame_dumper_last_frame_retains_demand_flushes_pending_and_writes_once_on_finish() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-late-frame-dumper-last-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let at1_path = tmp.join("at_1.png");
    let last_path = tmp.join("last.png");
    let sink = Arc::new(FrameSink::new());

    let flusher_sink = Arc::clone(&sink);
    let flushed_rgba = [12, 34, 56, 255];
    let flusher: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        flusher_sink.publish(make_solid_frame(3, 2, flushed_rgba, 5));
    });
    sink.register_readback_flusher(Arc::downgrade(&flusher));

    let mut dumper = LateFrameDumper::spawn(
        Arc::clone(&sink),
        Some(last_path.clone()),
        vec![(1, at1_path.clone())],
    )
    .unwrap();
    assert!(sink.is_continuous_readback());

    // Publish frame 1: target 1 writes promptly, last frame must NOT exist yet,
    // and continuous readback demand must remain held for --dump-last-frame.
    let frame1_rgba = [99, 88, 77, 255];
    sink.publish(make_solid_frame(3, 2, frame1_rgba, 1));
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while !at1_path.exists() {
        assert!(
            std::time::Instant::now() < deadline,
            "target 1 PNG was not persisted promptly"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(sink.is_continuous_readback());
    assert!(!last_path.exists());

    // Publish frame 2: still must NOT write last_path before finish().
    sink.publish(make_solid_frame(3, 2, [1, 2, 3, 255], 2));
    std::thread::sleep(Duration::from_millis(40));
    assert!(!last_path.exists());

    // finish() must invoke flush_pending_readbacks() (publishing frame 5), write last.png once,
    // and release continuous readback demand.
    let outcome = dumper.finish();
    assert!(!sink.is_continuous_readback());
    assert!(!sink.needs_readback());
    assert!(outcome.last_frame_dumped);
    assert_eq!(outcome.last_frame_dimensions, Some([3, 2]));
    assert_eq!(outcome.last_frame_index, Some(5));
    assert!(outcome.last_frame_error.is_none());

    let last_img = image::load_from_memory_with_format(
        &std::fs::read(&last_path).unwrap(),
        image::ImageFormat::Png,
    )
    .unwrap()
    .to_rgba8();
    assert_eq!(last_img.dimensions(), (3, 2));
    assert_eq!(last_img.as_raw(), &flushed_rgba.repeat(6));
    assert_eq!(
        format_last_frame_dump_line(&outcome),
        "Last Frame Dump: SAVED (3x2, frame_index=5, frames_presented=3)\n"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn late_frame_dumper_last_frame_only_spawns_no_worker_and_handles_zero_frames_and_drop() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-late-frame-dumper-last-only-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Last-frame-only avoids spawning a background watcher thread.
    let last_path = tmp.join("only_last.png");
    let sink = Arc::new(FrameSink::new());
    let mut dumper =
        LateFrameDumper::spawn(Arc::clone(&sink), Some(last_path.clone()), Vec::new()).unwrap();
    assert!(dumper.worker.is_none());
    assert!(sink.is_continuous_readback());
    sink.publish(make_solid_frame(1, 1, [1, 1, 1, 255], 0));
    sink.publish(make_solid_frame(1, 1, [42, 43, 44, 255], 4));
    assert!(!last_path.exists());
    let outcome = dumper.finish();
    assert!(!sink.needs_readback());
    assert!(outcome.last_frame_dumped);
    assert_eq!(outcome.last_frame_index, Some(4));
    assert!(last_path.exists());

    // Zero frames create no files and release demand cleanly.
    let zero_last = tmp.join("never").join("last.png");
    let zero_at = tmp.join("never").join("at10.png");
    let sink = Arc::new(FrameSink::new());
    let mut dumper = LateFrameDumper::spawn(
        Arc::clone(&sink),
        Some(zero_last.clone()),
        vec![(10, zero_at.clone())],
    )
    .unwrap();
    let zero_outcome = dumper.finish();
    assert!(!sink.needs_readback());
    assert_eq!(zero_outcome.frames_presented, 0);
    assert!(!zero_outcome.last_frame_dumped);
    assert!(!zero_outcome.frame_at[0].dumped);
    assert!(!zero_last.exists());
    assert!(!zero_at.exists());
    assert_eq!(
        format_last_frame_dump_line(&zero_outcome),
        "Last Frame Dump: NONE (0 frames presented)\n"
    );
    assert_eq!(
        format_frame_at_dump_lines(&zero_outcome),
        "Frame-At Dump (target=10): NONE (0 frames presented)\n"
    );

    // Drop without finish() releases demand and writes nothing.
    let drop_last = tmp.join("drop_last.png");
    let sink = Arc::new(FrameSink::new());
    let dumper = LateFrameDumper::spawn(
        Arc::clone(&sink),
        Some(drop_last.clone()),
        vec![(99, tmp.join("drop_at.png"))],
    )
    .unwrap();
    sink.publish(make_solid_frame(1, 1, [5, 6, 7, 255], 0));
    let started = std::time::Instant::now();
    drop(dumper);
    assert!(started.elapsed() < Duration::from_secs(1));
    assert!(!sink.needs_readback());
    assert!(!drop_last.exists());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn late_frame_dumper_errors_sanitize_paths_and_do_not_block_sibling_targets() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-late-frame-sanitize-secret-dir-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let tmp_str = tmp.to_string_lossy().into_owned();
    let bad_at = tmp.join("secret_at_dir");
    let bad_last = tmp.join("secret_last_dir");
    let good_at = tmp.join("good_at.png");
    std::fs::create_dir_all(&bad_at).unwrap();
    std::fs::create_dir_all(&bad_last).unwrap();

    let sink = Arc::new(FrameSink::new());
    let mut dumper = LateFrameDumper::spawn(
        Arc::clone(&sink),
        Some(bad_last),
        vec![(1, bad_at), (2, good_at.clone())],
    )
    .unwrap();
    sink.publish(make_solid_frame(2, 1, [77, 88, 99, 255], 3));
    let outcome = dumper.finish();
    assert!(!sink.needs_readback());

    assert!(!outcome.frame_at[0].dumped);
    let at_err = outcome.frame_at[0].error.as_deref().unwrap();
    assert!(at_err.contains("--dump-frame-at I/O error"), "{at_err}");
    assert!(!at_err.contains(&tmp_str), "{at_err}");
    assert!(!at_err.contains("secret_at_dir"), "{at_err}");

    assert!(outcome.frame_at[1].dumped);
    assert_eq!(outcome.frame_at[1].captured_frame_index, Some(3));
    assert!(good_at.exists());

    assert!(!outcome.last_frame_dumped);
    let last_err = outcome.last_frame_error.as_deref().unwrap();
    assert!(
        last_err.contains("--dump-last-frame I/O error"),
        "{last_err}"
    );
    assert!(!last_err.contains(&tmp_str), "{last_err}");
    assert!(!last_err.contains("secret_last_dir"), "{last_err}");

    let rendered_last = format_last_frame_dump_line(&outcome);
    let rendered_at = format_frame_at_dump_lines(&outcome);
    assert!(!rendered_last.contains(&tmp_str), "{rendered_last}");
    assert!(!rendered_at.contains(&tmp_str), "{rendered_at}");

    let summary_json = serde_json::to_string(&outcome.summary_entries()).unwrap();
    assert!(!summary_json.contains(&tmp_str), "{summary_json}");
    assert!(!summary_json.contains("good_at"), "{summary_json}");
    assert!(!summary_json.contains("secret_"), "{summary_json}");

    let _ = std::fs::remove_dir_all(&tmp);
}
