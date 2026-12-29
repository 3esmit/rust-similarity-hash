//! Exercise the installed CLI boundary, including real local FFmpeg decodes.
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

use base64::{engine::general_purpose::STANDARD, Engine};
use image::{Rgb, RgbImage};
use serde_json::{json, Value};
use tempfile::tempdir;

fn cli(path: &Path, options: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rust-similarity-hash"))
        .args(options)
        .arg(path)
        .output()
        .unwrap()
}

fn records(path: &Path, options: &[&str]) -> Vec<Value> {
    let output = cli(path, options);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn encode(dir: &Path, args: &[&str]) {
    let status = Command::new("ffmpeg")
        .current_dir(dir)
        .args(["-nostdin", "-v", "error"])
        .args(args)
        .status()
        .expect("install ffmpeg to run media tests");
    assert!(status.success());
}

#[test]
fn utf8_by_content_and_explicit_selection() {
    let dir = tempdir().unwrap();
    let file = dir.path().join("text with spaces.mp4");
    fs::write(&file, "ＦＯＴＯ com, CAFE\u{301}!").unwrap();
    let text = records(&file, &[]);
    assert_eq!(text[0]["type"], "text");
    assert_eq!(text[0]["hashes"]["simhash"], "05f4956b7ae7ef0e");
    assert_eq!(text[0]["hashes"]["phash-text"], json!([]));
    assert_eq!(text[0]["hashes"]["minhash"].as_array().unwrap().len(), 128);
    let subset = records(&file, &["--only", "simhash,simhash"]);
    assert_eq!(subset[0]["hashes"], json!({"simhash":"05f4956b7ae7ef0e"}));
    let filtered = records(
        &file,
        &[
            "--exclude",
            "phash-text",
            "--only",
            "text",
            "--exclude",
            "minhash,phash-text",
        ],
    );
    assert_eq!(filtered, subset);
    for args in [
        ["--only", "ahash"],
        ["--only", "typo"],
        ["--exclude", "text"],
        ["--exclude", "ahash"],
        ["--exclude", "typo"],
        ["--jobs", "0"],
        ["--every", "2"],
    ] {
        let output = cli(&file, &args);
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
    }
}

#[test]
fn large_photo_preserves_aspect_ratio_and_uses_the_shared_core() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("large.png");
    let image = RgbImage::from_fn(1200, 300, |x, y| Rgb([x as u8, y as u8, (x ^ y) as u8]));
    image.save(&path).unwrap();
    let result = &records(&path, &["--only", "dhash"])[0];
    assert_eq!(result["width"], 1024);
    assert_eq!(result["height"], 256);
    let original = perceptual_core::Rgb {
        width: 1200,
        height: 300,
        pixels: image.as_raw(),
    };
    let pixels = perceptual_core::pixels::rgb_lanczos(&original, 1024, 256);
    let scaled = perceptual_core::Rgb {
        width: 1024,
        height: 256,
        pixels: &pixels,
    };
    assert_eq!(
        result["hashes"]["dhash"],
        json!(dhash::hash(&scaled).unwrap())
    );
}

#[test]
fn lossless_vfr_frames_match_stills_and_ranges_are_per_profile() {
    let dir = tempdir().unwrap();
    let dir = dir.path();
    for n in 0..4 {
        let image = RgbImage::from_fn(64, 48, |x, _| {
            let light = (x < 32) == (n < 2);
            Rgb([if light { 220 } else { 20 }; 3])
        });
        image.save(dir.join(format!("{n}.png"))).unwrap();
    }
    encode(
        dir,
        &[
            "-framerate",
            "25",
            "-i",
            "%d.png",
            "-vf",
            "setpts='if(eq(N,0),0,3*N-2)'",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "bgr0",
            "-c:v",
            "ffv1",
            "vfr.mkv",
        ],
    );
    let path = dir.join("vfr.mkv");
    let frames = records(&path, &["--only", "image", "--jobs", "4"]);
    assert_eq!(frames.len(), 4);
    for (i, time) in [0, 40_000, 160_000, 280_000].into_iter().enumerate() {
        let frame = &frames[i];
        assert_eq!(frame["type"], "frame");
        assert_eq!(frame["time_us"], time);
        assert_eq!(frame["frame"], i);
        assert_eq!(frame["hashes"].as_object().unwrap().len(), 23);
        if i % 2 == 0 {
            let still = records(&dir.join(format!("{i}.png")), &["-j", "1"]);
            assert_eq!(frame["hashes"], still[0]["hashes"]);
        } else {
            assert_eq!(frame["hashes"], frames[i - 1]["hashes"]);
        }
    }
    let subset = records(&path, &["--every", "2", "--only", "ahash"]);
    assert_eq!(subset.len(), 2);
    assert_eq!(subset[1]["frame"], 2);
    assert_eq!(subset[1]["time_us"], 160_000);
    assert_eq!(
        records(
            &path,
            &[
                "--every",
                "2",
                "--only",
                "ahash,video",
                "--exclude",
                "video"
            ]
        ),
        subset
    );
    let ranges = records(&path, &["--frames", "ranges", "--only", "ahash,colorhash"]);
    assert_eq!(ranges.len(), 3);
    for run in &ranges {
        assert_eq!(run["type"], "range");
        let name = run["algorithm"].as_str().unwrap();
        let first = run["first_frame"].as_u64().unwrap() as usize;
        let last = run["last_frame"].as_u64().unwrap() as usize;
        assert_eq!(run["first_time_us"], frames[first]["time_us"]);
        assert_eq!(run["last_time_us"], frames[last]["time_us"]);
        for frame in &frames[first..=last] {
            assert_eq!(run["hash"], frame["hashes"][name]);
        }
        match name {
            "ahash" => assert!(matches!((first, last), (0, 1) | (2, 3))),
            "colorhash" => assert_eq!((first, last), (0, 3)),
            _ => panic!("unexpected profile"),
        }
    }
    for args in [
        &["--every", "2", "--frames", "ranges"][..],
        &["--only", "bark"],
        &["--frames", "off", "--only", "image"],
        &["--frames", "ranges", "--exclude", "image"],
        &["--every", "2", "--exclude", "image"],
    ] {
        assert!(!cli(&path, args).status.success());
    }
}

#[test]
fn default_video_runs_all_groups_and_sampling_does_not_change_global_hashes() {
    let dir = tempdir().unwrap();
    encode(
        dir.path(),
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x64:rate=2:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=11025:duration=4",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
            "sample.mkv",
        ],
    );
    let path = dir.path().join("sample.mkv");
    let all = records(&path, &["--jobs", "4"]);
    assert_eq!(all.len(), 10);
    for record in &all[..8] {
        assert_eq!(record["type"], "frame");
        assert_eq!(record["hashes"].as_object().unwrap().len(), 23);
    }
    assert_eq!(all[8]["type"], "video");
    assert_eq!(all[8]["hashes"].as_object().unwrap().len(), 7);
    let tmk = STANDARD
        .decode(all[8]["hashes"]["tmk"].as_str().unwrap())
        .unwrap();
    assert_eq!(tmk.len(), 263_344);
    assert_eq!(&tmk[..12], b"TMK1FVECPDQF");
    assert_eq!(all[9]["type"], "audio");
    assert_eq!(all[9]["hashes"].as_object().unwrap().len(), 3);
    let native = records(&path, &["--frames", "off", "-j", "1"]);
    assert_eq!(&native, &all[8..]);
    let sampled = records(&path, &["--every", "5", "--only", "dhash,video,audio"]);
    assert_eq!(sampled.len(), 4);
    assert_eq!(sampled[1]["frame"], 5);
    assert_eq!(&sampled[2..], &all[8..]);
}

#[test]
fn failed_audio_profile_preserves_successful_output_and_signals_failure() {
    let dir = tempdir().unwrap();
    encode(
        dir.path(),
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=587:duration=0.5",
            "short.wav",
        ],
    );
    let path = dir.path().join("short.wav");
    let output = cli(&path, &[]);
    assert!(!output.status.success());
    let row: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(row["type"], "audio");
    assert!(row["errors"]["chromaprint"]
        .as_str()
        .unwrap()
        .contains("too short"));
    assert!(row["hashes"]["bark"].is_array());
    assert_eq!(
        records(&path, &["--only", "bark"])[0]["hashes"]["bark"],
        row["hashes"]["bark"]
    );
}

#[test]
fn truncated_media_never_reports_complete_hashes_as_success() {
    let dir = tempdir().unwrap();
    // FFmpeg 7.1 reports an early Matroska EOF even when its exit status is 0.
    for (name, source, codec, profile) in [
        (
            "clip.mkv",
            "testsrc2=size=64x64:rate=12:duration=15",
            "ffv1",
            "ahash",
        ),
        (
            "clip.mka",
            "sine=sample_rate=11025:duration=8",
            "pcm_s16le",
            "chromaprint",
        ),
    ] {
        encode(
            dir.path(),
            &["-f", "lavfi", "-i", source, "-c", codec, name],
        );
        let path = dir.path().join(name);
        let args = ["--only", profile];
        assert!(cli(&path, &args).status.success());
        #[cfg(unix)]
        let path = {
            let renamed = dir.path().join(format!("archive\n[error] restored {name}"));
            fs::rename(path, &renamed).unwrap();
            assert!(cli(&renamed, &args).status.success());
            renamed
        };
        let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_len(file.metadata().unwrap().len() - 1000).unwrap();
        drop(file);
        let partial = cli(&path, &args);
        assert_eq!(partial.status.code(), Some(1), "{name}");
        if profile == "chromaprint" && !partial.stdout.is_empty() {
            let row: Value = serde_json::from_slice(&partial.stdout).unwrap();
            assert!(row["errors"][profile].is_string());
            assert_eq!(row["hashes"], json!({}));
        }
    }
}

#[test]
fn video_errors_are_isolated_and_parallel_output_is_byte_identical() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("small.y4m");
    let mut data = b"YUV4MPEG2 W4 H4 F2:1 Ip A1:1 C420jpeg\n".to_vec();
    for _ in 0..4 {
        data.extend_from_slice(b"FRAME\n");
        data.extend_from_slice(&[32; 24]);
    }
    fs::write(&path, data).unwrap();
    let profiles = "ahash,dhash,mpeg7,vpdq,vpdq-meta,phash-video";
    let serial = cli(&path, &["--only", profiles, "-j", "1"]);
    let parallel = cli(&path, &["--only", profiles, "-j", "4"]);
    assert_eq!(serial.status.code(), Some(1));
    assert_eq!(serial.status, parallel.status);
    assert_eq!(serial.stdout, parallel.stdout);
    let mut rows: Vec<Value> = serde_json::Deserializer::from_slice(&serial.stdout)
        .into_iter()
        .collect::<Result<_, _>>()
        .unwrap();
    let global = rows.pop().unwrap();
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[3]["frame"], 3);
    assert!(global["errors"]["mpeg7"]
        .as_str()
        .unwrap()
        .contains("32..=4096"));
    assert!(global["errors"]["vpdq-meta"].is_string());
    assert_eq!(global["hashes"]["vpdq"], json!([]));
    assert!(global["hashes"]["phash-video"].is_array());
    let filtered = records(&path, &["--only", profiles, "--exclude", "mpeg7,vpdq-meta"]);
    assert_eq!(&filtered[..4], rows);
    assert_eq!(filtered[4]["hashes"], global["hashes"]);
}

#[test]
fn phash_video_matches_libphash_on_two_scenes_with_bicubic_thumbnails() {
    // Regression case from the libpHash FFV1 reference set. The keyframes
    // change if the thumbnail is computed by a different bicubic resampler.
    let dir = tempdir().unwrap();
    let mut raw = Vec::new();
    for frame in 0..50 {
        for y in 0..64 {
            for x in 0..96 {
                let gray = ((x * 37 + y * 17 + x * y) % 128) as u8;
                raw.push(if frame < 25 { gray } else { 255 - gray });
            }
        }
    }
    fs::write(dir.path().join("scenes.gray"), raw).unwrap();
    encode(
        dir.path(),
        &[
            "-f",
            "rawvideo",
            "-pixel_format",
            "gray",
            "-video_size",
            "96x64",
            "-framerate",
            "2",
            "-i",
            "scenes.gray",
            "-c:v",
            "ffv1",
            "scenes.avi",
        ],
    );
    // libswscale's SIMD and scalar bicubic paths can differ by one gray
    // level. Fingerprint the standalone scaler output, independent of the
    // CLI's split/stack filter and scene selection. Require the exact pair
    // for that scaler, even on hosts with CPU optimizations disabled.
    let thumbnails = Command::new("ffmpeg")
        .current_dir(dir.path())
        .args([
            "-nostdin",
            "-v",
            "error",
            "-i",
            "scenes.avi",
            "-vf",
            "scale=32:32:flags=bicubic",
            "-threads:v",
            "1",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ])
        .output()
        .unwrap();
    assert!(
        thumbnails.status.success(),
        "{}",
        String::from_utf8_lossy(&thumbnails.stderr)
    );
    let expected = match String::from_utf8(thumbnails.stdout).unwrap().trim() {
        "SHA256=1139b1b84061499da18879a08c65f629d0a3f5b82d8379b6e0fbb365da755025" => {
            [3_618_297_526_983_716_293_u64, 5_605_074_509_871_059_515_u64]
        }
        "SHA256=45126e2b8aefb2ef790da874af4c968be627e3dc81c4f3c66c2f8ed293da8299" => [
            3_618_579_001_960_426_821_u64,
            14_828_165_071_749_124_667_u64,
        ],
        digest => panic!("unrecognized FFmpeg bicubic thumbnails: {digest}"),
    };
    let result = records(&dir.path().join("scenes.avi"), &["--only", "phash-video"]);
    assert_eq!(result.len(), 1);
    assert_eq!(result[0]["hashes"]["phash-video"], json!(expected));
}

#[test]
fn short_image_signatures_do_not_hide_plain_text() {
    let dir = tempdir().unwrap();
    let file = dir.path().join("document");
    for text in [
        "P2P networks use peers",
        "P2 priority for this issue",
        "BMP files contain pixels",
        "YUV4MPEG2 stores uncompressed video\nFRAME marks a new image",
    ] {
        fs::write(&file, text).unwrap();
        assert_eq!(records(&file, &["--only", "simhash"])[0]["type"], "text");
    }
}

#[test]
fn ascii_media_headers_take_precedence_over_utf8() {
    let dir = tempdir().unwrap();
    let file = dir.path().join("document.txt");
    for (data, kind, record) in [
        ("P2#comment\n1 1\n255\n30\n", "image", "image"),
        (
            "YUV4MPEG2 W2 H2 F25:1 Ip A1:1 C420jpeg\nFRAME\ndddddd",
            "video",
            "frame",
        ),
        (
            "YUV4MPEG2 W2\tH2 F25:1 Ip A1:1 C420jpeg\r\nFRAME\r\ndddddd",
            "video",
            "frame",
        ),
    ] {
        fs::write(&file, data).unwrap();
        let auto = records(&file, &["--only", "ahash"]);
        assert_eq!(auto[0]["type"], record);
        assert_eq!(auto, records(&file, &["--kind", kind, "--only", "ahash"]));
        assert_eq!(
            records(&file, &["--kind", "text", "--only", "simhash"])[0]["type"],
            "text"
        );
    }
}

#[test]
fn invalid_pnm_headers_are_not_hashed_as_text() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("broken.txt");
    for input in [
        "P6\n640 480\n",
        "P6\n640 invalid\n255\n",
        "P2\n2 2\n0\n1 0 1 0\n",
        "P7\nWIDTH 1\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\nTUPLTYPE CMYK\nENDHDR\nXXXX",
    ] {
        fs::write(&path, input).unwrap();
        let auto = cli(&path, &[]);
        assert!(!auto.status.success());
        assert!(auto.stdout.is_empty());
        assert_eq!(auto.stderr, cli(&path, &["--kind", "image"]).stderr);
    }
}

#[cfg(unix)]
#[test]
fn rejects_nonregular_input_before_opening_it() {
    let dir = tempdir().unwrap();
    let file = dir.path().join("socket");
    let _socket = std::os::unix::net::UnixListener::bind(&file).unwrap();
    let output = cli(&file, &[]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("expected a regular file"));
}

#[test]
fn list_reports_a_closed_pipe_without_panicking() {
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let output = Command::new(env!("CARGO_BIN_EXE_rust-similarity-hash"))
        .arg("--list")
        .stdout(writer)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(!output.stderr.is_empty());
}
