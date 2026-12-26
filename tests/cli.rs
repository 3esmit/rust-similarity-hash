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
    for args in [
        ["--only", "ahash"],
        ["--only", "typo"],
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
    let result = records(&dir.path().join("scenes.avi"), &["--only", "phash-video"]);
    assert_eq!(result.len(), 1);
    assert_eq!(
        result[0]["hashes"]["phash-video"],
        json!([3_618_297_526_983_716_293_u64, 5_605_074_509_871_059_515_u64])
    );
}

#[test]
fn short_image_signatures_do_not_hide_plain_text() {
    let dir = tempdir().unwrap();
    let file = dir.path().join("document");
    for text in ["P2P networks use peers", "BMP files contain pixels"] {
        fs::write(&file, text).unwrap();
        assert_eq!(records(&file, &["--only", "simhash"])[0]["type"], "text");
    }
}
