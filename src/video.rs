//! Timestamp-based preparation for the native video hash APIs.
use crate::Outcome;
use anyhow::{anyhow, bail, ensure, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use image::{codecs::jpeg::JpegEncoder, ExtendedColorType};
use perceptual_core::{pixels, Rgb};
use rayon::prelude::*;
use serde_json::{to_value, Value};
use std::{borrow::Cow, ops::Range, sync::Arc};

pub const NAMES: &[&str] = &[
    "mpeg7",
    "phash-video",
    "tmk",
    "videohash",
    "videohash-jpeg",
    "vpdq",
    "vpdq-meta",
];

const MAX_SAMPLES: usize = 16_384;
// One full TMK sequence fits. Limit the two 144×144 tracks independently.
const MAX_FRAME_BYTES: usize = 192 * 1024 * 1024;

/// The decoder supplies the original packed Y plane, sampled separately at 1 Hz.
fn mpeg7_frame(gray: &[u8], width: usize, height: usize) -> Result<Vec<String>> {
    ensure!(
        (32..=4096).contains(&width)
            && (32..=4096).contains(&height)
            && gray.len() == width * height,
        "MPEG-7 requires a packed luma plane with each side in 32..=4096"
    );
    let pixels: Vec<_> = gray.iter().flat_map(|&y| [y; 3]).collect();
    mpeg7::hash(
        &[Rgb {
            width,
            height,
            pixels: &pixels,
        }],
        &[],
    )
    .map_err(anyhow::Error::msg)
}

const INVALID_PTS: &str = "expected ordered video timestamps starting at zero";

fn ordered(last_us: Option<i64>, time_us: i64) -> bool {
    last_us.map_or(time_us == 0, |previous| time_us >= previous)
}

// Count targets round(n * 1_000_000 / hz) at or before the current PTS,
// including time zero. Avoid cumulative drift and bound work on broken PTS.
fn due(time_us: i64, hz: i128) -> usize {
    let count = 1 + (i128::from(time_us) * hz + hz / 2) / 1_000_000;
    count.min(MAX_SAMPLES as i128 + 1) as usize
}

struct Track<T> {
    enabled: bool,
    count: usize,
    state: Result<T>,
}

impl<T: Default> Track<T> {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            count: 0,
            state: Ok(T::default()),
        }
    }

    fn wants(&self, count: usize) -> bool {
        self.enabled && self.state.is_ok() && count > self.count
    }

    fn sample(&mut self, count: usize, push: impl FnOnce(&mut T, Range<usize>) -> Result<()>) {
        if !self.wants(count) {
            return;
        }
        let result = if count > MAX_SAMPLES {
            Err(anyhow!("video exceeds the {MAX_SAMPLES}-sample limit"))
        } else {
            push(self.state.as_mut().unwrap(), self.count..count)
        };
        if let Err(e) = result {
            // Drop a failed track's buffers without interrupting other profiles.
            self.state = Err(e);
        }
        self.count = count;
    }

    fn result(&self) -> Result<&T> {
        self.state.as_ref().map_err(|e| anyhow!("{e}"))
    }
}

#[derive(Default)]
struct Descriptors {
    hashes: Vec<String>,
    retained: bool,
}

pub struct Mpeg7 {
    last_us: Option<i64>,
    track: Track<Descriptors>,
}

impl Mpeg7 {
    pub fn new() -> Self {
        Self {
            last_us: None,
            track: Track::new(true),
        }
    }

    pub fn push<'a>(
        &mut self,
        width: usize,
        height: usize,
        time_us: i64,
        gray: impl FnOnce() -> Cow<'a, [u8]>,
    ) {
        if !ordered(self.last_us, time_us) {
            self.track.state = Err(anyhow!(INVALID_PTS));
            return;
        }
        self.last_us = Some(time_us);
        self.track.sample(due(time_us, 1), |out, span| {
            let current = mpeg7_frame(&gray(), width, height)?;
            // A zero-confidence frame contributes nothing, even if repeated.
            if span.len() > 1 && out.retained {
                let last = out.hashes.last().unwrap().clone();
                out.hashes.extend(std::iter::repeat_n(last, span.len() - 1));
            }
            out.retained = !current.is_empty();
            out.hashes.extend(current);
            Ok(())
        });
    }

    // A dedicated decoder can stop immediately. On a shared RGB pass a
    // failed MPEG-7 track stays inert while the other profiles continue.
    pub fn status(&self) -> Result<()> {
        self.track.result().map(|_| ())
    }

    pub fn finish(self) -> Result<Value> {
        let descriptors = self.track.state?;
        ensure!(self.last_us.is_some(), "no decoded video frames");
        Ok(to_value(descriptors.hashes)?)
    }
}

#[derive(Default)]
struct Frames {
    buffers: Vec<Arc<[u8]>>,
    bytes: usize,
}

impl Frames {
    fn push(&mut self, data: Vec<u8>, span: Range<usize>) -> Result<()> {
        self.bytes += data.len();
        ensure!(
            self.bytes <= MAX_FRAME_BYTES,
            "sampled video exceeds 192 MiB for this profile"
        );
        if span.len() > 1 {
            let last = self.buffers.last().unwrap().clone();
            self.buffers
                .extend(std::iter::repeat_n(last, span.len() - 1));
        }
        self.buffers.push(data.into());
        Ok(())
    }

    fn rgb(&self, side: usize) -> Vec<Rgb<'_>> {
        self.buffers
            .iter()
            .map(|pixels| Rgb {
                width: side,
                height: side,
                pixels,
            })
            .collect()
    }
}

/// Sample synchronized full-resolution gray8 and bicubic 32×32 gray8 planes
/// from the decoder. Reconstructing either plane from RGB can change the hash.
pub struct PhashVideo {
    step: Option<usize>,
    frames: usize,
    last_us: Option<i64>,
    track: Track<Scenes>,
}

impl PhashVideo {
    pub fn new(step: Option<usize>) -> Self {
        Self {
            step: step.filter(|&n| n > 0),
            frames: 0,
            last_us: None,
            track: Track::new(true),
        }
    }

    pub fn push(&mut self, gray: &[u8], width: usize, height: usize, thumb: &[u8], time_us: i64) {
        if !ordered(self.last_us, time_us) {
            self.track.state = Err(anyhow!(INVALID_PTS));
            return;
        }
        self.last_us = Some(time_us);
        self.frames += 1;
        // Capture the first frame immediately, then discard any trailing
        // partial interval at EOF. No full-resolution frame has to be kept.
        let count = if let Some(step) = self.step {
            let complete = self.frames / step;
            if complete == MAX_SAMPLES {
                // Ignore an incomplete interval beyond the limit until it
                // completes, at which point Track reports the overflow.
                complete
            } else {
                self.frames.div_ceil(step)
            }
        } else {
            due(time_us, 2)
        };
        self.track.sample(count, |scenes, span| {
            ensure!(
                (1..=4096).contains(&width)
                    && (1..=4096).contains(&height)
                    && gray.len() == width * height,
                "pHash video requires packed gray8 with each side in 1..=4096"
            );
            ensure!(
                thumb.len() == 32 * 32,
                "pHash video requires one 32×32 gray8 thumbnail per sample"
            );
            scenes.push(gray, thumb, span);
            Ok(())
        });
    }

    pub fn status(&self) -> Result<()> {
        self.track.result().map(|_| ())
    }

    pub fn finish(self) -> Result<Value> {
        let mut scenes = self.track.state?;
        if let Some(step) = self.step {
            let complete = self.frames / step;
            scenes.thumbs.truncate(complete);
            scenes.distances.truncate(complete);
        }
        ensure!(self.last_us.is_some(), "no decoded video frames");
        Ok(to_value(scenes.hash()?)?)
    }
}

// Scene detection follows rust-phash-video/src/algorithm.rs. Keep only
// histogram distances and the decoder's thumbnails between frames.
#[derive(Default)]
struct Scenes {
    previous: Option<[u32; 64]>,
    distances: Vec<f32>,
    thumbs: Vec<Arc<[u8]>>,
}

impl Scenes {
    fn push(&mut self, gray: &[u8], thumb: &[u8], span: Range<usize>) {
        let mut bins = [0u32; 64];
        for &y in gray {
            bins[(y >> 2) as usize] += 1;
        }
        let previous = self.previous.replace(bins).unwrap_or([0; 64]);
        let mut distance = 0.0;
        for (a, b) in bins.into_iter().zip(previous) {
            distance += (a as f32 - b as f32).abs();
        }
        if span.len() > 1 {
            let last = self.thumbs.last().unwrap().clone();
            self.thumbs
                .extend(std::iter::repeat_n(last, span.len() - 1));
            self.distances.resize(span.end - 1, 0.0);
        }
        self.thumbs.push(thumb.into());
        self.distances.push(distance);
    }

    fn cut(&self, i: usize) -> bool {
        let d = &self.distances;
        if d[i.saturating_sub(10)..i]
            .iter()
            .chain(&d[i + 1..d.len().min(i + 11)])
            .any(|&other| d[i] <= 2.0 * other)
        {
            return false;
        }
        let window = &d[i.saturating_sub(50)..d.len().min(i + 51)];
        let n = window.len() as f32;
        let mean = window.iter().sum::<f32>() / n;
        let deviation = window.iter().map(|x| (mean - x).abs()).sum::<f32>() / n;
        d[i] > mean + 3.0 * deviation
    }

    fn hash(&self) -> Result<Vec<u64>> {
        let mut start = 0;
        let mut words = Vec::new();
        for end in 1..self.distances.len() {
            if end + 1 < self.distances.len() && !self.cut(end) {
                continue;
            }
            let mut best = start + 1;
            for i in start + 2..end {
                if self.distances[i] < self.distances[best] {
                    best = i;
                }
            }
            // The public API always selects the second sample of a two-frame
            // scene. This lets it do its own blur and DCT on our exact thumbnail.
            let thumb = &self.thumbs[best];
            let pixels: Vec<_> = thumb.iter().flat_map(|&y| [y; 3]).collect();
            let frame = Rgb {
                width: 32,
                height: 32,
                pixels: &pixels,
            };
            let pair = [thumb.as_ref(), thumb.as_ref()].concat();
            let key = phash_video::hash(&[frame, frame], &pair).map_err(anyhow::Error::msg)?;
            ensure!(key.len() == 1, "expected one pHash video keyframe");
            words.push(key[0]);
            start = end;
        }
        Ok(words)
    }
}

type Seconds<T> = Vec<(String, T)>;

// Each one-frame VPDQ call labels its retained frame "0". Restore the actual
// second, preserving low-quality gaps and any repeated sample during a gap.
fn append_second<T: Clone>(
    output: &mut Seconds<T>,
    span: Range<usize>,
    frame: Result<Seconds<T>, &'static str>,
) -> Result<()> {
    let frame = frame.map_err(anyhow::Error::msg)?;
    if span.len() > 1 {
        if let Some((time, hash)) = output.last() {
            if *time == (span.start - 1).to_string() {
                let hash = hash.clone();
                output.extend((span.start..span.end - 1).map(|i| (i.to_string(), hash.clone())));
            }
        }
    }
    if let Some((_, hash)) = frame.into_iter().next() {
        output.push(((span.end - 1).to_string(), hash));
    }
    Ok(())
}

// Most decoded frames need at most one resize. Avoid scheduling empty jobs.
fn run_pair(a: Option<impl FnOnce() + Send>, b: Option<impl FnOnce() + Send>) {
    match (a, b) {
        (Some(a), Some(b)) => {
            rayon::join(a, b);
        }
        (Some(a), None) => a(),
        (None, Some(b)) => b(),
        (None, None) => {}
    }
}

pub struct Video {
    names: Vec<&'static str>,
    last_us: Option<i64>,
    invalid: Option<&'static str>,
    tmk: Track<Frames>,
    rgb: Track<Frames>,
    jpeg: Track<Frames>,
    pdq: Track<Seconds<Vec<String>>>,
    meta: Track<Seconds<String>>,
}

impl Video {
    pub fn new(names: &[&'static str]) -> Self {
        let enabled = |name| names.contains(&name);
        Self {
            names: names
                .iter()
                .copied()
                .filter(|n| !matches!(*n, "mpeg7" | "phash-video") && NAMES.contains(n))
                .collect(),
            last_us: None,
            invalid: None,
            tmk: Track::new(enabled("tmk")),
            rgb: Track::new(enabled("videohash")),
            jpeg: Track::new(enabled("videohash-jpeg")),
            pdq: Track::new(enabled("vpdq")),
            meta: Track::new(enabled("vpdq-meta")),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    pub fn push(&mut self, rgb: &Rgb<'_>, time_us: i64) {
        if self.invalid.is_some() || self.names.is_empty() {
            return;
        }
        if !ordered(self.last_us, time_us) {
            self.invalid = Some(INVALID_PTS);
            return;
        }
        if rgb.width == 0
            || rgb.height == 0
            || rgb
                .width
                .checked_mul(rgb.height)
                .and_then(|n| n.checked_mul(3))
                != Some(rgb.pixels.len())
        {
            self.invalid = Some("invalid RGB video frame");
            return;
        }
        self.last_us = Some(time_us);
        let tmk_count = due(time_us, 15);
        let count = due(time_us, 1);
        let want_tmk = self.tmk.wants(tmk_count);
        let want_hash = self.rgb.wants(count) || self.jpeg.wants(count);
        let want_pdq = self.pdq.wants(count) || self.meta.wants(count);
        let sample_tmk = || {
            self.tmk.sample(tmk_count, |frames, span| {
                frames.push(pixels::rgb_bicubic(rgb, 64, 64), span)
            });
        };
        let sample_hash = || {
            let scaled = pixels::rgb_bicubic(rgb, 144, 144);
            self.jpeg.sample(count, |frames, span| {
                let mut bytes = Vec::new();
                JpegEncoder::new_with_quality(&mut bytes, 90).encode(
                    &scaled,
                    144,
                    144,
                    ExtendedColorType::Rgb8,
                )?;
                frames.push(bytes, span)
            });
            self.rgb
                .sample(count, |frames, span| frames.push(scaled, span));
        };
        let sample_pdq = || {
            let longest = rgb.width.max(rgb.height);
            let scaled;
            let frame = if longest <= 512 {
                *rgb
            } else {
                let fit = |side: usize| {
                    ((side as u128 * 512 + (longest / 2) as u128) / longest as u128).max(1) as usize
                };
                let (width, height) = (fit(rgb.width), fit(rgb.height));
                scaled = pixels::rgb_bicubic(rgb, width, height);
                Rgb {
                    width,
                    height,
                    pixels: &scaled,
                }
            };
            run_pair(
                self.pdq.wants(count).then_some(|| {
                    self.pdq.sample(count, |out, span| {
                        append_second(out, span, vpdq::hash(&[frame], &[]))
                    })
                }),
                self.meta.wants(count).then_some(|| {
                    self.meta.sample(count, |out, span| {
                        append_second(out, span, vpdq::hash_threat_exchange(&[frame], &[]))
                    })
                }),
            );
        };

        // Join independent resizes before the decoder reuses the source buffer.
        run_pair(
            want_tmk.then_some(sample_tmk),
            (want_hash || want_pdq).then_some(|| {
                run_pair(
                    want_hash.then_some(sample_hash),
                    want_pdq.then_some(sample_pdq),
                )
            }),
        );
    }

    fn result(&self, name: &str) -> Result<Value> {
        if let Some(error) = self.invalid {
            bail!(error);
        }
        ensure!(self.last_us.is_some(), "no decoded video frames");
        match name {
            "tmk" => {
                let bytes =
                    tmk::hash(&self.tmk.result()?.rgb(64), &[]).map_err(anyhow::Error::msg)?;
                Ok(Value::String(STANDARD.encode(bytes)))
            }
            "videohash" => {
                let hashes = videohash::hash(&self.rgb.result()?.rgb(144), &[])
                    .map_err(anyhow::Error::msg)?;
                Ok(to_value(hashes)?)
            }
            "videohash-jpeg" => {
                let frames: Vec<_> = self
                    .jpeg
                    .result()?
                    .buffers
                    .iter()
                    .map(AsRef::as_ref)
                    .collect();
                Ok(to_value(
                    videohash::hash_jpeg(&frames).map_err(anyhow::Error::msg)?,
                )?)
            }
            "vpdq" => Ok(to_value(self.pdq.result()?)?),
            "vpdq-meta" => Ok(to_value(self.meta.result()?)?),
            _ => bail!("unsupported video profile {name}"),
        }
    }

    pub fn finish(self) -> Vec<Outcome> {
        self.names
            .par_iter()
            .map(|&name| (name, self.result(name)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(side: usize, pixels: &[u8]) -> Rgb<'_> {
        Rgb {
            width: side,
            height: side,
            pixels,
        }
    }

    fn ramp(side: usize) -> Vec<u8> {
        (0..side * side)
            .flat_map(|i| [(13 * (i % side)) as u8, (5 * (i % side)) as u8, 0])
            .collect()
    }

    #[test]
    fn streaming_phash_matches_whole_two_scene_clip() {
        // Same two scenes as the FFV1 golden vector in rust-phash-video.
        let mut thumbnails = Vec::new();
        let mut pixels = Vec::new();
        for i in 0..50 {
            for y in 0..32 {
                for x in 0..32 {
                    let v = ((x * 37 + y * 17 + x * y) % 128) as u8;
                    let gray = if i < 25 { v } else { 255 - v };
                    thumbnails.push(gray);
                    pixels.extend([gray; 3]);
                }
            }
        }
        let frames: Vec<_> = pixels
            .chunks_exact(3 * 32 * 32)
            .map(|pixels| square(32, pixels))
            .collect();
        let expected = phash_video::hash(&frames, &thumbnails).unwrap();
        assert_eq!(expected, [0x15b370e86ae1393d, 0xea4c8f07951ec6c3]);
        let mut video = PhashVideo::new(None);
        for (i, gray) in thumbnails.chunks_exact(1024).enumerate() {
            video.push(gray, 32, 32, gray, i as i64 * 500_000);
        }
        assert_eq!(video.finish().unwrap(), to_value(expected).unwrap());
    }

    #[test]
    fn phash_uses_external_thumbnail_and_repeats_it_for_missing_samples() {
        let thumb: Vec<_> = (0..1024).map(|i| (i * 37) as u8).collect();
        let black = [0; 1024];
        let mut video = PhashVideo::new(None);
        video.push(&[0; 48], 8, 6, &thumb, 0);
        video.push(&[0; 48], 8, 6, &black, 499_999);
        video.push(&[0; 48], 8, 6, &black, 1_000_000);
        let frame = Rgb {
            width: 8,
            height: 6,
            pixels: &[0; 48 * 3],
        };
        let thumbs = [thumb.as_slice(), &thumb, &black].concat();
        let expected = phash_video::hash(&[frame; 3], &thumbs).unwrap();
        assert_ne!(expected, [0]);
        assert_eq!(video.finish().unwrap(), to_value(expected).unwrap());
        assert!(Video::new(&["phash-video"]).finish().is_empty());
    }

    #[test]
    fn phash_counts_only_complete_frame_intervals() {
        // At 30 fps, the first two frames to use are 0 and 15. Until
        // frame 29 arrives, only one sample is complete, so there is no cut.
        for (frames, expected_words) in [(14, 0), (15, 0), (29, 0), (30, 1), (31, 1)] {
            let mut video = PhashVideo::new(Some(15));
            let thumb: Vec<_> = (0..1024).map(|i| (i * 37) as u8).collect();
            for i in 0..frames {
                video.push(&[0], 1, 1, &thumb, i * 1_000_000 / 30);
            }
            assert_eq!(
                video.finish().unwrap().as_array().unwrap().len(),
                expected_words
            );
        }
    }

    #[test]
    fn phash_allows_the_exact_cap_and_rejects_an_extra_complete_interval() {
        for step in [1, 2] {
            let mut video = PhashVideo::new(Some(step));
            for frame in 0..(MAX_SAMPLES + 1) * step {
                video.push(&[0], 1, 1, &[0; 1024], frame as i64);
                if frame + 1 >= MAX_SAMPLES * step && frame + 1 < (MAX_SAMPLES + 1) * step {
                    assert_eq!(video.track.result().unwrap().thumbs.len(), MAX_SAMPLES);
                }
            }
            assert!(video.finish().is_err());
        }
    }

    #[test]
    fn phash_rejects_missing_or_malformed_planes() {
        for (w, h, len, thumb_len) in [
            (0, 32, 0, 1024),
            (4097, 1, 4097, 1024),
            (32, 32, 1023, 1024),
            (1, 1, 1, 1023),
            (1, 1, 1, 1025),
        ] {
            let mut video = PhashVideo::new(None);
            video.push(&vec![0; len], w, h, &vec![0; thumb_len], 0);
            assert!(video.finish().is_err());
        }
    }

    #[test]
    fn vpdq_preserves_filtered_seconds_and_gaps() {
        let data = ramp(64);
        let pattern = square(64, &data);
        let blank = square(64, &[0; 64 * 64 * 3]);
        let mut video = Video::new(&["vpdq", "vpdq-meta"]);
        video.push(&pattern, 0);
        video.push(&blank, 999_999);
        video.push(&blank, 2_000_000);
        video.push(&pattern, 4_000_000);
        let expected = [pattern, pattern, blank, blank, pattern];
        let pdq = vpdq::hash(&expected, &[]).unwrap();
        let meta = vpdq::hash_threat_exchange(&expected, &[]).unwrap();
        assert_eq!(pdq.len(), 3);
        assert_eq!(meta.len(), 3);
        let results = video.finish();
        assert_eq!(results[0].1.as_ref().unwrap(), &to_value(pdq).unwrap());
        assert_eq!(results[1].1.as_ref().unwrap(), &to_value(meta).unwrap());
    }

    #[test]
    fn mpeg7_samples_luma_lazily_and_skips_zero_confidence() {
        let y: Vec<_> = (0..32 * 32).map(|i| (i * 37) as u8).collect();
        let pixels: Vec<_> = y.iter().flat_map(|&n| [n; 3]).collect();
        let pattern = square(32, &pixels);
        let blank = square(32, &[0; 32 * 32 * 3]);
        let expected = mpeg7::hash(&[pattern, pattern, blank, blank, pattern], &[]).unwrap();
        assert_eq!(expected.len(), 3);
        let mut mpeg = Mpeg7::new();
        mpeg.push(32, 32, 0, || Cow::Borrowed(&y));
        mpeg.push(32, 32, 999_999, || panic!("not a sampled frame"));
        mpeg.push(32, 32, 2_000_000, || Cow::Owned(vec![0; 1024]));
        mpeg.push(32, 32, 4_000_000, || Cow::Borrowed(&y));
        assert_eq!(mpeg.finish().unwrap(), to_value(expected).unwrap());
        assert!(Video::new(&["mpeg7"]).finish().is_empty());
        assert!(mpeg7_frame(&[], 32, 32).is_err());
        assert!(mpeg7_frame(&y, 16, 64).is_err());
    }

    #[test]
    fn tmk_rounds_target_pts_and_repeats_missing_samples() {
        let data = ramp(64);
        let a = square(64, &data);
        let b = square(64, &[0; 64 * 64 * 3]);
        let mut video = Video::new(&["tmk"]);
        video.push(&a, 0);
        video.push(&b, 66_666);
        video.push(&b, 66_667);
        video.push(&a, 133_333);
        video.push(&b, 333_333);
        let expected = tmk::hash(&[a, b, a, a, a, b], &[]).unwrap();
        let actual = video.finish().pop().unwrap().1.unwrap();
        assert_eq!(STANDARD.decode(actual.as_str().unwrap()).unwrap(), expected);
        assert_eq!(due(66_666, 15), 1);
        assert_eq!(due(66_667, 15), 2);
        assert_eq!(due(133_333, 15), 3);
        assert_eq!(due(1_000_000, 15), 16);
        assert_eq!(due(i64::MAX, 15), MAX_SAMPLES + 1);
    }

    #[test]
    fn videohash_preserves_rgb_and_encodes_the_jpeg_profile() {
        let data = ramp(144);
        let frame = square(144, &data);
        let mut video = Video::new(&["videohash", "videohash-jpeg"]);
        video.push(&frame, 0);
        video.push(&frame, 1_000_000);
        let actual = video.finish();
        let mut encoded = Vec::new();
        JpegEncoder::new_with_quality(&mut encoded, 90)
            .encode(&data, 144, 144, ExtendedColorType::Rgb8)
            .unwrap();
        let rgb = videohash::hash(&[frame, frame], &[]).unwrap();
        let jpeg = videohash::hash_jpeg(&[&encoded, &encoded]).unwrap();
        assert_eq!(actual[0].1.as_ref().unwrap(), &to_value(rgb).unwrap());
        assert_eq!(actual[1].1.as_ref().unwrap(), &to_value(jpeg).unwrap());
    }

    #[test]
    fn profile_failures_are_local_and_never_truncate_to_success() {
        let mut video = Video::new(&["tmk", "vpdq", "vpdq-meta"]);
        let tiny = square(1, &[0; 3]);
        video.push(&tiny, 0);
        video.push(&tiny, 1_100_000_000);
        let actual = video.finish();
        assert!(actual[0].1.is_err()); // more than 16,384 TMK samples
        assert_eq!(actual[1].1.as_ref().unwrap(), &serde_json::json!([]));
        assert!(actual[2].1.is_err()); // too small for the Meta variant
        let mut frames = Frames {
            bytes: MAX_FRAME_BYTES,
            ..Frames::default()
        };
        assert!(frames.push(vec![0], 0..1).is_err());
    }

    #[test]
    fn reject_empty_input_and_out_of_order_timestamps() {
        assert!(Mpeg7::new().finish().is_err());
        assert!(PhashVideo::new(None).finish().is_err());
        assert!(Video::new(NAMES).finish().iter().all(|(_, v)| v.is_err()));
        let mut mpeg = Mpeg7::new();
        mpeg.push(32, 32, 5, || panic!("nonzero first timestamp"));
        assert!(mpeg.finish().is_err());
        let mut phash = PhashVideo::new(None);
        let mut video = Video::new(&["vpdq"]);
        for t in [0, 10, 9] {
            phash.push(&[0], 1, 1, &[0; 1024], t);
            video.push(&square(1, &[0; 3]), t);
        }
        assert!(phash.finish().is_err());
        assert!(video.finish()[0].1.is_err());
    }
}
