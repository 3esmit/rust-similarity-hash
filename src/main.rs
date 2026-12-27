#![forbid(unsafe_code)]

mod cli;
mod media;
mod output;
mod profiles;
mod video;

use std::{borrow::Cow, fs, path::Path};

use anyhow::{anyhow, ensure, Context, Result};
use clap::Parser;
use image::{DynamicImage, ImageDecoder, ImageReader};
use perceptual_core::{pixels, Rgb};
use rayon::prelude::*;
use serde_json::Value;

use cli::{Cli, Frames, Input, Plan};
use output::{Output, Position, Ranges, Size};
use video::{Mpeg7, PhashVideo, Video};

type Outcome = (&'static str, Result<Value>);

fn parallel(names: &[&'static str], hash: impl Fn(&str) -> Result<Value> + Sync) -> Vec<Outcome> {
    names.par_iter().map(|&name| (name, hash(name))).collect()
}

// Both still images and video frames pass through this exact same function.
// Preserve pixels within the core's input limits and resize larger inputs once.
fn photo(rgb: Rgb<'_>, names: &[&'static str]) -> (Size, Vec<Outcome>) {
    let longest = rgb.width.max(rgb.height);
    let scaled;
    let image = if longest <= 1024 {
        rgb
    } else {
        let fit = |n: usize| ((n * 1024 + longest / 2) / longest).max(1);
        let (width, height) = (fit(rgb.width), fit(rgb.height));
        scaled = pixels::rgb_lanczos(&rgb, width, height);
        Rgb {
            width,
            height,
            pixels: &scaled,
        }
    };
    let size = Size {
        width: image.width,
        height: image.height,
    };
    (size, parallel(names, |name| profiles::image(name, &image)))
}

fn still(path: &Path, plan: &Plan, out: &mut Output) -> Result<()> {
    let mut decoder = ImageReader::open(path)?
        .with_guessed_format()?
        .into_decoder()?;
    let (width, height) = decoder.dimensions();
    let count = u64::from(width) * u64::from(height);
    ensure!(
        (1..=67_108_864).contains(&count),
        "expected a non-empty image of at most 67,108,864 pixels"
    );
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    let image = image.into_rgb8();
    let rgb = Rgb {
        width: image.width() as usize,
        height: image.height() as usize,
        pixels: image.as_raw(),
    };
    let (size, outcomes) = photo(rgb, &plan.image);
    out.batch("image", Some(size), None, outcomes)
}

fn audio(path: &Path, stream: usize, names: &[&'static str]) -> Vec<Outcome> {
    // The two signed-PCM profiles share a single decode, even when they
    // run on different workers. Decode only formats that were requested.
    let group = |bark: bool| {
        let selected: Vec<_> = names
            .iter()
            .copied()
            .filter(|&name| (name == "bark") == bark)
            .collect();
        if selected.is_empty() {
            return Vec::new();
        }
        let pcm = media::pcm(path, stream, bark);
        parallel(&selected, |name| {
            let samples = pcm.as_ref().map_err(|e| anyhow!("{e:#}"))?;
            profiles::audio(name, samples)
        })
    };
    let (mut signed, float) = rayon::join(|| group(false), || group(true));
    signed.extend(float);
    signed
}

fn native_mpeg7(path: &Path, stream: usize) -> Result<Value> {
    let mut track = Mpeg7::new();
    media::luma(path, stream, |plane, width, height, time_us| {
        track.push(width, height, time_us, || Cow::Borrowed(plane));
        track.status()
    })?;
    track.finish()
}

fn phash_video(path: &Path, stream: usize, step: Option<usize>) -> Result<Value> {
    let mut track = PhashVideo::new(step);
    media::phash(path, stream, |gray, width, height, thumbnail, time_us| {
        track.push(gray, width, height, thumbnail, time_us);
        track.status()
    })?;
    track.finish()
}

fn visual(
    path: &Path,
    stream: usize,
    streams: &media::Streams,
    cli: &Cli,
    plan: &Plan,
    out: &mut Output,
) -> Result<Vec<Outcome>> {
    let native_luma = streams.native_luma;
    let mpeg = plan.video.contains(&"mpeg7");
    let (rgb, (y, phash)) = rayon::join(
        || -> Result<Vec<Outcome>> {
            let mut video = Video::new(&plan.video);
            let mut gray = (mpeg && !native_luma).then(Mpeg7::new);
            let native = !video.is_empty() || gray.is_some();
            if !native && plan.image.is_empty() {
                return Ok(Vec::new());
            }
            let mut ranges = Ranges::default();
            let mut frame = 0_u64;
            media::frames(path, stream, |rgb, time_us| {
                let sample = !plan.image.is_empty() && frame.is_multiple_of(cli.every.get());
                let mut update = || {
                    video.push(&rgb, time_us);
                    if let Some(mpeg) = &mut gray {
                        mpeg.push(rgb.width, rgb.height, time_us, || {
                            Cow::Owned(pixels::gray(&rgb))
                        });
                    }
                };
                if sample {
                    let image = || photo(rgb, &plan.image);
                    let (size, hashes) = if native {
                        rayon::join(update, image).1
                    } else {
                        image()
                    };
                    let at = Position { frame, time_us };
                    if cli.frames == Frames::Ranges {
                        ranges.push(out, size, at, hashes)?;
                    } else {
                        out.batch("frame", Some(size), Some(at), hashes)?;
                    }
                } else if native {
                    update();
                }
                frame += 1;
                Ok(())
            })?;
            ranges.finish(out)?;
            let mut outcomes = video.finish();
            if let Some(mpeg) = gray {
                outcomes.push(("mpeg7", mpeg.finish()));
            }
            Ok(outcomes)
        },
        || {
            rayon::join(
                || (mpeg && native_luma).then(|| ("mpeg7", native_mpeg7(path, stream))),
                || {
                    plan.video
                        .contains(&"phash-video")
                        .then(|| ("phash-video", phash_video(path, stream, streams.phash_step)))
                },
            )
        },
    );
    let mut outcomes = rgb?;
    outcomes.extend(y);
    outcomes.extend(phash);
    Ok(outcomes)
}

fn run(path: &Path, cli: &Cli) -> Result<()> {
    let path = path
        .canonicalize()
        .context("could not resolve input path")?;
    let input = cli::detect(&path, cli.kind)?;
    let plan = cli.plan(&input)?;
    let mut out = Output::new();
    match input {
        Input::Image => still(&path, &plan, &mut out)?,
        Input::Text => {
            let input = fs::read_to_string(&path).context("expected UTF-8 text")?;
            ensure!(!input.contains('\0'), "unexpected NUL in text");
            let outcomes = parallel(&plan.text, |name| profiles::text(name, &input));
            out.batch("text", None, None, outcomes)?;
        }
        Input::Audio(stream) => {
            out.batch("audio", None, None, audio(&path, stream, &plan.audio))?
        }
        Input::Video(streams) => {
            let stream = streams.video.context("no video stream found")?;
            let (video, audio) = rayon::join(
                || visual(&path, stream, &streams, cli, &plan, &mut out),
                || {
                    streams
                        .audio
                        .filter(|_| !plan.audio.is_empty())
                        .map(|index| audio(&path, index, &plan.audio))
                },
            );
            let video = video?;
            if !video.is_empty() {
                out.batch("video", None, None, video)?;
            }
            if let Some(audio) = audio {
                out.batch("audio", None, None, audio)?;
            }
        }
    }
    out.finish()
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.list {
        return cli::list();
    }
    let path = cli.file.as_deref().context("expected an input file")?;
    let mut pool = rayon::ThreadPoolBuilder::new();
    if let Some(jobs) = cli.jobs {
        ensure!(jobs.get() <= 1024, "--jobs cannot exceed 1024");
        pool = pool.num_threads(jobs.get());
    }
    pool.build()?
        .install(|| run(path, &cli))
        .with_context(|| format!("processing {}", path.display()))
}
