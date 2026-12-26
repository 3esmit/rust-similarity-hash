use std::{
    fs::File,
    io::Read,
    num::{NonZeroU64, NonZeroUsize},
    path::{Path, PathBuf},
};

use anyhow::{bail, ensure, Context, Result};
use clap::{Parser, ValueEnum};

use crate::{media, profiles, video};

#[derive(Parser)]
#[command(version, about, arg_required_else_help = true)]
pub struct Cli {
    /// One local file. Results are streamed as JSON Lines to stdout.
    #[arg(required_unless_present = "list")]
    pub file: Option<PathBuf>,

    /// List the profile names accepted by --only.
    #[arg(long, exclusive = true)]
    pub list: bool,

    /// Override content detection, e.g. to decode an animated GIF as video.
    #[arg(long, value_enum, default_value_t = Kind::Auto)]
    pub kind: Kind,

    /// Run only these profiles or groups (image, video, audio, text).
    #[arg(long, value_delimiter = ',', value_name = "NAME,...")]
    only: Vec<String>,

    /// Image hashes on video: every frame, identical runs, or disabled.
    #[arg(long, value_enum, default_value_t = Frames::All)]
    pub frames: Frames,

    /// Compute image hashes on video frames 0, N, 2N, ... (requires --frames all).
    #[arg(long, default_value = "1", value_name = "N")]
    pub every: NonZeroU64,

    /// Rayon workers scheduling profiles (default: available CPU parallelism).
    #[arg(short, long, value_name = "N")]
    pub jobs: Option<NonZeroUsize>,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum Kind {
    Auto,
    Image,
    Text,
    Video,
    Audio,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum Frames {
    All,
    Ranges,
    Off,
}

pub enum Input {
    Image,
    Text,
    Video(media::Streams),
    Audio(usize),
}

pub fn detect(path: &Path, kind: Kind) -> Result<Input> {
    let mut file = File::open(path).context("could not open input")?;
    ensure!(file.metadata()?.is_file(), "expected a regular file");
    match kind {
        Kind::Image => return Ok(Input::Image),
        Kind::Text => return Ok(Input::Text),
        Kind::Auto => {
            let mut prefix = Vec::new();
            file.by_ref().take(8192).read_to_end(&mut prefix)?;
            ensure!(!prefix.is_empty(), "empty input");
            if let Ok(format) = image::guess_format(&prefix) {
                // The two-byte magic numbers for BMP and PNM are also
                // common text prefixes, e.g. "BMP files" or "P2P networks".
                let image = match format {
                    image::ImageFormat::Bmp => prefix.contains(&0),
                    image::ImageFormat::Pnm => prefix.get(2).is_some_and(u8::is_ascii_whitespace),
                    _ => format.reading_enabled(),
                };
                if image {
                    return Ok(Input::Image);
                }
            }
            // A multibyte character can straddle the probe boundary.
            if !prefix.contains(&0)
                && !matches!(std::str::from_utf8(&prefix), Err(e) if e.error_len().is_some())
            {
                return Ok(Input::Text);
            }
        }
        Kind::Video | Kind::Audio => {}
    }
    let streams = media::probe(path)?;
    if streams.video.is_some() && kind != Kind::Audio {
        return Ok(Input::Video(streams));
    }
    ensure!(kind != Kind::Video, "no video stream found");
    Ok(Input::Audio(
        streams.audio.context("no audio stream found")?,
    ))
}

const GROUPS: [(&str, &[&str]); 4] = [
    ("image", profiles::IMAGE),
    ("video", video::NAMES),
    ("audio", profiles::AUDIO),
    ("text", profiles::TEXT),
];

pub fn list() {
    for (group, names) in GROUPS {
        println!("{group} ({}): {}", names.len(), names.join(", "));
    }
}

#[derive(Default)]
pub struct Plan {
    pub image: Vec<&'static str>,
    pub video: Vec<&'static str>,
    pub audio: Vec<&'static str>,
    pub text: Vec<&'static str>,
}

impl Cli {
    pub fn plan(&self, input: &Input) -> Result<Plan> {
        let is_video = matches!(input, Input::Video(_));
        let use_frames = is_video && self.frames != Frames::Off;
        let has_audio = matches!(input, Input::Audio(_))
            || matches!(input, Input::Video(s) if s.audio.is_some());
        ensure!(
            is_video || self.frames == Frames::All,
            "--frames requires video input"
        );
        let mut plan = Plan::default();
        let mut matched = vec![false; self.only.len()];
        for (group, names) in GROUPS {
            let destination = match group {
                "image" if matches!(input, Input::Image) || use_frames => &mut plan.image,
                "text" if matches!(input, Input::Text) => &mut plan.text,
                "audio" if has_audio => &mut plan.audio,
                "video" if is_video => &mut plan.video,
                _ => continue,
            };
            for &name in names {
                let mut include = self.only.is_empty();
                for (i, requested) in self.only.iter().enumerate() {
                    if requested == group || requested == name {
                        matched[i] = true;
                        include = true;
                    }
                }
                if include {
                    destination.push(name);
                }
            }
        }
        if let Some(index) = matched.iter().position(|ok| !ok) {
            bail!(
                "unknown or inapplicable profile '{}' for this input and frame mode (see --list)",
                self.only[index]
            );
        }
        if self.frames == Frames::Ranges {
            ensure!(
                !plan.image.is_empty(),
                "--frames ranges requires image profiles"
            );
        }
        if self.every.get() != 1 {
            ensure!(
                is_video && self.frames == Frames::All && !plan.image.is_empty(),
                "--every requires video image profiles with --frames all"
            );
        }
        Ok(plan)
    }
}
