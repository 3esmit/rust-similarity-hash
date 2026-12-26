//! Local media decoding. The hash implementations only see raw samples.
use anyhow::{anyhow, ensure, Context, Result};
use perceptual_core::Rgb;
use serde::Deserialize;
use std::{
    io::{BufRead, BufReader, Read},
    path::Path,
    process::{Child, ChildStdout, Command, Stdio},
    sync::mpsc::{self, Receiver, SyncSender},
    thread,
    time::Duration,
};

const MAX_PIXELS: usize = 33_554_432;
const MAX_EDGE: usize = 8192;
const MAX_SECONDS: usize = 2 * 60 * 60;

pub struct Streams {
    pub video: Option<usize>,
    pub audio: Option<usize>,
    pub native_luma: bool,
    pub phash_step: Option<usize>,
}

#[derive(Deserialize)]
struct Stream {
    index: usize,
    codec_type: Option<String>,
    pix_fmt: Option<String>,
    r_frame_rate: Option<String>,
    #[serde(default)]
    disposition: Disposition,
}

#[derive(Default, Deserialize)]
struct Disposition {
    #[serde(default)]
    attached_pic: u8,
}

// libpHash samples the first frame of each complete round(fps / 2)
// interval. Round positive half-integers up without floating-point error.
fn phash_step(rate: &str) -> Option<usize> {
    let (n, d) = rate.split_once('/')?;
    let n = u64::from(n.parse::<u32>().ok()?);
    let d = u64::from(d.parse::<u32>().ok()?);
    if n == 0 || d == 0 {
        return None;
    }
    usize::try_from(((n + d) / (2 * d)).max(1)).ok()
}

fn streams(json: &[u8]) -> Result<Streams> {
    #[derive(Deserialize)]
    struct Probe {
        streams: Vec<Stream>,
    }
    let probe: Probe = serde_json::from_slice(json).context("invalid ffprobe stream list")?;
    let find = |kind| {
        probe
            .streams
            .iter()
            .find(|s| s.codec_type.as_deref() == Some(kind) && s.disposition.attached_pic == 0)
    };
    let video = find("video");
    let native_luma = video.and_then(|s| s.pix_fmt.as_deref()).is_some_and(|fmt| {
        // High-depth planar formats end in a depth and byte order, e.g. yuv420p10le.
        (fmt.starts_with("yuv") && fmt.ends_with('p'))
            || matches!(
                fmt,
                "gray"
                    | "ya8"
                    | "nv12"
                    | "nv21"
                    | "nv16"
                    | "nv24"
                    | "nv42"
                    | "yuyv422"
                    | "uyvy422"
                    | "yvyu422"
            )
    });
    Ok(Streams {
        video: video.map(|s| s.index),
        audio: find("audio").map(|s| s.index),
        native_luma,
        phash_step: video
            .and_then(|s| s.r_frame_rate.as_deref())
            .and_then(phash_step),
    })
}

fn command(tool: &str, path: &Path) -> Result<Command> {
    // Absolute local filenames also disambiguate '-' and URL-like filenames.
    let path = path
        .canonicalize()
        .context("cannot resolve local media file")?;
    ensure!(path.is_file(), "expected a regular local media file");
    let mut cmd = Command::new(tool);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .args(["-v", "error", "-protocol_whitelist", "file", "-max_pixels"])
        .arg(MAX_PIXELS.to_string());
    if tool == "ffmpeg" {
        cmd.args([
            "-nostdin",
            "-xerror",
            "-filter_threads",
            "1",
            "-threads",
            "2",
        ]);
    }
    cmd.arg("-i").arg(path);
    Ok(cmd)
}

// Reap the decoder even when the visitor returns early or unwinds.
struct Decoder(Child);

impl Drop for Decoder {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Plane {
    Rgb,
    Luma,
    Scene,
}

struct FrameInfo {
    width: usize,
    height: usize,
    gray: bool,
    pts: i64,
}

fn frame_info(line: &str, plane: Plane) -> Result<Option<FrameInfo>> {
    let Some((_, fields)) = line
        .strip_prefix("[showinfo@rsh @ ")
        .and_then(|s| s.split_once("] n:"))
    else {
        return Ok(None);
    };
    // Read the integer PTS in the filter's microsecond time base. The printed
    // pts_time field rounds to a few significant figures on longer videos.
    let field = |name: &str| {
        fields
            .split_once(name)
            .and_then(|(_, tail)| tail.split_ascii_whitespace().next())
            .with_context(|| format!("missing FFmpeg frame field {name}"))
    };
    let pts = field(" pts:")?
        .parse::<i64>()
        .context("invalid video timestamp")?;
    let (w, h) = field(" s:")?
        .split_once('x')
        .context("missing frame dimensions")?;
    let width = w.parse()?;
    let height = h.parse()?;
    // Scene frames carry a thumbnail in a 32-pixel margin on each axis.
    let pad = if plane == Plane::Scene { 32 } else { 0 };
    ensure!(
        (1 + pad..=MAX_EDGE + pad).contains(&width)
            && (1 + pad..=MAX_EDGE + pad).contains(&height)
            && (width - pad) * (height - pad) <= MAX_PIXELS,
        "unsupported frame dimensions {width}x{height}"
    );
    let fmt = field(" fmt:")?;
    ensure!(
        matches!(fmt, "rgb24" | "gray"),
        "unexpected pixel format {fmt}"
    );
    Ok(Some(FrameInfo {
        width,
        height,
        gray: fmt == "gray",
        pts,
    }))
}

// Drain stderr independently of the visitor. Bound both individual log lines
// and diagnostics, even for videos carrying large amounts of side data.
fn messages(
    input: impl Read,
    timestamps: Option<(Plane, SyncSender<FrameInfo>)>,
) -> Result<String> {
    let mut input = BufReader::new(input);
    let mut errors = Vec::new();
    let mut buf = Vec::new();
    loop {
        buf.clear();
        if input.by_ref().take(8192).read_until(b'\n', &mut buf)? == 0 {
            break;
        }
        if let Some((plane, tx)) = &timestamps {
            if let Some(info) = frame_info(&String::from_utf8_lossy(&buf), *plane)? {
                tx.try_send(info)
                    .context("video timestamp queue overflow or disconnect")?;
                continue;
            }
            if buf.starts_with(b"[showinfo@rsh @ ") {
                continue;
            }
        }
        errors.extend_from_slice(&buf);
        if errors.len() > 4096 {
            errors.drain(..errors.len() - 4096);
        }
    }
    Ok(String::from_utf8_lossy(&errors).trim().to_owned())
}

fn decode<T>(
    cmd: &mut Command,
    video: Option<Plane>,
    read: impl FnOnce(ChildStdout, &Receiver<FrameInfo>) -> Result<T>,
) -> Result<T> {
    let tool = cmd.get_program().to_string_lossy().into_owned();
    let mut child = Decoder(
        cmd.spawn()
            .with_context(|| format!("failed to run {tool}"))?,
    );
    let out = child.0.stdout.take().context("missing media output pipe")?;
    let err = child.0.stderr.take().context("missing media error pipe")?;
    // Output backpressure normally limits the queue to a few timestamps.
    // Never block the stderr reader waiting for a mismatched pixel stream.
    let (tx, rx) = mpsc::sync_channel(if video.is_some() { 16384 } else { 0 });
    let drain = thread::Builder::new().spawn(move || messages(err, video.map(|p| (p, tx))))?;
    let result = read(out, &rx);
    if result.is_err() {
        let _ = child.0.kill();
    }
    let status = child.0.wait()?;
    let diagnostics = drain
        .join()
        .map_err(|_| anyhow!("media stderr reader panicked"))?;
    let errors = diagnostics?;
    let value = result?;
    ensure!(status.success(), "{tool} failed ({status}): {errors}");
    ensure!(
        rx.try_recv().is_err(),
        "more timestamps than decoded frames"
    );
    Ok(value)
}

fn limited(cmd: &mut Command, limit: usize, label: &str) -> Result<Vec<u8>> {
    decode(cmd, None, |out, _| {
        let mut bytes = Vec::new();
        out.take(limit as u64 + 1).read_to_end(&mut bytes)?;
        ensure!(bytes.len() <= limit, "{label} exceeds {limit} bytes");
        Ok(bytes)
    })
}

pub fn probe(path: &Path) -> Result<Streams> {
    let mut cmd = command("ffprobe", path)?;
    cmd.args([
        "-show_entries",
        "stream=index,codec_type,pix_fmt,r_frame_rate:stream_disposition=attached_pic",
        "-of",
        "json",
    ]);
    streams(&limited(&mut cmd, 4 * 1024 * 1024, "stream metadata")?)
}

pub fn pcm(path: &Path, stream: usize, bark: bool) -> Result<Vec<u8>> {
    let (rate, bytes, format) = if bark {
        (8000, 4, "f32le")
    } else {
        (11025, 2, "s16le")
    };
    let mut cmd = command("ffmpeg", path)?;
    cmd.arg("-map")
        .arg(format!("0:{stream}"))
        .args(["-vn", "-sn", "-dn", "-ac", "1", "-ar"])
        .arg(rate.to_string())
        .arg("-c:a")
        .arg(format!("pcm_{format}"))
        .args(["-f", format, "pipe:1"]);
    let data = limited(
        &mut cmd,
        MAX_SECONDS * rate * bytes,
        "decoded audio (2 h limit)",
    )?;
    ensure!(
        !data.is_empty() && data.len() % bytes == 0,
        "missing or incomplete PCM samples"
    );
    Ok(data)
}

fn read_frames(
    out: impl Read,
    timestamps: &Receiver<FrameInfo>,
    gray: bool,
    mut visit: impl FnMut(&mut [u8], usize, usize, i64) -> Result<()>,
) -> Result<bool> {
    let mut input = BufReader::new(out);
    let mut pixels = Vec::new();
    let mut first = None;
    let mut last = 0;
    while !input.fill_buf()?.is_empty() {
        // showinfo writes the metadata before any of this frame's bytes.
        // Wait only after receiving pixels, so slow decoding cannot time out.
        let info = timestamps
            .recv_timeout(Duration::from_secs(5))
            .context("missing timestamp for decoded frame")?;
        ensure!(info.gray == gray, "unexpected video pixel format");
        let size = info.width * info.height * if gray { 1 } else { 3 };
        if size > pixels.len() {
            pixels.try_reserve_exact(size - pixels.len())?;
        }
        pixels.resize(size, 0);
        input
            .read_exact(&mut pixels)
            .context("truncated video frame")?;
        let time = info
            .pts
            .checked_sub(*first.get_or_insert(info.pts))
            .context("video timestamp overflow")?;
        ensure!(time >= last, "video presentation timestamps went backwards");
        visit(&mut pixels, info.width, info.height, time)?;
        last = time;
    }
    Ok(first.is_some())
}

fn video(
    path: &Path,
    stream: usize,
    plane: Plane,
    visit: impl FnMut(&mut [u8], usize, usize, i64) -> Result<()>,
) -> Result<()> {
    let mut cmd = command("ffmpeg", path)?;
    let filter = match plane {
        Plane::Luma => "extractplanes=y",
        Plane::Rgb => "format=rgb24",
        // libpHash asks swscale for the full gray frame and a bicubic 32x32
        // thumbnail separately. Keep both conversions tied to one input PTS.
        Plane::Scene => concat!(
            "split=2[hi][lo];[hi]format=gray[orig];",
            "[lo]scale=32:32:flags=bicubic,format=gray[thumb];",
            "[orig][thumb]xstack=inputs=2:layout=0_0|w0_h0:fill=black,format=gray"
        ),
    };
    // One decoder supplies both pixels and PTS. Keep FFmpeg's autorotation,
    // preserve VFR gaps and allow resolution changes without implicit scaling.
    // Unlike the PPM encoder, rawvideo respects each frame's current geometry.
    cmd.env_remove("AV_LOG_FORCE_COLOR")
        .env("AV_LOG_FORCE_NOCOLOR", "1")
        .args(["-hide_banner", "-nostats", "-v", "info", "-copyts", "-map"])
        .arg(format!("0:{stream}"))
        .args(["-an", "-sn", "-dn", "-vf"])
        .arg(format!("{filter},settb=AVTB,showinfo@rsh=checksum=0"))
        .args([
            "-fps_mode",
            "passthrough",
            "-noautoscale",
            "-threads:v",
            "1",
            "-c:v",
            "rawvideo",
            "-f",
            "rawvideo",
            "pipe:1",
        ]);
    let any = decode(&mut cmd, Some(plane), |out, timestamps| {
        read_frames(out, timestamps, plane != Plane::Rgb, visit)
    })?;
    ensure!(any, "no video frames decoded");
    Ok(())
}

pub fn frames(
    path: &Path,
    stream: usize,
    mut visit: impl FnMut(Rgb<'_>, i64) -> Result<()>,
) -> Result<()> {
    video(path, stream, Plane::Rgb, |pixels, width, height, time| {
        visit(
            Rgb {
                width,
                height,
                pixels,
            },
            time,
        )
    })
}

pub fn luma(
    path: &Path,
    stream: usize,
    mut visit: impl FnMut(&[u8], usize, usize, i64) -> Result<()>,
) -> Result<()> {
    video(path, stream, Plane::Luma, |y, w, h, t| visit(y, w, h, t))
}

pub fn phash(
    path: &Path,
    stream: usize,
    mut visit: impl FnMut(&[u8], usize, usize, &[u8], i64) -> Result<()>,
) -> Result<()> {
    video(path, stream, Plane::Scene, |pixels, stride, rows, time| {
        let (width, height) = (stride - 32, rows - 32);
        let mut thumb = [0u8; 32 * 32];
        for (dst, src) in thumb
            .chunks_exact_mut(32)
            .zip(pixels[height * stride..].chunks_exact(stride))
        {
            dst.copy_from_slice(&src[width..]);
        }
        // Compact the unscaled upper-left region into the reusable buffer.
        for row in 1..height {
            let begin = row * stride;
            pixels.copy_within(begin..begin + width, row * width);
        }
        visit(&pixels[..width * height], width, height, &thumb, time)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_skips_cover_art_and_preserves_absolute_indices() {
        let input = br#"{"streams":[
            {"index":0,"codec_type":"video","pix_fmt":"rgb24","disposition":{"attached_pic":1}},
            {"index":2,"codec_type":"audio"},
            {"index":3,"codec_type":"video","pix_fmt":"yuva420p"},
            {"index":7,"codec_type":"audio"}
        ]}"#;
        let selected = streams(input).unwrap();
        assert_eq!((selected.video, selected.audio), (Some(3), Some(2)));
        assert!(selected.native_luma);
        let cover = streams(
            br#"{"streams":[{"index":1,"codec_type":"video","disposition":{"attached_pic":1}}]}"#,
        )
        .unwrap();
        assert_eq!(cover.video, None);
        assert!(!cover.native_luma);
    }

    #[test]
    fn phash_rate_uses_the_nominal_frame_rate() {
        assert_eq!(phash_step("25/1"), Some(13));
        assert_eq!(phash_step("30000/1001"), Some(15));
        assert_eq!(phash_step("1/3"), Some(1));
        assert_eq!(phash_step("0/0"), None);
        assert_eq!(phash_step("N/A"), None);
    }

    #[test]
    fn native_luma_requires_eight_bit_y() {
        for fmt in [
            "gray",
            "nv12",
            "nv21",
            "yuvj420p",
            "yuv422p",
            "rgb24",
            "gray16le",
            "yuv420p10le",
        ] {
            let json =
                format!(r#"{{"streams":[{{"index":2,"codec_type":"video","pix_fmt":"{fmt}"}}]}}"#);
            let s = streams(json.as_bytes()).unwrap();
            assert_eq!(
                s.native_luma,
                !matches!(fmt, "rgb24" | "gray16le" | "yuv420p10le"),
                "{fmt}"
            );
        }
    }

    #[test]
    fn vfr_frames_use_integer_pts_and_current_dimensions() {
        let log = b"[showinfo@rsh @ 0x01] config in time_base: 1/1000000\n\
            [showinfo@rsh @ 0x01] n:   0 pts: -111111111 pts_time:-111.111 fmt:gray sar:1/1 s:2x1 i:P\n\
            [showinfo@rsh @ 0x01] n:   1 pts: -111077744 pts_time:-111.078 fmt:gray sar:1/1 s:2x1 i:P\n\
            [showinfo@rsh @ 0x02] n:   0 pts: -110111110 pts_time:-110.111 fmt:gray sar:1/1 s:1x1 i:P\n";
        let (tx, rx) = mpsc::sync_channel(3);
        assert!(messages(&log[..], Some((Plane::Luma, tx)))
            .unwrap()
            .is_empty());
        let mut seen = Vec::new();
        let data = [16u8, 235, 0, 255, 10];
        read_frames(&data[..], &rx, true, |pixels, w, h, pts| {
            seen.push((w, h, pts, pixels.to_vec()));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            seen,
            [
                (2, 1, 0, vec![16, 235]),
                (2, 1, 33_367, vec![0, 255]),
                (1, 1, 1_000_001, vec![10]),
            ]
        );
    }

    #[test]
    fn malformed_frames_fail_before_visiting() {
        for s in ["0x4", "8193x1", "8192x8192", "18446744073709551615x4"] {
            assert!(frame_info(
                &format!("[showinfo@rsh @ 0x1] n:0 pts:0 fmt:rgb24 s:{s}"),
                Plane::Rgb
            )
            .is_err());
        }
        assert!(frame_info(
            "[showinfo@rsh @ 0x1] n:0 pts:NOPTS fmt:rgb24 s:1x1",
            Plane::Rgb
        )
        .is_err());
        for count in [0, 1] {
            let (tx, rx) = mpsc::sync_channel(1);
            if count == 1 {
                tx.send(FrameInfo {
                    width: 1,
                    height: 1,
                    gray: false,
                    pts: 0,
                })
                .unwrap();
            }
            drop(tx);
            // A missing timestamp and a short RGB24 frame must both fail.
            assert!(read_frames(&[0, 1][..], &rx, false, |_, _, _, _| panic!()).is_err());
        }
    }

    #[test]
    fn native_luma_preserves_limited_range_samples() {
        if Command::new("ffmpeg").arg("-version").output().is_err() {
            return;
        }
        let path = std::env::temp_dir().join(format!("rsh-yuv-{}.y4m", std::process::id()));
        let mut file = std::fs::File::create_new(&path).unwrap();
        use std::io::Write;
        file.write_all(b"YUV4MPEG2 W2 H2 F25:1 Ip A1:1 C420jpeg\nFRAME\n")
            .unwrap();
        file.write_all(&[16, 81, 128, 235, 128, 128]).unwrap();
        drop(file);
        let mut seen = Vec::new();
        let status = luma(&path, 0, |y, w, h, pts| {
            seen.push((y.to_vec(), w, h, pts));
            Ok(())
        });
        std::fs::remove_file(path).unwrap();
        status.unwrap();
        assert_eq!(seen, [(vec![16, 81, 128, 235], 2, 2, 0)]);
    }
}
