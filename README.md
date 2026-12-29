# rust-similarity-hash

Compute perceptual hashes for **one local file** with a single Rust command. The CLI runs the applicable algorithms in parallel. A video with sound produces 23 image profiles per frame, 7 video profiles for the clip and 3 audio profiles for its soundtrack.

## Quick start

Build with Rust 1.90 or newer. Audio and video also require `ffmpeg` and `ffprobe` on your PATH. For Debian or Ubuntu, install the `ffmpeg` package. The media tests use FFmpeg 7.1.5 and its standard filters.

```sh
git clone https://github.com/3esmit/rust-similarity-hash.git
cd rust-similarity-hash
cargo install --locked --path .
rust-similarity-hash --list
rust-similarity-hash photo.jpg
rust-similarity-hash movie.mp4 > movie.jsonl
```

To run from a checkout without installing, use `cargo run --release --locked -- photo.jpg`. No sibling repositories, local Cargo patches or model downloads are needed.

## Comparing a photo with a video

Choose the same image profiles for both files. Each frame goes through the same RGB processing and hash functions as the photo.

```sh
rust-similarity-hash --only ahash,phash photo.jpg > photo.jsonl
rust-similarity-hash --only ahash,phash movie.mp4 > frames.jsonl
rust-similarity-hash --only ahash,phash --frames ranges movie.mp4 > ranges.jsonl
```

For example, use `jq` to print the frames whose pHash exactly matches the photo.

```sh
jq --slurpfile photo photo.jsonl \
  'select(.type == "frame" and .hashes.phash == $photo[0].hashes.phash) | {frame, time_us}' \
  frames.jsonl
```

Re-encoding a video can alter the pixels. For approximate matching, compare signatures from the same profile using its distance function. The CLI emits signatures and applies no similarity threshold.

| Task | Command |
| --- | --- |
| Hash every frame with all image profiles | `rust-similarity-hash --only image movie.mp4` |
| Merge consecutive equal hashes per profile | `rust-similarity-hash --only image --frames ranges movie.mp4` |
| Hash frames 0, 30, 60, … | `rust-similarity-hash --only image --every 30 movie.mp4` |
| Run video and available audio profiles only | `rust-similarity-hash --frames off movie.mp4` |
| Compute just the video signatures | `rust-similarity-hash --only video movie.mp4` |
| Run video profiles except TMK and JPEG VideoHash | `rust-similarity-hash --only video --exclude tmk,videohash-jpeg movie.mp4` |
| Hash the soundtrack of a video | `rust-similarity-hash --only audio movie.mp4` |
| Schedule profiles on four Rayon workers | `rust-similarity-hash --jobs 4 photo.png` |
| Process an animated GIF as a video | `rust-similarity-hash --kind video clip.gif` |
| Hash a recording or UTF-8 document | `rust-similarity-hash voice.wav` or `rust-similarity-hash article.txt` |

`--only` and `--exclude` accept groups and individual profiles, separated by commas or supplied in repeated options. The CLI starts with all applicable profiles or the selection from `--only`, then removes every exclusion regardless of option order. Unknown names, names inapplicable to the input or frame mode, and an empty final selection produce an error.

`--every` changes only the image samples. The video and audio signatures are independent of image sampling. Range mode visits every frame and rejects a stride greater than one.

## Profiles

The 36 profiles come from 31 algorithm crates and [perceptual-core](https://github.com/3esmit/perceptual-core). The [manifest](Cargo.toml) links every implementation. The binary's lockfile records the versions used for reproducible builds.

| Group | Profiles |
| --- | --- |
| Image (23) | `ahash`, `blockhash`, `blockmean-0`, `blockmean-1`, `color-moment`, `colorhash`, `colorhash-v5`, `crop`, `crop-v5`, `cv-average`, `cv-phash`, `dhash`, `dhash-v`, `lib-dct`, `lib-mh`, `marr-hildreth`, `pdq`, `pdq-meta`, `phash`, `phash-simple`, `radial-variance`, `radon`, `whash` |
| Video (7) | `mpeg7`, `phash-video`, `tmk`, `videohash`, `videohash-jpeg`, `vpdq`, `vpdq-meta` |
| Audio (3) | `audfprint`, `bark`, `chromaprint` |
| Text (3) | `minhash`, `phash-text`, `simhash` |

The `-v5` profiles use the ImageHash 5 variants. The `-meta` profiles use the ThreatExchange entry points. The JPEG variant of VideoHash receives compressed frames. Preprocessing helpers in the core do not produce independent signatures.

## JSON Lines

Each stdout line is a complete JSON object. A still image, audio track or text file produces a single record. Video frame or range records stream first, followed by the selected video and audio records. The output order is independent of the worker count.

A photo hashed with `--only ahash,dhash` can produce this record.

```json
{"type":"image","width":64,"height":64,"hashes":{"ahash":["f89025ae39b5873a"],"dhash":["51266d6a536d1cd2"]}}
```

A 50-frame clip with two static scenes at 2 fps produces these records with `--only ahash --frames ranges`.

```jsonl
{"type":"range","algorithm":"ahash","width":96,"height":64,"first_frame":0,"last_frame":24,"first_time_us":0,"last_time_us":12000000,"hash":["f6af8d25b17d6f84"]}
{"type":"range","algorithm":"ahash","width":96,"height":64,"first_frame":25,"last_frame":49,"first_time_us":12500000,"last_time_us":24500000,"hash":["095072da4e8a907b"]}
```

- Frame records have `type` equal to `frame`, a zero-based `frame` index and `time_us` in microseconds from the first displayed frame. Presentation timestamps preserve variable frame rates.
- Both range endpoints are **inclusive**. The last timestamp is the presentation time of the last included frame. A run ends when the complete hash value or processed dimensions change. Each profile closes its own runs independently.
- The `hashes` map preserves the libraries' arrays, strings, numbers and ordering. Use a parser that preserves unsigned 64-bit integers for `phash-text` and `phash-video`. The `tmk` value is the complete TMK1 file in standard padded Base64.
- A text signature can be `null` for fewer than three normalized words. Empty arrays can indicate a short window, silence or a low-quality frame. An empty PDQ result does not identify an image.
- Check the process exit status. A failed profile produces an `errors` entry or an `error` in a range, preserves the other results and causes a nonzero exit. A decoder or output error may stop a stream after partial output. Diagnostics go to stderr.
- The CLI treats error-level diagnostics from FFmpeg and ffprobe as failures even when the tool exits with status zero. This catches reported truncation. A successful run cannot establish that a file is complete if the decoder detects no error.

## Processing and limits

All hashing runs in Rust. Rayon schedules profiles across the available processors. When multiple video profiles sample the same frame, TMK, VideoHash and VPDQ can resize it concurrently. The two VideoHash variants share a resize, as do the two VPDQ variants. `--jobs 1` schedules one profile at a time. Color Moment and Marr–Hildreth can still use threads internally. FFmpeg processes and their I/O threads run separately for decoding, pixel conversion and audio resampling.

**Photos and frames.** The CLI detects inputs by content. `--kind image|video|audio|text` overrides detection. PNG, JPEG, GIF, WebP, BMP, TIFF and PNM stills use the Rust `image` crate. It reads a single image, applies the encoded orientation and converts to RGB8, discarding alpha. Stills are limited to 67,108,864 pixels. Each frame or photo whose longest side exceeds 1024 pixels is resized once with the core's Lanczos filter, preserving aspect ratio. The output dimensions describe the pixels supplied to all selected image profiles.

**Video.** The first video stream excluding cover art is decoded in display order. Input frames are limited to 8192 pixels per side and 33,554,432 pixels in total. The image profiles share one RGB buffer. Range mode retains only the current run for each profile. Except for pHash video, native profiles sample independently from time zero through the final frame timestamp. The first frame at or after a sampling target supplies that sample. If a gap spans several targets, the previous sample fills intervening slots.

| Profile | Samples | Input |
| --- | --- | --- |
| MPEG-7 | 1 Hz | Original 8-bit Y plane when available, otherwise grayscale from RGB. Both sides must be 32–4096 pixels. |
| pHash video | First frame of each complete `max(1, round(fps / 2))` interval | Uses the nominal frame rate reported by ffprobe, falling back to 2 Hz by timestamp if unknown. Full gray8 histograms and 32×32 bicubic FFmpeg thumbnails. The streaming scene detector retains histogram distances and thumbnails. The Rust library hashes the selected keyframes. Both sides must be at most 4096 pixels. |
| TMK | 15 Hz | Bicubic 64×64 RGB frames. |
| VideoHash | 1 Hz | Bicubic 144×144 RGB frames. The JPEG profile encodes these frames in Rust at quality 90. Recompression can change a signature. |
| VPDQ | 1 Hz | RGB frames fitted within 512×512. The two variants keep the original second indices across low-quality gaps. |

Native video profiles allow 16,384 sample positions each. TMK, RGB VideoHash and JPEG VideoHash each have a 192 MiB limit for buffered frame data. Overflow reports an error for that profile. For long videos, `--only image` streams frame hashes without the native video buffers. Separate decoder passes preserve MPEG-7 luma and pHash thumbnails when requested. Each dedicated pass stops if its profile fails. A shared RGB pass continues for the remaining profiles.

**Audio and text.** The first audio stream is decoded into mono PCM, up to two hours. Audfprint and Chromaprint share signed 16-bit samples at 11,025 Hz. Bark uses 32-bit floats at 8,000 Hz. Chromaprint needs about 2.73 seconds to emit its first word. Audio and text algorithms process the complete track or UTF-8 document in memory.

For `phash-video`, FFmpeg’s native bicubic scaler can round thumbnails differently depending on CPU optimizations. A one-level difference in a gray pixel can change the final hash. Use the same FFmpeg build and CPU settings when comparing exact values across hosts.

## Release builds

The [release workflow](.github/workflows/release.yml) builds and tests this package with Rust 1.90.0 on Linux and macOS (x86-64 and ARM64) and Windows (x86-64 MSVC). Pull requests and manual runs produce one archive per target in GitHub Actions.

Each archive includes the executable, README, license and the committed `Cargo.lock`. Extract the archive and run `rust-similarity-hash --list` to check the installation. Audio and video require a separate installation of FFmpeg and ffprobe on your PATH. The Linux runners exercise media decoding.

Pushing a new tag matching the package version (for example, `v1.2.3` for version `1.2.3`) creates a draft GitHub release with all five archives and `SHA256SUMS` after all builds pass. Review the draft before publishing.

## Development

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --release --locked
```

The integration suite creates its own local media. It checks all 23 image profiles against lossless variable-rate video frames, independent hash ranges, a two-scene libpHash reference, serial and parallel execution, profile filters, ambiguous file headers, audio extraction, truncated media and partial failures.

Licensed under [AGPL-3.0-or-later](LICENSE).
