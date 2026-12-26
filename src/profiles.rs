//! Dispatch decoded inputs without changing the libraries' signature formats.
//! A missing text signature is JSON null. A valid empty fingerprint is an array.

use anyhow::{bail, Error, Result};
use perceptual_core::Rgb;
use serde_json::{to_value, Value};

// Generate the list and the dispatch from the same names. Image and audio
// libraries return different signature types but share the same error type.
macro_rules! binary_profiles {
    ($list:ident, $kind:ident, $input:ty, $($name:literal => $hash:path),+ $(,)?) => {
        pub const $list: &[&str] = &[$($name),+];

        pub fn $kind(name: &str, input: $input) -> Result<Value> {
            match name {
                $($name => Ok(to_value($hash(input).map_err(Error::msg)?)?),)+
                _ => bail!("unknown {} profile {name:?}", stringify!($kind)),
            }
        }
    };
}

// Every entry point validates packed RGB8 dimensions and length. Both PDQ
// profiles return an empty array for images below their quality cutoff.
binary_profiles! {
    IMAGE, image, &Rgb<'_>,
    "ahash" => ahash::hash,
    "blockhash" => blockhash::hash,
    "blockmean-0" => blockmean_0::hash,
    "blockmean-1" => blockmean_1::hash,
    "color-moment" => color_moment::hash,
    "colorhash" => colorhash::hash,
    "colorhash-v5" => colorhash::hash_imagehash5,
    "crop" => crop::hash,
    "crop-v5" => crop::hash_imagehash5,
    "cv-average" => cv_average::hash,
    "cv-phash" => cv_phash::hash,
    "dhash" => dhash::hash,
    "dhash-v" => dhash_v::hash,
    "lib-dct" => lib_dct::hash,
    "lib-mh" => lib_mh::hash,
    "marr-hildreth" => marr_hildreth::hash,
    "pdq" => pdq::hash,
    "pdq-meta" => pdq::hash_threat_exchange,
    "phash" => phash::hash,
    "phash-simple" => phash_simple::hash,
    "radial-variance" => radial_variance::hash,
    "radon" => radon::hash,
    "whash" => whash::hash,
}

// Mono PCM is f32le at 8 kHz for Bark and i16le at 11,025 Hz otherwise.
// Chromaprint rejects tracks too short to produce a word. The other two
// algorithms can return valid empty arrays for short clips.
binary_profiles! {
    AUDIO, audio, &[u8],
    "audfprint" => audfprint::hash,
    "bark" => bark::hash,
    "chromaprint" => chromaprint::hash,
}

pub const TEXT: &[&str] = &["minhash", "phash-text", "simhash"];

/// All three profiles return None below three normalized words. With enough
/// words, phash-text can still return an empty list of fingerprint pairs.
pub fn text(name: &str, input: &str) -> Result<Value> {
    Ok(match name {
        "minhash" => to_value(minhash::hash(input))?,
        "phash-text" => to_value(phash_text::hash(input))?,
        "simhash" => to_value(simhash::hash(input))?,
        _ => bail!("unknown text profile {name:?}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn smallest_rgb_image_preserves_profile_formats() {
        let rgb = Rgb {
            width: 1,
            height: 1,
            pixels: &[255, 85, 85],
        };
        for &name in IMAGE {
            let signature = image(name, &rgb).unwrap();
            match name {
                "pdq" | "pdq-meta" => assert_eq!(signature, json!([])),
                "radon" => assert_eq!(signature, json!(vec![0; 40])),
                "colorhash" => assert_eq!(signature, json!(["00000000000"])),
                "colorhash-v5" => assert_eq!(signature, json!(["00000038000"])),
                _ => assert!(signature[0].is_string(), "{name}"),
            }
        }
    }

    #[test]
    fn rejects_invalid_rgb_dimensions_and_lengths() {
        let bad_frames = [(0, 1, &[][..]), (1, 1, &[0, 0]), (1025, 1, &[0; 3075])];
        for (width, height, pixels) in bad_frames {
            let rgb = Rgb {
                width,
                height,
                pixels,
            };
            for &name in IMAGE {
                assert!(image(name, &rgb).is_err(), "{name} {width}×{height}");
            }
        }
    }

    #[test]
    fn selects_the_requested_crop_and_pdq_variants() {
        let grayscale = Rgb {
            width: 2,
            height: 1,
            pixels: &[255, 255, 255, 129, 129, 129],
        };
        let zero = "0000000000000000";
        assert_eq!(image("crop", &grayscale).unwrap(), json!([zero, zero]));
        assert_eq!(image("crop-v5", &grayscale).unwrap(), json!([zero]));

        // These luma values distinguish the profiles' rounding rules.
        let pixels: Vec<u8> = (0..64 * 64)
            .flat_map(|i| {
                let x = i % 64;
                [(13 * x) as u8, (5 * x) as u8, 0]
            })
            .collect();
        let rgb = Rgb {
            width: 64,
            height: 64,
            pixels: &pixels,
        };
        let standard = image("pdq", &rgb).unwrap();
        let meta = image("pdq-meta", &rgb).unwrap();
        assert_ne!(standard, meta);
        assert_eq!(standard, json!(pdq::hash(&rgb).unwrap()));
        assert_eq!(meta, json!(pdq::hash_threat_exchange(&rgb).unwrap()));
    }

    #[test]
    fn distinguishes_short_pcm_from_invalid_samples() {
        for &name in AUDIO {
            assert!(audio(name, &[]).is_err());
            assert!(audio(name, &[0]).is_err());
        }
        assert_eq!(audio("audfprint", &[0; 2]).unwrap(), json!([]));
        assert_eq!(audio("bark", &[0; 4]).unwrap(), json!([]));
        assert_eq!(audio("bark", &[0; 2048 * 4]).unwrap(), json!([0]));
        assert!(audio("bark", &f32::NAN.to_le_bytes()).is_err());
        assert!(audio("chromaprint", &[0; 2])
            .unwrap_err()
            .to_string()
            .contains("too short"));
    }

    #[test]
    fn text_preserves_absent_empty_and_full_width_values() {
        for &name in TEXT {
            assert_eq!(text(name, "Só duas!").unwrap(), Value::Null);
        }
        assert_eq!(text("phash-text", "a b c").unwrap(), json!([]));
        let input = format!("Ａ...Ａ \t {}", "a".repeat(147));
        assert_eq!(
            text("phash-text", &input).unwrap(),
            json!([[12_714_664_416_772_096_000_u64, 151]])
        );
        assert_eq!(
            text("simhash", "ＦＯＴＯ com, CAFE\u{301}!").unwrap(),
            "05f4956b7ae7ef0e"
        );
        let minima = text("minhash", "OLÁ, olá! ola\u{301}").unwrap();
        assert_eq!(minima.as_array().unwrap().len(), 128);
        assert_eq!(minima[0], 1556692102);
    }

    #[test]
    fn rejects_profiles_from_other_media() {
        let rgb = Rgb {
            width: 1,
            height: 1,
            pixels: &[0; 3],
        };
        assert!(image("bark", &rgb).is_err());
        assert!(audio("simhash", &[0; 4]).is_err());
        assert!(text("ahash", "one two three").is_err());
    }
}
